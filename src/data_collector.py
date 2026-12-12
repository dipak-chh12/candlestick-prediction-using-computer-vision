"""Phase 1: Historical & Live/Delayed OHLCV Stock Data Collector via yfinance.

Downloads historical OHLCV data for selected NSE stocks from Yahoo Finance
via `yfinance`, normalizes schemas, incrementally merges new candles into
`data/raw/` (preserving older intraday bars), and exposes a causal helper
`fetch_recent_closed_candles()` for live/near-real-time inference.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import yfinance as yf

from src.config import (
    DEFAULT_INTERVAL,
    INTERVAL_MAX_PERIOD,
    INTERVAL_MINUTES,
    NIFTY50_TICKERS,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SESSION_CLOSE,
    SESSION_START,
    STOCK_TICKERS,
    TIMEZONE,
)

STOCKS: dict[str, str] = dict(STOCK_TICKERS)
INTERVAL = DEFAULT_INTERVAL
# Yahoo Finance limits 5m/15m intraday history to ~60 days.
CANDIDATE_PERIODS = ("60d", "59d")
REQUIRED_COLUMNS = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass
class DownloadSummary:
    """Summary of the download, cleaning, and incremental merge for one stock."""

    name: str
    ticker: str
    interval: str
    output_path: Path
    succeeded: bool
    num_records: int = 0
    new_records_added: int = 0
    earliest_timestamp: str = "N/A"
    latest_timestamp: str = "N/A"
    raw_missing_values: int = 0
    remaining_missing_values: int = 0
    duplicates_removed: int = 0
    period_used: str = "N/A"
    error_message: str = ""


def _flatten_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize yfinance output columns by resolving any MultiIndex."""
    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        level_0_vals = {str(v) for v in cleaned.columns.get_level_values(0)}
        level_1_vals = {str(v) for v in cleaned.columns.get_level_values(1)}

        if ticker in level_1_vals:
            cleaned = cleaned.xs(ticker, axis=1, level=1)
        elif ticker in level_0_vals:
            cleaned = cleaned.xs(ticker, axis=1, level=0)
        else:
            if {"Open", "High", "Low", "Close"}.issubset(level_0_vals):
                cleaned.columns = cleaned.columns.get_level_values(0)
            else:
                cleaned.columns = cleaned.columns.get_level_values(-1)

    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    return cleaned


def _normalize_timestamps_ist(series: pd.Series) -> pd.Series:
    """Parse timestamps and convert or localize to Asia/Kolkata."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.isna().all():
        # Fallback for naive local timestamps
        naive = pd.to_datetime(series, errors="coerce", utc=False)
        if getattr(naive.dt, "tz", None) is None:
            return naive.dt.tz_localize(TIMEZONE)
        return naive.dt.tz_convert(TIMEZONE)
    return parsed.dt.tz_convert(TIMEZONE)


def _clean_ohlcv_dataframe(
    raw_df: pd.DataFrame,
    ticker: str,
    normalize_ist: bool = True,
) -> tuple[pd.DataFrame, int, int, int]:
    """Flatten columns, standardize Timestamp, sort, deduplicate, and clean NaNs."""
    df = _flatten_columns(raw_df, ticker)

    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected OHLCV columns from yfinance: {missing_cols}")

    df = df.reset_index()
    timestamp_col: Optional[str] = None
    for candidate in ("Datetime", "Date", "Timestamp", "index"):
        if candidate in df.columns:
            timestamp_col = candidate
            break
    if timestamp_col is None:
        timestamp_col = df.columns[0]

    df = df.rename(columns={timestamp_col: "Timestamp"})
    df = df[REQUIRED_COLUMNS].copy()

    if normalize_ist:
        df["Timestamp"] = _normalize_timestamps_ist(df["Timestamp"])
    else:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    for col in OHLCV_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    raw_missing_count = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    df = df.dropna(subset=REQUIRED_COLUMNS)

    df = df.sort_values("Timestamp", ascending=True, kind="mergesort")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Timestamp"], keep="last")
    duplicates_removed = before_dedup - len(df)

    df = df.reset_index(drop=True)
    remaining_missing_count = int(df[REQUIRED_COLUMNS].isna().sum().sum())

    return df, raw_missing_count, remaining_missing_count, duplicates_removed


def _candidate_periods_for_interval(interval: str, period: Optional[str] = None) -> tuple[str, ...]:
    """Resolve candidate yfinance download periods for a given interval."""
    if period is not None:
        return (period,)
    if interval in ("5m", "15m"):
        return CANDIDATE_PERIODS
    return (INTERVAL_MAX_PERIOD.get(interval, "60d"),)


def _download_with_fallback(
    ticker: str,
    interval: str = INTERVAL,
    period: Optional[str] = None,
) -> tuple[pd.DataFrame, str]:
    """Attempt to download OHLCV data using allowed Yahoo Finance periods."""
    last_error: Optional[Exception] = None
    for cand_period in _candidate_periods_for_interval(interval, period):
        try:
            df = yf.download(
                tickers=ticker,
                period=cand_period,
                interval=interval,
                auto_adjust=True,
                prepost=False,
                progress=False,
                threads=False,
            )
            if df is not None and not df.empty:
                return df, cand_period
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if last_error is not None:
        raise RuntimeError(f"yfinance download failed: {last_error}") from last_error
    raise RuntimeError(f"yfinance returned an empty dataset for {ticker} ({interval}).")


def drop_incomplete_candle(
    df: pd.DataFrame,
    interval: str,
    now_ist: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Drop any currently forming candle so live inference stays strictly causal."""
    if df.empty:
        return df

    ref_now = now_ist or pd.Timestamp.now(tz=TIMEZONE)
    if ref_now.tzinfo is None:
        ref_now = ref_now.tz_localize(TIMEZONE)

    ts = _normalize_timestamps_ist(df["Timestamp"])
    out = df.copy()
    out["Timestamp"] = ts

    if interval == "1d":
        today = ref_now.date()
        if ref_now.time() < SESSION_CLOSE:
            out = out[out["Timestamp"].dt.date < today].copy()
        return out.reset_index(drop=True)

    minutes = INTERVAL_MINUTES.get(interval)
    if minutes is None:
        raise ValueError(f"Unsupported interval: {interval}")
    bar_delta = pd.Timedelta(minutes=minutes)
    out = out[out["Timestamp"] + bar_delta <= ref_now].copy()
    return out.reset_index(drop=True)


def fetch_recent_closed_candles(
    ticker: str,
    interval: str = DEFAULT_INTERVAL,
    period: Optional[str] = None,
    lookback_bars: int = 120,
    filter_nse_hours: bool = True,
) -> pd.DataFrame:
    """Fetch recent completed NSE candles via yfinance for live/delayed inference."""
    default_live_period = {
        "5m": "10d",
        "15m": "20d",
        "1h": "60d",
        "1d": "1y",
    }
    req_period = period or default_live_period.get(interval, "10d")
    raw_df, _ = _download_with_fallback(ticker=ticker, interval=interval, period=req_period)
    cleaned_df, _, _, _ = _clean_ohlcv_dataframe(raw_df, ticker=ticker, normalize_ist=True)

    if filter_nse_hours and interval != "1d" and not cleaned_df.empty:
        local_time = cleaned_df["Timestamp"].dt.time
        # Regular continuous NSE session: 09:15 <= bar_open < 15:30 IST
        in_session = (local_time >= SESSION_START) & (local_time < SESSION_CLOSE)
        cleaned_df = cleaned_df.loc[in_session].copy()

    cleaned_df = drop_incomplete_candle(cleaned_df, interval=interval)
    if lookback_bars > 0 and len(cleaned_df) > lookback_bars:
        cleaned_df = cleaned_df.iloc[-lookback_bars:].reset_index(drop=True)
    return cleaned_df


def _merge_with_existing(output_path: Path, new_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Merge newly downloaded bars with existing CSV without losing historical rows."""
    if not output_path.exists() or output_path.stat().st_size == 0:
        return new_df, len(new_df)

    existing_df = pd.read_csv(output_path)
    if existing_df.empty or not set(REQUIRED_COLUMNS).issubset(existing_df.columns):
        return new_df, len(new_df)

    existing_df = existing_df[REQUIRED_COLUMNS].copy()
    existing_df["Timestamp"] = _normalize_timestamps_ist(existing_df["Timestamp"])
    for col in OHLCV_COLUMNS:
        existing_df[col] = pd.to_numeric(existing_df[col], errors="coerce")
    existing_df = existing_df.dropna(subset=REQUIRED_COLUMNS)

    prev_count = len(existing_df)
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined = combined.sort_values("Timestamp", ascending=True, kind="mergesort")
    combined = combined.drop_duplicates(subset=["Timestamp"], keep="last").reset_index(drop=True)
    added = max(0, len(combined) - prev_count)
    return combined, added


def resolve_output_path(name: str, output_dir: Path, interval: str) -> Path:
    """Resolve output CSV path (keeps data/raw/{NAME}.csv for default 5m)."""
    if interval == DEFAULT_INTERVAL:
        return output_dir / f"{name}.csv"
    return output_dir / interval / f"{name}.csv"


def collect_stock_data(
    name: str,
    ticker: str,
    output_dir: Path,
    interval: str = INTERVAL,
    period: Optional[str] = None,
    merge_incremental: bool = True,
) -> DownloadSummary:
    """Download, clean, optionally merge, and persist OHLCV data for one stock."""
    output_path = resolve_output_path(name=name, output_dir=output_dir, interval=interval)
    try:
        raw_df, period_used = _download_with_fallback(
            ticker=ticker, interval=interval, period=period
        )
        cleaned_df, raw_missing, remaining_missing, dups_removed = _clean_ohlcv_dataframe(
            raw_df, ticker=ticker, normalize_ist=True
        )

        if cleaned_df.empty:
            return DownloadSummary(
                name=name,
                ticker=ticker,
                interval=interval,
                output_path=output_path,
                succeeded=False,
                raw_missing_values=raw_missing,
                remaining_missing_values=remaining_missing,
                duplicates_removed=dups_removed,
                period_used=period_used,
                error_message="All rows were removed during cleaning (no valid OHLCV data).",
            )

        if merge_incremental:
            final_df, new_added = _merge_with_existing(output_path, cleaned_df)
        else:
            final_df, new_added = cleaned_df, len(cleaned_df)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(output_path, index=False)

        return DownloadSummary(
            name=name,
            ticker=ticker,
            interval=interval,
            output_path=output_path,
            succeeded=True,
            num_records=len(final_df),
            new_records_added=new_added,
            earliest_timestamp=str(final_df["Timestamp"].iloc[0]),
            latest_timestamp=str(final_df["Timestamp"].iloc[-1]),
            raw_missing_values=raw_missing,
            remaining_missing_values=remaining_missing,
            duplicates_removed=dups_removed,
            period_used=period_used,
        )
    except Exception as exc:  # noqa: BLE001
        return DownloadSummary(
            name=name,
            ticker=ticker,
            interval=interval,
            output_path=output_path,
            succeeded=False,
            error_message=str(exc),
        )


def print_summary(summaries: list[DownloadSummary]) -> None:
    """Print a structured per-stock summary report."""
    print("\n" + "=" * 72)
    print("PHASE 1: HISTORICAL OHLCV DATA COLLECTION SUMMARY")
    print("=" * 72)
    for item in summaries:
        status = "SUCCESS" if item.succeeded else "FAILED"
        print(f"\n[{item.name}] ({item.ticker}) - Status: {status}")
        print(f"  Output file         : {item.output_path}")
        if item.succeeded:
            print(f"  Period / Interval   : {item.period_used} (interval={item.interval})")
            print(f"  Total records       : {item.num_records} (net new: +{item.new_records_added})")
            print(f"  Earliest timestamp  : {item.earliest_timestamp}")
            print(f"  Latest timestamp    : {item.latest_timestamp}")
            print(
                f"  Missing values      : {item.raw_missing_values} raw "
                f"-> {item.remaining_missing_values} remaining"
            )
            print(f"  Duplicates removed  : {item.duplicates_removed}")
        else:
            print(f"  Failure reason      : {item.error_message}")
    print("\n" + "=" * 72)
    succeeded_count = sum(1 for s in summaries if s.succeeded)
    print(f"Completed: {succeeded_count}/{len(summaries)} stocks downloaded successfully.")
    print("=" * 72 + "\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for historical OHLCV collection."""
    parser = argparse.ArgumentParser(description="Download historical NSE OHLCV data via yfinance.")
    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MINUTES.keys()),
        default=INTERVAL,
        help="Candle interval to download (default: 5m).",
    )
    parser.add_argument(
        "--period",
        default=None,
        help="Optional yfinance period override (e.g. 60d, 730d, 5y).",
    )
    parser.add_argument(
        "--stocks",
        nargs="+",
        default=None,
        help="Optional stock names from NIFTY50_TICKERS (default: 4 core stocks).",
    )
    parser.add_argument(
        "--all-nifty10",
        action="store_true",
        help="Download all 10 configured NIFTY 50 stocks.",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Overwrite existing CSV instead of incrementally merging new bars.",
    )
    return parser.parse_args()


def main() -> int:
    """Run data collection for configured NSE stocks."""
    args = parse_args()
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.all_nifty10:
        selected = dict(NIFTY50_TICKERS)
    elif args.stocks:
        selected = {}
        for name in args.stocks:
            key = name.upper().removesuffix(".NS")
            selected[key] = NIFTY50_TICKERS.get(key, f"{key}.NS")
    else:
        selected = dict(STOCKS)

    summaries: list[DownloadSummary] = []
    for name, ticker in selected.items():
        print(f"Downloading {args.interval} OHLCV data for {name} ({ticker})...")
        summary = collect_stock_data(
            name=name,
            ticker=ticker,
            output_dir=RAW_DATA_DIR,
            interval=args.interval,
            period=args.period,
            merge_incremental=not args.no_merge,
        )
        summaries.append(summary)

    print_summary(summaries)
    return 0 if all(s.succeeded for s in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
