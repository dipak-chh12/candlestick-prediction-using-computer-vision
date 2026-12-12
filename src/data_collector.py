"""Phase 1: Historical 5-minute OHLCV Stock Data Collector.

Downloads the maximum available historical 5-minute OHLCV data for selected
NSE stocks from Yahoo Finance via yfinance and saves cleaned CSV files to
`data/raw/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

STOCKS: dict[str, str] = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
}

INTERVAL = "5m"
# Yahoo Finance limits 5-minute intraday history to the last ~60 days.
# We try "60d" first and fall back to "59d" if a boundary error occurs.
CANDIDATE_PERIODS = ("60d", "59d")
REQUIRED_COLUMNS = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass
class DownloadSummary:
    """Summary of the download and cleaning result for a single stock."""

    name: str
    ticker: str
    output_path: Path
    succeeded: bool
    num_records: int = 0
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
            # Fallback: pick the level containing standard OHLCV labels.
            if {"Open", "High", "Low", "Close"}.issubset(level_0_vals):
                cleaned.columns = cleaned.columns.get_level_values(0)
            else:
                cleaned.columns = cleaned.columns.get_level_values(-1)

    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    return cleaned


def _clean_ohlcv_dataframe(
    raw_df: pd.DataFrame, ticker: str
) -> tuple[pd.DataFrame, int, int, int]:
    """Flatten columns, standardize Timestamp, sort, deduplicate, and clean NaNs.

    Returns:
        Tuple of (cleaned_df, raw_missing_count, remaining_missing_count, duplicates_removed).
    """
    df = _flatten_columns(raw_df, ticker)

    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected OHLCV columns from yfinance: {missing_cols}")

    df = df.reset_index()
    # Identify the datetime index column produced by reset_index()
    timestamp_col: Optional[str] = None
    for candidate in ("Datetime", "Date", "Timestamp", "index"):
        if candidate in df.columns:
            timestamp_col = candidate
            break
    if timestamp_col is None:
        timestamp_col = df.columns[0]

    df = df.rename(columns={timestamp_col: "Timestamp"})
    df = df[REQUIRED_COLUMNS].copy()

    # Enforce proper types before checking missing values and sorting.
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    for col in OHLCV_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    raw_missing_count = int(df[REQUIRED_COLUMNS].isna().sum().sum())

    # Remove rows with invalid timestamps or missing OHLCV values.
    df = df.dropna(subset=REQUIRED_COLUMNS)

    # Sort chronologically and drop duplicate timestamps, keeping the latest record.
    df = df.sort_values("Timestamp", ascending=True, kind="mergesort")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Timestamp"], keep="last")
    duplicates_removed = before_dedup - len(df)

    df = df.reset_index(drop=True)
    remaining_missing_count = int(df[REQUIRED_COLUMNS].isna().sum().sum())

    return df, raw_missing_count, remaining_missing_count, duplicates_removed


def _download_with_fallback(ticker: str) -> tuple[pd.DataFrame, str]:
    """Attempt to download 5m data using the maximum allowed Yahoo Finance window."""
    last_error: Optional[Exception] = None
    for period in CANDIDATE_PERIODS:
        try:
            df = yf.download(
                tickers=ticker,
                period=period,
                interval=INTERVAL,
                auto_adjust=True,
                prepost=False,
                progress=False,
                threads=False,
            )
            if df is not None and not df.empty:
                return df, period
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if last_error is not None:
        raise RuntimeError(f"yfinance download failed: {last_error}") from last_error
    raise RuntimeError("yfinance returned an empty dataset for all candidate periods.")


def collect_stock_data(name: str, ticker: str, output_dir: Path) -> DownloadSummary:
    """Download, clean, and persist 5-minute OHLCV data for a single stock."""
    output_path = output_dir / f"{name}.csv"
    try:
        raw_df, period_used = _download_with_fallback(ticker)
        cleaned_df, raw_missing, remaining_missing, dups_removed = _clean_ohlcv_dataframe(
            raw_df, ticker
        )

        if cleaned_df.empty:
            return DownloadSummary(
                name=name,
                ticker=ticker,
                output_path=output_path,
                succeeded=False,
                raw_missing_values=raw_missing,
                remaining_missing_values=remaining_missing,
                duplicates_removed=dups_removed,
                period_used=period_used,
                error_message="All rows were removed during cleaning (no valid OHLCV data).",
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(output_path, index=False)

        earliest = str(cleaned_df["Timestamp"].iloc[0])
        latest = str(cleaned_df["Timestamp"].iloc[-1])

        return DownloadSummary(
            name=name,
            ticker=ticker,
            output_path=output_path,
            succeeded=True,
            num_records=len(cleaned_df),
            earliest_timestamp=earliest,
            latest_timestamp=latest,
            raw_missing_values=raw_missing,
            remaining_missing_values=remaining_missing,
            duplicates_removed=dups_removed,
            period_used=period_used,
        )
    except Exception as exc:  # noqa: BLE001
        return DownloadSummary(
            name=name,
            ticker=ticker,
            output_path=output_path,
            succeeded=False,
            error_message=str(exc),
        )


def print_summary(summaries: list[DownloadSummary]) -> None:
    """Print a structured per-stock summary report."""
    print("\n" + "=" * 72)
    print("PHASE 1: HISTORICAL 5-MINUTE OHLCV DATA COLLECTION SUMMARY")
    print("=" * 72)
    for item in summaries:
        status = "SUCCESS" if item.succeeded else "FAILED"
        print(f"\n[{item.name}] ({item.ticker}) - Status: {status}")
        print(f"  Output file         : {item.output_path}")
        if item.succeeded:
            print(f"  Period requested    : {item.period_used} (interval={INTERVAL})")
            print(f"  Number of records   : {item.num_records}")
            print(f"  Earliest timestamp  : {item.earliest_timestamp}")
            print(f"  Latest timestamp    : {item.latest_timestamp}")
            print(
                f"  Missing values      : {item.raw_missing_values} raw "
                f"-> {item.remaining_missing_values} remaining"
            )
            print(f"  Duplicates removed  : {item.duplicates_removed}")
        else:
            print(f"  Number of records   : {item.num_records}")
            print(f"  Earliest timestamp  : {item.earliest_timestamp}")
            print(f"  Latest timestamp    : {item.latest_timestamp}")
            print(f"  Missing values      : {item.raw_missing_values}")
            print(f"  Failure reason      : {item.error_message}")
    print("\n" + "=" * 72)

    succeeded_count = sum(1 for s in summaries if s.succeeded)
    print(f"Completed: {succeeded_count}/{len(summaries)} stocks downloaded successfully.")
    if succeeded_count < len(summaries):
        print(
            "Note: Yahoo Finance restricts 5-minute intraday data to the last 60 days. "
            "No synthetic data was generated for failed downloads."
        )
    print("=" * 72 + "\n")


def main() -> int:
    """Run data collection for all configured NSE stocks."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[DownloadSummary] = []

    for name, ticker in STOCKS.items():
        print(f"Downloading 5-minute OHLCV data for {name} ({ticker})...")
        summary = collect_stock_data(name, ticker, RAW_DATA_DIR)
        summaries.append(summary)

    print_summary(summaries)
    return 0 if all(s.succeeded for s in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
