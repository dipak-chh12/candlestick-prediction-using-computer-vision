"""Phase 2.1: Historical OHLCV Data Preprocessing & Causal Indicator Pipeline.

Loads raw OHLCV datasets from `data/raw/` (or `data/raw/{interval}/`),
standardizes schemas, normalizes timestamps to Asia/Kolkata, validates market
sessions and OHLCV relationships, computes strictly causal technical indicators
(EMA9, MA20, RSI14, ATR14), assigns chronological day-level train/val/test
splits, and writes cleaned datasets to `data/processed/` (or `data/processed/{interval}/`).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_INTERVAL,
    INTERVAL_MINUTES,
    NIFTY50_TICKERS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SESSION_END,
    SESSION_START,
    STOCKS,
    TIMEZONE,
)

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15

REQUIRED_RAW_COLUMNS = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
OUTPUT_COLUMNS = [
    "Timestamp",
    "SessionDate",
    "IsSessionStart",
    "Split",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "EMA9",
    "MA20",
    "RSI14",
    "ATR14",
]


@dataclass
class PreprocessSummary:
    """Summary of preprocessing results for one stock."""

    stock: str
    interval: str
    raw_rows: int
    cleaned_rows: int
    dropped_rows: int
    duplicates_removed: int
    outside_session_removed: int
    invalid_ohlcv_removed: int
    trading_days: int
    train_days: int
    val_days: int
    test_days: int
    earliest_timestamp: str
    latest_timestamp: str
    output_path: Path


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map columns case-insensitively to the canonical OHLCV schema."""
    rename_map: dict[str, str] = {}
    canonical = {col.lower(): col for col in REQUIRED_RAW_COLUMNS}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in canonical:
            rename_map[col] = canonical[key]

    standardized = df.rename(columns=rename_map)
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in standardized.columns]
    if missing:
        raise ValueError(f"Missing required columns after standardization: {missing}")

    return standardized[REQUIRED_RAW_COLUMNS].copy()


def _normalize_timestamps_ist(series: pd.Series) -> pd.Series:
    """Parse timestamps safely and convert or localize to Asia/Kolkata."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.isna().all():
        naive = pd.to_datetime(series, errors="coerce", utc=False)
        if getattr(naive.dt, "tz", None) is None:
            return naive.dt.tz_localize(TIMEZONE)
        return naive.dt.tz_convert(TIMEZONE)
    return parsed.dt.tz_convert(TIMEZONE)


def _compute_causal_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's RSI(14) using strictly historical values up to t."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)
    return rsi


def _compute_causal_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder's ATR(14) using strictly historical values up to t."""
    prev_close = df["Close"].shift(1)
    tr_components = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    )
    true_range = tr_components.max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_causal_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich an OHLCV DataFrame with strictly causal EMA9, MA20, RSI14, ATR14."""
    out = df.copy()
    out["EMA9"] = out["Close"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["MA20"] = out["Close"].rolling(window=20, min_periods=20).mean()
    out["RSI14"] = _compute_causal_rsi(out["Close"], period=14)
    out["ATR14"] = _compute_causal_atr(out, period=14)
    return out


def _assign_chronological_splits(session_dates: pd.Series) -> tuple[pd.Series, int, int, int]:
    """Split unique trading dates chronologically into train / val / test."""
    unique_dates = sorted(session_dates.unique())
    n_days = len(unique_dates)
    if n_days < 10:
        raise ValueError(f"Expected at least 10 trading days for splitting, got {n_days}.")

    n_train = max(1, int(round(n_days * TRAIN_FRACTION)))
    n_val = max(1, int(round(n_days * VAL_FRACTION)))
    if n_train + n_val >= n_days:
        n_train = max(1, n_days - 2)
        n_val = 1
    n_test = n_days - n_train - n_val

    train_set = set(unique_dates[:n_train])
    val_set = set(unique_dates[n_train : n_train + n_val])

    def _map_split(d: str) -> str:
        if d in train_set:
            return "train"
        if d in val_set:
            return "val"
        return "test"

    return session_dates.map(_map_split), n_train, n_val, n_test


def resolve_interval_dirs(
    interval: str = DEFAULT_INTERVAL,
    raw_root: Path = RAW_DATA_DIR,
    processed_root: Path = PROCESSED_DATA_DIR,
) -> tuple[Path, Path]:
    """Resolve raw and processed directories (root for 5m, subfolder otherwise)."""
    if interval == DEFAULT_INTERVAL:
        return raw_root, processed_root
    return raw_root / interval, processed_root / interval


def preprocess_stock(
    stock: str,
    raw_dir: Path,
    processed_dir: Path,
    interval: str = DEFAULT_INTERVAL,
) -> PreprocessSummary:
    """Clean, validate, enrich with causal indicators, and save a single stock dataset."""
    raw_path = raw_dir / f"{stock}.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    df = pd.read_csv(raw_path)
    raw_rows = len(df)
    df = _standardize_columns(df)

    df["Timestamp"] = _normalize_timestamps_ist(df["Timestamp"])
    df = df.dropna(subset=["Timestamp"])

    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("Timestamp", ascending=True, kind="mergesort")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Timestamp"], keep="last")
    duplicates_removed = before_dedup - len(df)

    # Filter intraday intervals strictly to NSE regular session hours (09:15–15:25 IST).
    if interval != "1d":
        local_time = df["Timestamp"].dt.time
        in_session = (local_time >= SESSION_START) & (local_time <= SESSION_END)
        outside_session_removed = int((~in_session).sum())
        df = df.loc[in_session].copy()
    else:
        outside_session_removed = 0

    finite_mask = np.isfinite(df[["Open", "High", "Low", "Close", "Volume"]]).all(axis=1)
    ohlc_valid = (
        finite_mask
        & (df["Open"] > 0.0)
        & (df["High"] > 0.0)
        & (df["Low"] > 0.0)
        & (df["Close"] > 0.0)
        & (df["Volume"] >= 0.0)
        & (df["High"] >= df["Low"])
        & (df["High"] >= df["Open"])
        & (df["High"] >= df["Close"])
        & (df["Low"] <= df["Open"])
        & (df["Low"] <= df["Close"])
    )
    invalid_ohlcv_removed = int((~ohlc_valid).sum())
    df = df.loc[ohlc_valid].reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No valid OHLCV rows remain for {stock} after preprocessing.")

    df["SessionDate"] = df["Timestamp"].dt.strftime("%Y-%m-%d")
    df["IsSessionStart"] = df["SessionDate"] != df["SessionDate"].shift(1)

    df["Split"], train_days, val_days, test_days = _assign_chronological_splits(
        df["SessionDate"]
    )

    df = compute_causal_indicators(df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / f"{stock}.csv"
    df[OUTPUT_COLUMNS].to_csv(output_path, index=False)

    cleaned_rows = len(df)
    return PreprocessSummary(
        stock=stock,
        interval=interval,
        raw_rows=raw_rows,
        cleaned_rows=cleaned_rows,
        dropped_rows=raw_rows - cleaned_rows,
        duplicates_removed=duplicates_removed,
        outside_session_removed=outside_session_removed,
        invalid_ohlcv_removed=invalid_ohlcv_removed,
        trading_days=df["SessionDate"].nunique(),
        train_days=train_days,
        val_days=val_days,
        test_days=test_days,
        earliest_timestamp=str(df["Timestamp"].iloc[0]),
        latest_timestamp=str(df["Timestamp"].iloc[-1]),
        output_path=output_path,
    )


def print_summary(summaries: list[PreprocessSummary]) -> None:
    """Print preprocessing diagnostics for all processed stocks."""
    print("\n" + "=" * 76)
    print("PHASE 2.1: DATA PREPROCESSING & CAUSAL INDICATOR SUMMARY")
    print("=" * 76)
    for item in summaries:
        print(f"\n[{item.stock} | {item.interval}] -> {item.output_path}")
        print(
            f"  Raw / Cleaned rows       : {item.raw_rows} / {item.cleaned_rows} "
            f"(dropped: {item.dropped_rows})"
        )
        print(f"  Duplicates removed       : {item.duplicates_removed}")
        print(f"  Outside-session removed  : {item.outside_session_removed}")
        print(f"  Invalid OHLCV removed    : {item.invalid_ohlcv_removed}")
        print(
            f"  Trading days (T/V/Te)    : {item.trading_days} "
            f"({item.train_days} / {item.val_days} / {item.test_days})"
        )
        print(f"  Range (Asia/Kolkata)     : {item.earliest_timestamp} -> {item.latest_timestamp}")
    print("\n" + "=" * 76 + "\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for preprocessing."""
    parser = argparse.ArgumentParser(description="Preprocess raw NSE OHLCV CSVs.")
    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MINUTES.keys()),
        default=DEFAULT_INTERVAL,
        help="Interval to preprocess (default: 5m).",
    )
    parser.add_argument(
        "--stocks",
        nargs="+",
        default=None,
        help="Optional list of stock names (default: 4 core stocks).",
    )
    parser.add_argument(
        "--all-nifty10",
        action="store_true",
        help="Preprocess all 10 configured NIFTY 50 stocks.",
    )
    return parser.parse_args()


def main() -> int:
    """Run preprocessing for configured NSE stocks."""
    args = parse_args()
    raw_dir, processed_dir = resolve_interval_dirs(args.interval)

    if args.all_nifty10:
        selected_stocks = tuple(NIFTY50_TICKERS.keys())
    elif args.stocks:
        selected_stocks = tuple(s.upper().removesuffix(".NS") for s in args.stocks)
    else:
        selected_stocks = STOCKS

    summaries = [
        preprocess_stock(stock, raw_dir, processed_dir, interval=args.interval)
        for stock in selected_stocks
    ]
    print_summary(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
