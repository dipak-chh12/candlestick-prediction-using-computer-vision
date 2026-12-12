"""Phase 2.1: Historical OHLCV Data Preprocessing & Causal Indicator Pipeline.

Loads the raw 5-minute NSE datasets from `data/raw/`, standardizes schemas,
normalizes timestamps to Asia/Kolkata, validates market sessions and OHLCV
relationships, computes strictly causal technical indicators (MA20, RSI14, ATR14),
assigns chronological session-level train/val/test splits, and writes cleaned
datasets to `data/processed/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

STOCKS = ("RELIANCE", "TCS", "INFY", "HDFCBANK")
TIMEZONE = "Asia/Kolkata"

# NSE regular continuous trading session: 09:15 to 15:30 IST (last 5m bar opens 15:25).
SESSION_START = time(9, 15, 0)
SESSION_END = time(15, 25, 0)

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
    "MA20",
    "RSI14",
    "ATR14",
]


@dataclass
class PreprocessSummary:
    """Summary of preprocessing results for one stock."""

    stock: str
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
    """Parse timestamps and convert or localize to Asia/Kolkata."""
    parsed = pd.to_datetime(series, errors="coerce", utc=False)
    if getattr(parsed.dt, "tz", None) is None:
        return parsed.dt.tz_localize(TIMEZONE)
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
    # When avg_loss == 0 and avg_gain > 0, RSI is 100; when both are 0, RSI is 50.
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


def preprocess_stock(stock: str, raw_dir: Path, processed_dir: Path) -> PreprocessSummary:
    """Clean, validate, enrich with indicators, and save a single stock dataset."""
    raw_path = raw_dir / f"{stock}.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    df = pd.read_csv(raw_path)
    raw_rows = len(df)
    df = _standardize_columns(df)

    # Parse timestamps in Asia/Kolkata and drop unparseable rows.
    df["Timestamp"] = _normalize_timestamps_ist(df["Timestamp"])
    df = df.dropna(subset=["Timestamp"])

    # Enforce numeric OHLCV types before validating.
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sort chronologically and deduplicate timestamps (keep latest entry).
    df = df.sort_values("Timestamp", ascending=True, kind="mergesort")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Timestamp"], keep="last")
    duplicates_removed = before_dedup - len(df)

    # Filter strictly to NSE regular continuous session hours (09:15–15:25 IST).
    # Overnight gaps are naturally preserved without inserting synthetic candles.
    local_time = df["Timestamp"].dt.time
    in_session = (local_time >= SESSION_START) & (local_time <= SESSION_END)
    outside_session_removed = int((~in_session).sum())
    df = df.loc[in_session].copy()

    # Validate finite numbers, non-negative volume, positive prices, and OHLC geometry.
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

    # Track trading sessions explicitly to avoid treating overnight gaps as missing bars.
    df["SessionDate"] = df["Timestamp"].dt.strftime("%Y-%m-%d")
    df["IsSessionStart"] = df["SessionDate"] != df["SessionDate"].shift(1)

    # Assign chronological session-level splits (prevents rolling-window leakage).
    df["Split"], train_days, val_days, test_days = _assign_chronological_splits(
        df["SessionDate"]
    )

    # Compute strictly causal indicators using only current and past bars (<= t).
    df["MA20"] = df["Close"].rolling(window=20, min_periods=20).mean()
    df["RSI14"] = _compute_causal_rsi(df["Close"], period=14)
    df["ATR14"] = _compute_causal_atr(df, period=14)

    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / f"{stock}.csv"
    df[OUTPUT_COLUMNS].to_csv(output_path, index=False)

    cleaned_rows = len(df)
    return PreprocessSummary(
        stock=stock,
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
    """Print preprocessing diagnostics for all four stocks."""
    print("\n" + "=" * 76)
    print("PHASE 2.1: DATA PREPROCESSING & CAUSAL INDICATOR SUMMARY")
    print("=" * 76)
    for item in summaries:
        print(f"\n[{item.stock}] -> {item.output_path}")
        print(f"  Raw / Cleaned rows       : {item.raw_rows} / {item.cleaned_rows} (dropped: {item.dropped_rows})")
        print(f"  Duplicates removed       : {item.duplicates_removed}")
        print(f"  Outside-session removed  : {item.outside_session_removed}")
        print(f"  Invalid OHLCV removed    : {item.invalid_ohlcv_removed}")
        print(
            f"  Trading days (T/V/Te)    : {item.trading_days} "
            f"({item.train_days} / {item.val_days} / {item.test_days})"
        )
        print(f"  Range (Asia/Kolkata)     : {item.earliest_timestamp} -> {item.latest_timestamp}")
    print("\n" + "=" * 76 + "\n")


def main() -> int:
    """Run preprocessing for all configured NSE stocks."""
    summaries = [
        preprocess_stock(stock, RAW_DATA_DIR, PROCESSED_DATA_DIR) for stock in STOCKS
    ]
    print_summary(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
