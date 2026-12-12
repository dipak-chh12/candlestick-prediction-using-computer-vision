"""Phase 1: Dataset Validation Script for Raw 5-Minute OHLCV CSV Files.

Verifies that all four expected NSE stock CSV files exist in `data/raw/`,
are readable, have valid OHLCV schemas, contain no missing or duplicate
timestamps, are chronologically ordered, and satisfy basic OHLCV invariants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_FILES = [
    "RELIANCE.csv",
    "TCS.csv",
    "INFY.csv",
    "HDFCBANK.csv",
]

REQUIRED_COLUMNS = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass
class ValidationResult:
    """Validation outcome and summary metrics for a single CSV file."""

    filename: str
    file_path: Path
    passed: bool
    num_records: int = 0
    trading_days: int = 0
    earliest_timestamp: str = "N/A"
    latest_timestamp: str = "N/A"
    missing_values: int = 0
    duplicate_timestamps: int = 0
    errors: list[str] = field(default_factory=list)


def validate_csv(file_path: Path) -> ValidationResult:
    """Validate schema, data integrity, and OHLCV sanity for one CSV file."""
    result = ValidationResult(
        filename=file_path.name,
        file_path=file_path,
        passed=False,
    )

    if not file_path.exists():
        result.errors.append(f"File does not exist: {file_path}")
        return result

    if file_path.stat().st_size == 0:
        result.errors.append("File is empty (0 bytes).")
        return result

    try:
        df = pd.read_csv(file_path)
    except Exception as exc:  # noqa: BLE001
        result.errors.append(f"Failed to read CSV: {exc}")
        return result

    if df.empty:
        result.errors.append("CSV contains headers only and 0 data rows.")
        return result

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        result.errors.append(f"Missing required columns: {missing_cols}")
        return result

    if list(df.columns) != REQUIRED_COLUMNS:
        result.errors.append(
            f"Unexpected column layout {list(df.columns)}; expected {REQUIRED_COLUMNS}."
        )

    # Validate Timestamp parsing, ordering, and uniqueness.
    parsed_ts = pd.to_datetime(df["Timestamp"], errors="coerce")
    invalid_ts_count = int(parsed_ts.isna().sum())
    if invalid_ts_count > 0:
        result.errors.append(f"Found {invalid_ts_count} unparseable Timestamp values.")

    if invalid_ts_count == 0:
        if not parsed_ts.is_monotonic_increasing:
            result.errors.append("Timestamps are not sorted in chronological order.")
        dup_count = int(parsed_ts.duplicated().sum())
        result.duplicate_timestamps = dup_count
        if dup_count > 0:
            result.errors.append(f"Found {dup_count} duplicate timestamps.")

        result.earliest_timestamp = str(parsed_ts.iloc[0])
        result.latest_timestamp = str(parsed_ts.iloc[-1])
        result.trading_days = int(parsed_ts.dt.date.nunique())

    # Validate numeric OHLCV columns and missing values.
    numeric_df = pd.DataFrame(index=df.index)
    for col in NUMERIC_COLUMNS:
        numeric_df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_ohlcv = int(numeric_df.isna().sum().sum())
    result.missing_values = invalid_ts_count + missing_ohlcv
    if missing_ohlcv > 0:
        result.errors.append(f"Found {missing_ohlcv} missing or non-numeric OHLCV cells.")

    if missing_ohlcv == 0:
        if (numeric_df["High"] < numeric_df["Low"]).any():
            result.errors.append("Invalid OHLC rows found where High < Low.")
        if (numeric_df["High"] < numeric_df["Open"]).any() or (
            numeric_df["High"] < numeric_df["Close"]
        ).any():
            result.errors.append("Invalid OHLC rows found where High < Open or High < Close.")
        if (numeric_df["Low"] > numeric_df["Open"]).any() or (
            numeric_df["Low"] > numeric_df["Close"]
        ).any():
            result.errors.append("Invalid OHLC rows found where Low > Open or Low > Close.")
        if (numeric_df[["Open", "High", "Low", "Close"]] <= 0).any().any():
            result.errors.append("Non-positive price values found in OHLC columns.")
        if (numeric_df["Volume"] < 0).any():
            result.errors.append("Negative values found in Volume column.")

    result.num_records = len(df)
    result.passed = len(result.errors) == 0
    return result


def print_validation_report(results: list[ValidationResult]) -> None:
    """Print a structured validation report for all checked datasets."""
    print("\n" + "=" * 72)
    print("PHASE 1: DATASET VALIDATION REPORT")
    print("=" * 72)
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"\n[{res.filename}] - Status: {status}")
        print(f"  Path                : {res.file_path}")
        print(f"  Records             : {res.num_records}")
        print(f"  Trading days        : {res.trading_days}")
        print(f"  Earliest timestamp  : {res.earliest_timestamp}")
        print(f"  Latest timestamp    : {res.latest_timestamp}")
        print(f"  Missing values      : {res.missing_values}")
        print(f"  Duplicate timestamps: {res.duplicate_timestamps}")
        if res.errors:
            print("  Errors:")
            for err in res.errors:
                print(f"    - {err}")

    passed_count = sum(1 for r in results if r.passed)
    print("\n" + "=" * 72)
    print(f"Validation Summary: {passed_count}/{len(results)} datasets passed.")
    print("=" * 72 + "\n")


def main() -> int:
    """Validate all four expected raw stock CSV datasets."""
    results = [validate_csv(RAW_DATA_DIR / filename) for filename in EXPECTED_FILES]
    print_validation_report(results)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
