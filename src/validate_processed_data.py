"""Phase 2.6: Validation Script for Processed Datasets, Images, and Labels.

Verifies:
- Processed OHLCV + indicator datasets exist and are valid.
- `labels.csv` and `dataset_index.csv` exist and align 1:1 with PNG files on disk.
- Every image is readable and has exact dimensions (224, 224, 3).
- Target classes are strictly in {UP, DOWN, NEUTRAL} with consistent integer labels.
- Strict temporal / split leakage prevention:
  * window_start < window_end < target_timestamp (target candle excluded).
  * No candle or timestamp overlap across train / val / test splits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import pandas as pd

from src.config import (
    CLASS_TO_ID,
    DEFAULT_INTERVAL,
    IMAGE_SIZE,
    INTERVAL_MINUTES,
    NIFTY50_TICKERS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    STOCKS,
)

VALID_CLASSES = {"UP", "DOWN", "NEUTRAL"}
EXPECTED_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)

REQUIRED_PROCESSED_COLS = [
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

REQUIRED_LABEL_COLS = [
    "image_path",
    "image_filename",
    "stock",
    "split",
    "window_start_timestamp",
    "window_end_timestamp",
    "target_timestamp",
    "target_class",
    "label",
]


def _validate_processed_csvs(
    processed_dir: Path, stocks: tuple[str, ...]
) -> list[str]:
    """Verify cleaned stock CSV files and their chronological order."""
    errors: list[str] = []
    for stock in stocks:
        csv_path = processed_dir / f"{stock}.csv"
        if not csv_path.exists():
            errors.append(f"Missing processed dataset: {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        missing_cols = [c for c in REQUIRED_PROCESSED_COLS if c not in df.columns]
        if missing_cols:
            errors.append(f"{stock}.csv missing columns: {missing_cols}")
            continue

        ts = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
        if ts.isna().any():
            errors.append(f"{stock}.csv contains invalid timestamps.")
        elif not ts.is_monotonic_increasing or not ts.is_unique:
            errors.append(f"{stock}.csv timestamps are not strictly increasing and unique.")

        if (df["High"] < df["Low"]).any() or (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
            errors.append(f"{stock}.csv failed OHLC sanity checks.")

        train_ts = ts[df["Split"] == "train"]
        val_ts = ts[df["Split"] == "val"]
        test_ts = ts[df["Split"] == "test"]
        if train_ts.empty or val_ts.empty or test_ts.empty:
            errors.append(f"{stock}.csv has an empty split.")
        elif not (train_ts.max() < val_ts.min() and val_ts.max() < test_ts.min()):
            errors.append(f"{stock}.csv splits are not strictly chronological.")

    return errors


def _validate_metadata_and_images(
    processed_dir: Path, stocks: tuple[str, ...]
) -> tuple[list[str], pd.DataFrame | None]:
    """Verify labels.csv, dataset_index.csv, 224x224 images, and zero leakage."""
    errors: list[str] = []
    labels_path = processed_dir / "labels.csv"
    index_path = processed_dir / "dataset_index.csv"
    images_root = processed_dir / "images"

    if not labels_path.exists():
        errors.append(f"Missing labels file: {labels_path}")
    if not index_path.exists():
        errors.append(f"Missing dataset index file: {index_path}")
    if errors:
        return errors, None

    labels_df = pd.read_csv(labels_path)
    index_df = pd.read_csv(index_path)

    missing_label_cols = [c for c in REQUIRED_LABEL_COLS if c not in labels_df.columns]
    if missing_label_cols:
        errors.append(f"labels.csv missing columns: {missing_label_cols}")
        return errors, None

    if len(labels_df) != len(index_df):
        errors.append(
            f"Row count mismatch: labels.csv ({len(labels_df)}) != dataset_index.csv ({len(index_df)})."
        )

    if labels_df["image_path"].duplicated().any():
        errors.append("Duplicate image_path entries found in labels.csv.")

    observed_classes = set(labels_df["target_class"].dropna().unique())
    if not observed_classes.issubset(VALID_CLASSES):
        errors.append(f"Invalid target classes found: {observed_classes - VALID_CLASSES}")

    expected_numeric = labels_df["target_class"].map(CLASS_TO_ID)
    if (labels_df["label"] != expected_numeric).any():
        errors.append("Mismatch between target_class and numerical label column.")

    w_start = pd.to_datetime(index_df["window_start_timestamp"], utc=True)
    w_end = pd.to_datetime(index_df["window_end_timestamp"], utc=True)
    t_ts = pd.to_datetime(index_df["target_timestamp"], utc=True)

    if not (w_start < w_end).all():
        errors.append("Found window_start_timestamp >= window_end_timestamp.")
    if not (w_end < t_ts).all():
        errors.append("Leakage detected: window_end_timestamp >= target_timestamp.")

    for stock in stocks:
        sub = index_df[index_df["stock"] == stock]
        if sub.empty:
            errors.append(f"No generated samples found for stock {stock}.")
            continue
        sub_ws = pd.to_datetime(sub["window_start_timestamp"], utc=True)
        sub_tt = pd.to_datetime(sub["target_timestamp"], utc=True)

        tr_mask = sub["split"] == "train"
        va_mask = sub["split"] == "val"
        te_mask = sub["split"] == "test"

        if not (sub_tt[tr_mask].max() < sub_ws[va_mask].min()):
            errors.append(f"Split leakage in {stock}: train targets overlap val windows.")
        if not (sub_tt[va_mask].max() < sub_ws[te_mask].min()):
            errors.append(f"Split leakage in {stock}: val targets overlap test windows.")

    expected_paths: set[Path] = set()
    unreadable_count = 0
    bad_shape_count = 0

    for rel_path in labels_df["image_path"]:
        img_path = (PROJECT_ROOT / str(rel_path)).resolve()
        expected_paths.add(img_path)
        if not img_path.exists():
            unreadable_count += 1
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            unreadable_count += 1
        elif img.shape != EXPECTED_SHAPE:
            bad_shape_count += 1

    if unreadable_count > 0:
        errors.append(f"Found {unreadable_count} missing or unreadable image files.")
    if bad_shape_count > 0:
        errors.append(f"Found {bad_shape_count} images whose shape != {EXPECTED_SHAPE}.")

    disk_pngs = {p.resolve() for p in images_root.rglob("*.png")}
    orphan_pngs = disk_pngs - expected_paths
    if orphan_pngs:
        errors.append(f"Found {len(orphan_pngs)} orphan PNG files without metadata.")

    return errors, index_df


def print_report(errors: list[str], index_df: pd.DataFrame | None, stocks: tuple[str, ...]) -> None:
    """Print the validation status and per-stock class distribution summary."""
    print("\n" + "=" * 76)
    print("PHASE 2.6: PROCESSED DATA & CANDLESTICK IMAGE VALIDATION REPORT")
    print("=" * 76)

    if index_df is not None and not index_df.empty:
        for stock in stocks:
            sub = index_df[index_df["stock"] == stock]
            total = len(sub)
            counts = sub["target_class"].value_counts().to_dict()
            splits = sub["split"].value_counts().to_dict()
            print(f"\n[{stock}] Samples: {total}")
            print(
                f"  Splits (train / val / test) : "
                f"{splits.get('train', 0)} / {splits.get('val', 0)} / {splits.get('test', 0)}"
            )
            print(
                f"  Classes UP / DOWN / NEUTRAL : "
                f"{counts.get('UP', 0)} ({counts.get('UP', 0) / max(total, 1):.1%}) / "
                f"{counts.get('DOWN', 0)} ({counts.get('DOWN', 0) / max(total, 1):.1%}) / "
                f"{counts.get('NEUTRAL', 0)} ({counts.get('NEUTRAL', 0) / max(total, 1):.1%})"
            )

        total_all = len(index_df)
        overall_counts = index_df["target_class"].value_counts().to_dict()
        print("\n" + "-" * 76)
        print(f"OVERALL VERIFIED SAMPLES: {total_all}")
        for cls in ("UP", "DOWN", "NEUTRAL"):
            cnt = int(overall_counts.get(cls, 0))
            print(f"  {cls:<8}: {cnt:6d} ({cnt / max(total_all, 1):.1%})")

    print("\n" + "-" * 76)
    if errors:
        print(f"VALIDATION STATUS: FAIL ({len(errors)} error(s))")
        for err in errors:
            print(f"  - {err}")
    else:
        print(
            "VALIDATION STATUS: PASS (all processed datasets, 224x224 RGB images, "
            "labels, and leakage checks passed)"
        )
    print("=" * 76 + "\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for processed data validation."""
    parser = argparse.ArgumentParser(description="Validate processed datasets and PNG images.")
    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MINUTES.keys()),
        default=DEFAULT_INTERVAL,
    )
    parser.add_argument("--stocks", nargs="+", default=None)
    parser.add_argument("--all-nifty10", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Run all Phase 2 validation checks."""
    args = parse_args()
    processed_dir = (
        PROCESSED_DATA_DIR if args.interval == DEFAULT_INTERVAL else PROCESSED_DATA_DIR / args.interval
    )
    if args.all_nifty10:
        stocks = tuple(NIFTY50_TICKERS.keys())
    elif args.stocks:
        stocks = tuple(s.upper().removesuffix(".NS") for s in args.stocks)
    else:
        stocks = STOCKS

    errors = _validate_processed_csvs(processed_dir, stocks)
    meta_errors, index_df = _validate_metadata_and_images(processed_dir, stocks)
    errors.extend(meta_errors)
    print_report(errors, index_df, stocks)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
