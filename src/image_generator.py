"""Phase 2.2–2.4: Candlestick Image & Causal Label Generator.

Generates 224x224 RGB candlestick + volume (+ optional MA20) chart images from
non-leaking rolling windows of 60 completed 5-minute candles, assigns causal
ATR-thresholded directional labels (UP / DOWN / NEUTRAL) for the immediately
following intraday 5-minute candle, and exports `labels.csv` and
`dataset_index.csv` under `data/processed/`.

`render_candlestick_image()` is deterministic and stateless so the exact same
rendering logic can be imported directly during model training and inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
IMAGES_ROOT_DIR = PROCESSED_DATA_DIR / "images"
LABELS_CSV_PATH = PROCESSED_DATA_DIR / "labels.csv"
DATASET_INDEX_CSV_PATH = PROCESSED_DATA_DIR / "dataset_index.csv"

STOCKS = ("RELIANCE", "TCS", "INFY", "HDFCBANK")

WINDOW_SIZE = 60
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224

# Causal threshold multiplier applied to ATR14(t-1) / Close(t-1):
# tau(t) = 0.20 * (ATR14_{t-1} / Close_{t-1})
# Values in [-tau, +tau] are NEUTRAL; > +tau is UP; < -tau is DOWN.
ATR_THRESHOLD_MULTIPLIER = 0.20

CLASS_TO_ID: dict[str, int] = {
    "DOWN": 0,
    "NEUTRAL": 1,
    "UP": 2,
}

# Consistent RGB color palette across all stocks and splits.
BG_RGB = (13, 17, 23)
GRID_RGB = (28, 34, 43)
DIVIDER_RGB = (44, 52, 64)
SESSION_BREAK_RGB = (58, 68, 84)
BULL_RGB = (38, 166, 154)
BEAR_RGB = (239, 83, 80)
VOL_BULL_RGB = (26, 116, 108)
VOL_BEAR_RGB = (165, 58, 56)
MA20_RGB = (255, 179, 0)

# Chart layout geometry inside the 224x224 canvas.
MARGIN_X = 6
PRICE_TOP = 6
PRICE_BOTTOM = 164
DIVIDER_Y = 167
VOLUME_TOP = 170
VOLUME_BOTTOM = 218


@dataclass
class StockGenerationStats:
    """Per-stock image and label generation summary."""

    stock: str
    total_images: int
    train_count: int
    val_count: int
    test_count: int
    up_count: int
    down_count: int
    neutral_count: int


def render_candlestick_image(
    window_df: pd.DataFrame,
    include_ma20: bool = True,
) -> np.ndarray:
    """Render a 60-candle OHLCV (+ optional MA20) window as a 224x224 RGB image.

    Args:
        window_df: DataFrame containing exactly 60 chronologically ordered
            completed candles with columns Open, High, Low, Close, Volume
            (and optionally MA20 and IsSessionStart).
        include_ma20: Whether to overlay the MA20 curve on the price panel.

    Returns:
        NumPy uint8 RGB array of shape (224, 224, 3).
    """
    if len(window_df) != WINDOW_SIZE:
        raise ValueError(f"Expected exactly {WINDOW_SIZE} candles, got {len(window_df)}.")

    canvas = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BG_RGB, dtype=np.uint8)

    opens = window_df["Open"].to_numpy(dtype=np.float64)
    highs = window_df["High"].to_numpy(dtype=np.float64)
    lows = window_df["Low"].to_numpy(dtype=np.float64)
    closes = window_df["Close"].to_numpy(dtype=np.float64)
    volumes = window_df["Volume"].to_numpy(dtype=np.float64)

    has_ma20 = include_ma20 and ("MA20" in window_df.columns)
    ma20 = window_df["MA20"].to_numpy(dtype=np.float64) if has_ma20 else None

    # Compute price bounds strictly from this 60-candle input window.
    price_min = float(np.nanmin(lows))
    price_max = float(np.nanmax(highs))
    if ma20 is not None and np.isfinite(ma20).any():
        price_min = min(price_min, float(np.nanmin(ma20)))
        price_max = max(price_max, float(np.nanmax(ma20)))

    price_span = price_max - price_min
    pad = price_span * 0.04 if price_span > 0.0 else max(price_max * 0.002, 1e-4)
    y_min = price_min - pad
    y_max = price_max + pad
    y_range = max(y_max - y_min, 1e-8)

    plot_width = IMAGE_WIDTH - 2 * MARGIN_X
    price_height = PRICE_BOTTOM - PRICE_TOP
    vol_height = VOLUME_BOTTOM - VOLUME_TOP
    max_volume = float(np.nanmax(volumes)) if np.isfinite(volumes).any() else 0.0

    def _price_to_y(price: float) -> int:
        norm = (price - y_min) / y_range
        py = int(round(PRICE_BOTTOM - norm * price_height))
        return int(np.clip(py, PRICE_TOP, PRICE_BOTTOM))

    # Faint horizontal reference gridlines inside the price panel.
    for frac in (0.25, 0.50, 0.75):
        gy = int(round(PRICE_TOP + frac * price_height))
        cv2.line(canvas, (MARGIN_X, gy), (IMAGE_WIDTH - MARGIN_X - 1, gy), GRID_RGB, 1)

    # Panel divider separating candlesticks and volume.
    cv2.line(canvas, (MARGIN_X, DIVIDER_Y), (IMAGE_WIDTH - MARGIN_X - 1, DIVIDER_Y), DIVIDER_RGB, 1)

    # Optional vertical session-start markers if window bridges an overnight gap.
    if "IsSessionStart" in window_df.columns:
        session_starts = window_df["IsSessionStart"].to_numpy(dtype=bool)
        for idx in range(1, WINDOW_SIZE):
            if session_starts[idx]:
                bx = int(round(MARGIN_X + idx * (plot_width / WINDOW_SIZE)))
                for dy in range(PRICE_TOP, VOLUME_BOTTOM, 6):
                    cv2.line(
                        canvas,
                        (bx, dy),
                        (bx, min(dy + 2, VOLUME_BOTTOM)),
                        SESSION_BREAK_RGB,
                        1,
                    )

    slot_w = plot_width / WINDOW_SIZE
    ma_points: list[tuple[int, int]] = []

    for i in range(WINDOW_SIZE):
        x_center = int(round(MARGIN_X + (i + 0.5) * slot_w))
        x_left = max(MARGIN_X, x_center - 1)
        x_right = min(IMAGE_WIDTH - MARGIN_X - 1, x_center + 1)

        is_bull = closes[i] >= opens[i]
        candle_color = BULL_RGB if is_bull else BEAR_RGB
        vol_color = VOL_BULL_RGB if is_bull else VOL_BEAR_RGB

        y_high = _price_to_y(highs[i])
        y_low = _price_to_y(lows[i])
        y_open = _price_to_y(opens[i])
        y_close = _price_to_y(closes[i])

        # Draw wick first, then body on top.
        cv2.line(canvas, (x_center, y_high), (x_center, y_low), candle_color, 1)
        body_top = min(y_open, y_close)
        body_bottom = max(y_open, y_close)
        if body_bottom == body_top:
            body_bottom = min(PRICE_BOTTOM, body_top + 1)
        cv2.rectangle(canvas, (x_left, body_top), (x_right, body_bottom), candle_color, -1)

        # Draw volume bar scaled strictly to max volume inside this window.
        if max_volume > 0.0 and volumes[i] > 0.0:
            bar_h = max(1, int(round((volumes[i] / max_volume) * vol_height)))
            vol_top = max(VOLUME_TOP, VOLUME_BOTTOM - bar_h)
            cv2.rectangle(canvas, (x_left, vol_top), (x_right, VOLUME_BOTTOM), vol_color, -1)

        if ma20 is not None and np.isfinite(ma20[i]):
            ma_points.append((x_center, _price_to_y(ma20[i])))

    if len(ma_points) >= 2:
        pts = np.array(ma_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=False, color=MA20_RGB, thickness=1, lineType=cv2.LINE_AA)

    return canvas


def classify_target_return(
    target_return: float,
    atr14_prev: float,
    close_prev: float,
    multiplier: float = ATR_THRESHOLD_MULTIPLIER,
) -> tuple[str, int, float]:
    """Classify the next candle's open-to-close return using prior-candle ATR."""
    if atr14_prev <= 0.0 or close_prev <= 0.0:
        raise ValueError("ATR14_prev and Close_prev must be strictly positive.")

    threshold = multiplier * (atr14_prev / close_prev)
    if target_return > threshold:
        target_class = "UP"
    elif target_return < -threshold:
        target_class = "DOWN"
    else:
        target_class = "NEUTRAL"

    return target_class, CLASS_TO_ID[target_class], threshold


def generate_for_stock(
    stock: str,
    processed_dir: Path,
    images_root: Path,
    include_ma20: bool = True,
) -> tuple[list[dict], list[dict], StockGenerationStats]:
    """Generate candlestick images and causal labels for one stock."""
    csv_path = processed_dir / f"{stock}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["Timestamp_dt"] = pd.to_datetime(df["Timestamp"], errors="raise")
    if not df["Timestamp_dt"].is_monotonic_increasing:
        raise ValueError(f"{stock} dataset is not chronologically sorted.")

    stock_img_dir = images_root / stock
    stock_img_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale PNGs if regenerating so labels and image directory stay 1:1.
    for old_png in stock_img_dir.glob("*.png"):
        old_png.unlink()

    labels_rows: list[dict] = []
    index_rows: list[dict] = []
    sample_counter = 0

    split_counts = {"train": 0, "val": 0, "test": 0}
    class_counts = {"UP": 0, "DOWN": 0, "NEUTRAL": 0}

    # Process each chronological split independently so no window or target
    # ever shares candles across train / val / test boundaries.
    for split_name in ("train", "val", "test"):
        split_df = df[df["Split"] == split_name].reset_index(drop=True)
        if len(split_df) <= WINDOW_SIZE:
            continue

        for target_idx in range(WINDOW_SIZE, len(split_df)):
            window_df = split_df.iloc[target_idx - WINDOW_SIZE : target_idx]
            target_row = split_df.iloc[target_idx]

            # Respect session boundaries: do not predict across overnight gaps.
            if window_df["SessionDate"].iloc[-1] != target_row["SessionDate"]:
                continue

            # Require valid causal MA20 (when enabled) and causal ATR14 at t-1.
            if include_ma20 and window_df["MA20"].isna().any():
                continue

            atr14_prev = float(window_df["ATR14"].iloc[-1])
            close_prev = float(window_df["Close"].iloc[-1])
            if not np.isfinite(atr14_prev) or atr14_prev <= 0.0:
                continue

            target_open = float(target_row["Open"])
            target_close = float(target_row["Close"])
            target_return = (target_close - target_open) / target_open

            target_class, label_id, threshold = classify_target_return(
                target_return=target_return,
                atr14_prev=atr14_prev,
                close_prev=close_prev,
            )

            image_filename = f"{stock}_{sample_counter:05d}.png"
            image_abs_path = stock_img_dir / image_filename
            image_rel_path = str(image_abs_path.relative_to(PROJECT_ROOT))

            rgb_image = render_candlestick_image(window_df, include_ma20=include_ma20)
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(image_abs_path), bgr_image):
                raise IOError(f"Failed to write image: {image_abs_path}")

            window_start_ts = str(window_df["Timestamp"].iloc[0])
            window_end_ts = str(window_df["Timestamp"].iloc[-1])
            target_ts = str(target_row["Timestamp"])

            labels_rows.append(
                {
                    "image_path": image_rel_path,
                    "image_filename": image_filename,
                    "stock": stock,
                    "split": split_name,
                    "window_start_timestamp": window_start_ts,
                    "window_end_timestamp": window_end_ts,
                    "target_timestamp": target_ts,
                    "target_class": target_class,
                    "label": label_id,
                }
            )

            index_rows.append(
                {
                    "sample_id": f"{stock}_{sample_counter:05d}",
                    "image_path": image_rel_path,
                    "image_filename": image_filename,
                    "stock": stock,
                    "split": split_name,
                    "session_date": str(target_row["SessionDate"]),
                    "window_start_timestamp": window_start_ts,
                    "window_end_timestamp": window_end_ts,
                    "target_timestamp": target_ts,
                    "window_bars": WINDOW_SIZE,
                    "target_open": target_open,
                    "target_close": target_close,
                    "target_return": target_return,
                    "atr14_prev": atr14_prev,
                    "close_prev": close_prev,
                    "threshold": threshold,
                    "target_class": target_class,
                    "label": label_id,
                }
            )

            sample_counter += 1
            split_counts[split_name] += 1
            class_counts[target_class] += 1

    stats = StockGenerationStats(
        stock=stock,
        total_images=sample_counter,
        train_count=split_counts["train"],
        val_count=split_counts["val"],
        test_count=split_counts["test"],
        up_count=class_counts["UP"],
        down_count=class_counts["DOWN"],
        neutral_count=class_counts["NEUTRAL"],
    )
    return labels_rows, index_rows, stats


def print_generation_summary(
    stats_list: list[StockGenerationStats],
    index_df: pd.DataFrame,
) -> None:
    """Print per-stock image counts, split breakdown, and class distribution."""
    print("\n" + "=" * 76)
    print("PHASE 2.2–2.4: CANDLESTICK IMAGE & CAUSAL LABEL GENERATION SUMMARY")
    print("=" * 76)
    print(
        f"Threshold rule: tau(t) = {ATR_THRESHOLD_MULTIPLIER:.2f} * "
        "(ATR14_{t-1} / Close_{t-1}); labels DOWN=0, NEUTRAL=1, UP=2"
    )
    for st in stats_list:
        tot = max(st.total_images, 1)
        print(f"\n[{st.stock}] Total images: {st.total_images}")
        print(
            f"  Splits (train / val / test) : "
            f"{st.train_count} / {st.val_count} / {st.test_count}"
        )
        print(
            f"  Classes UP / DOWN / NEUTRAL : "
            f"{st.up_count} ({st.up_count / tot:.1%}) / "
            f"{st.down_count} ({st.down_count / tot:.1%}) / "
            f"{st.neutral_count} ({st.neutral_count / tot:.1%})"
        )

    overall_total = len(index_df)
    overall_counts = index_df["target_class"].value_counts().to_dict()
    print("\n" + "-" * 76)
    print(f"OVERALL DATASET: {overall_total} images")
    for cls in ("UP", "DOWN", "NEUTRAL"):
        cnt = int(overall_counts.get(cls, 0))
        pct = cnt / overall_total if overall_total else 0.0
        print(f"  {cls:<8}: {cnt:6d} ({pct:.1%})")
    print(f"Saved labels metadata : {LABELS_CSV_PATH}")
    print(f"Saved dataset index   : {DATASET_INDEX_CSV_PATH}")
    print("=" * 76 + "\n")


def main() -> int:
    """Generate candlestick images and metadata CSVs for all four stocks."""
    IMAGES_ROOT_DIR.mkdir(parents=True, exist_ok=True)
    all_labels: list[dict] = []
    all_index: list[dict] = []
    stats_list: list[StockGenerationStats] = []

    for stock in STOCKS:
        print(f"Generating 224x224 candlestick images for {stock}...")
        labels_rows, index_rows, stats = generate_for_stock(
            stock=stock,
            processed_dir=PROCESSED_DATA_DIR,
            images_root=IMAGES_ROOT_DIR,
            include_ma20=True,
        )
        all_labels.extend(labels_rows)
        all_index.extend(index_rows)
        stats_list.append(stats)

    labels_df = pd.DataFrame(all_labels)
    index_df = pd.DataFrame(all_index)

    labels_df.to_csv(LABELS_CSV_PATH, index=False)
    index_df.to_csv(DATASET_INDEX_CSV_PATH, index=False)

    print_generation_summary(stats_list, index_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
