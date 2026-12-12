"""Phase 2.2–2.4: Candlestick Image & Causal Label Generator.

Generates 224x224 RGB candlestick + EMA9/MA20 + volume + RSI14 chart images
from non-leaking rolling windows of completed candles, assigns causal
ATR-thresholded directional labels (DOWN=0, NEUTRAL=1, UP=2) for future
price movement, and exports `labels.csv` and `dataset_index.csv`.

`render_candlestick_image()` is deterministic and stateless so the exact same
rendering logic is shared across offline dataset creation, training, evaluation,
and live/replay inference.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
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
    WINDOW_SIZE,
)

IMAGE_WIDTH = IMAGE_SIZE
IMAGE_HEIGHT = IMAGE_SIZE

# Causal threshold multiplier applied to sqrt(horizon) * ATR14(t-1) / Close(t-1)
# Tuned so DOWN / NEUTRAL / UP stay well balanced across intraday & hourly bars.
ATR_THRESHOLD_MULTIPLIER = 0.22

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
EMA9_RGB = (79, 195, 247)
RSI_RGB = (186, 104, 200)
RSI_GUIDE_RGB = (60, 72, 90)

# Chart layout geometry inside the 224x224 canvas (Price + Volume + RSI14).
MARGIN_X = 6
PRICE_TOP = 6
PRICE_BOTTOM = 136
DIVIDER_1_Y = 139
VOLUME_TOP = 142
VOLUME_BOTTOM = 176
DIVIDER_2_Y = 179
RSI_TOP = 182
RSI_BOTTOM = 218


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
    include_ema9: bool = True,
    include_rsi14: bool = True,
    light_theme: bool = False,
) -> np.ndarray:
    """Render an OHLCV (+ EMA9, MA20, Volume, RSI14) window as a 224x224 RGB image.

    Supports any window length <= 60 (default 60) cleanly scaled across the canvas.
    When `light_theme=True`, renders with a clean white background matching the UI.
    """
    n_bars = len(window_df)
    if n_bars < 10:
        raise ValueError(f"Expected at least 10 candles for chart rendering, got {n_bars}.")

    if light_theme:
        bg_rgb = (255, 255, 255)
        grid_rgb = (241, 245, 249)
        divider_rgb = (226, 232, 240)
        session_rgb = (203, 213, 225)
        bull_rgb = (16, 185, 129)
        bear_rgb = (239, 68, 68)
        vol_bull_rgb = (167, 243, 208)
        vol_bear_rgb = (254, 202, 202)
        ma20_rgb = (245, 158, 11)
        ema9_rgb = (14, 165, 233)
        rsi_rgb = (139, 92, 246)
        rsi_guide_rgb = (226, 232, 240)
    else:
        bg_rgb = BG_RGB
        grid_rgb = GRID_RGB
        divider_rgb = DIVIDER_RGB
        session_rgb = SESSION_BREAK_RGB
        bull_rgb = BULL_RGB
        bear_rgb = BEAR_RGB
        vol_bull_rgb = VOL_BULL_RGB
        vol_bear_rgb = VOL_BEAR_RGB
        ma20_rgb = MA20_RGB
        ema9_rgb = EMA9_RGB
        rsi_rgb = RSI_RGB
        rsi_guide_rgb = RSI_GUIDE_RGB

    canvas = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), bg_rgb, dtype=np.uint8)

    opens = window_df["Open"].to_numpy(dtype=np.float64)
    highs = window_df["High"].to_numpy(dtype=np.float64)
    lows = window_df["Low"].to_numpy(dtype=np.float64)
    closes = window_df["Close"].to_numpy(dtype=np.float64)
    volumes = window_df["Volume"].to_numpy(dtype=np.float64)

    ma20 = (
        window_df["MA20"].to_numpy(dtype=np.float64)
        if include_ma20 and ("MA20" in window_df.columns)
        else None
    )
    ema9 = (
        window_df["EMA9"].to_numpy(dtype=np.float64)
        if include_ema9 and ("EMA9" in window_df.columns)
        else None
    )
    rsi14 = (
        window_df["RSI14"].to_numpy(dtype=np.float64)
        if include_rsi14 and ("RSI14" in window_df.columns)
        else None
    )

    # Price bounds strictly from this input window (no future data).
    price_min = float(np.nanmin(lows))
    price_max = float(np.nanmax(highs))
    for curve in (ma20, ema9):
        if curve is not None and np.isfinite(curve).any():
            price_min = min(price_min, float(np.nanmin(curve)))
            price_max = max(price_max, float(np.nanmax(curve)))

    price_span = price_max - price_min
    pad = price_span * 0.04 if price_span > 0.0 else max(price_max * 0.002, 1e-4)
    y_min = price_min - pad
    y_max = price_max + pad
    y_range = max(y_max - y_min, 1e-8)

    plot_width = IMAGE_WIDTH - 2 * MARGIN_X
    price_height = PRICE_BOTTOM - PRICE_TOP
    vol_height = VOLUME_BOTTOM - VOLUME_TOP
    rsi_height = RSI_BOTTOM - RSI_TOP
    max_volume = float(np.nanmax(volumes)) if np.isfinite(volumes).any() else 0.0

    def _price_to_y(price: float) -> int:
        norm = (price - y_min) / y_range
        py = int(round(PRICE_BOTTOM - norm * price_height))
        return int(np.clip(py, PRICE_TOP, PRICE_BOTTOM))

    def _rsi_to_y(val: float) -> int:
        norm = np.clip(val, 0.0, 100.0) / 100.0
        ry = int(round(RSI_BOTTOM - norm * rsi_height))
        return int(np.clip(ry, RSI_TOP, RSI_BOTTOM))

    # Price reference gridlines
    for frac in (0.25, 0.50, 0.75):
        gy = int(round(PRICE_TOP + frac * price_height))
        cv2.line(canvas, (MARGIN_X, gy), (IMAGE_WIDTH - MARGIN_X - 1, gy), grid_rgb, 1)

    # Panel dividers
    cv2.line(canvas, (MARGIN_X, DIVIDER_1_Y), (IMAGE_WIDTH - MARGIN_X - 1, DIVIDER_1_Y), divider_rgb, 1)
    cv2.line(canvas, (MARGIN_X, DIVIDER_2_Y), (IMAGE_WIDTH - MARGIN_X - 1, DIVIDER_2_Y), divider_rgb, 1)

    # RSI 30 / 70 overbought/oversold guide lines
    for level in (30.0, 70.0):
        ry = _rsi_to_y(level)
        cv2.line(canvas, (MARGIN_X, ry), (IMAGE_WIDTH - MARGIN_X - 1, ry), rsi_guide_rgb, 1)

    # Session-start dashed vertical markers
    if "IsSessionStart" in window_df.columns:
        session_starts = window_df["IsSessionStart"].to_numpy(dtype=bool)
        for idx in range(1, n_bars):
            if session_starts[idx]:
                bx = int(round(MARGIN_X + idx * (plot_width / n_bars)))
                for dy in range(PRICE_TOP, RSI_BOTTOM, 6):
                    cv2.line(
                        canvas,
                        (bx, dy),
                        (bx, min(dy + 2, RSI_BOTTOM)),
                        session_rgb,
                        1,
                    )

    slot_w = plot_width / n_bars
    half_body = max(1, min(3, int(slot_w * 0.35)))
    ma_points: list[tuple[int, int]] = []
    ema_points: list[tuple[int, int]] = []
    rsi_points: list[tuple[int, int]] = []

    for i in range(n_bars):
        x_center = int(round(MARGIN_X + (i + 0.5) * slot_w))
        x_left = max(MARGIN_X, x_center - half_body)
        x_right = min(IMAGE_WIDTH - MARGIN_X - 1, x_center + half_body)

        is_bull = closes[i] >= opens[i]
        candle_color = bull_rgb if is_bull else bear_rgb
        vol_color = vol_bull_rgb if is_bull else vol_bear_rgb

        y_high = _price_to_y(highs[i])
        y_low = _price_to_y(lows[i])
        y_open = _price_to_y(opens[i])
        y_close = _price_to_y(closes[i])

        cv2.line(canvas, (x_center, y_high), (x_center, y_low), candle_color, 1)
        body_top = min(y_open, y_close)
        body_bottom = max(y_open, y_close)
        if body_bottom == body_top:
            body_bottom = min(PRICE_BOTTOM, body_top + 1)
        cv2.rectangle(canvas, (x_left, body_top), (x_right, body_bottom), candle_color, -1)

        if max_volume > 0.0 and volumes[i] > 0.0:
            bar_h = max(1, int(round((volumes[i] / max_volume) * vol_height)))
            vol_top = max(VOLUME_TOP, VOLUME_BOTTOM - bar_h)
            cv2.rectangle(canvas, (x_left, vol_top), (x_right, VOLUME_BOTTOM), vol_color, -1)

        if ma20 is not None and np.isfinite(ma20[i]):
            ma_points.append((x_center, _price_to_y(ma20[i])))
        if ema9 is not None and np.isfinite(ema9[i]):
            ema_points.append((x_center, _price_to_y(ema9[i])))
        if rsi14 is not None and np.isfinite(rsi14[i]):
            rsi_points.append((x_center, _rsi_to_y(rsi14[i])))

    if len(ma_points) >= 2:
        pts = np.array(ma_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=False, color=ma20_rgb, thickness=1, lineType=cv2.LINE_AA)
    if len(ema_points) >= 2:
        pts = np.array(ema_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=False, color=ema9_rgb, thickness=1, lineType=cv2.LINE_AA)
    if len(rsi_points) >= 2:
        pts = np.array(rsi_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=False, color=rsi_rgb, thickness=1, lineType=cv2.LINE_AA)

    return canvas


def classify_target_return(
    target_return: float,
    atr14_prev: float,
    close_prev: float,
    multiplier: float = ATR_THRESHOLD_MULTIPLIER,
    horizon: int = 1,
) -> tuple[str, int, float]:
    """Classify future return using prior-candle ATR scaled by sqrt(horizon)."""
    if atr14_prev <= 0.0 or close_prev <= 0.0:
        raise ValueError("ATR14_prev and Close_prev must be strictly positive.")

    threshold = multiplier * float(np.sqrt(max(horizon, 1))) * (atr14_prev / close_prev)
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
    window_size: int = WINDOW_SIZE,
    horizon: int = 1,
    stride: int = 1,
    atr_multiplier: float = ATR_THRESHOLD_MULTIPLIER,
    allow_overnight_target: bool = False,
    include_ma20: bool = True,
) -> tuple[list[dict], list[dict], StockGenerationStats]:
    """Generate candlestick images and strictly causal labels for one stock."""
    csv_path = processed_dir / f"{stock}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["Timestamp_dt"] = pd.to_datetime(df["Timestamp"], errors="raise", utc=True)
    if not df["Timestamp_dt"].is_monotonic_increasing:
        raise ValueError(f"{stock} dataset is not chronologically sorted.")

    stock_img_dir = images_root / stock
    stock_img_dir.mkdir(parents=True, exist_ok=True)
    for old_png in stock_img_dir.glob("*.png"):
        old_png.unlink()

    labels_rows: list[dict] = []
    index_rows: list[dict] = []
    sample_counter = 0

    split_counts = {"train": 0, "val": 0, "test": 0}
    class_counts = {"UP": 0, "DOWN": 0, "NEUTRAL": 0}

    for split_name in ("train", "val", "test"):
        split_df = df[df["Split"] == split_name].reset_index(drop=True)
        if len(split_df) < window_size + horizon:
            continue

        # Target candle is at target_idx (for h=1) .. target_idx + horizon - 1.
        for target_idx in range(window_size, len(split_df) - horizon + 1, max(1, stride)):
            window_df = split_df.iloc[target_idx - window_size : target_idx]
            target_row = split_df.iloc[target_idx + horizon - 1]

            if (not allow_overnight_target) and (
                window_df["SessionDate"].iloc[-1] != target_row["SessionDate"]
            ):
                continue

            if include_ma20 and window_df["MA20"].isna().any():
                continue

            atr14_prev = float(window_df["ATR14"].iloc[-1])
            close_prev = float(window_df["Close"].iloc[-1])
            if not np.isfinite(atr14_prev) or atr14_prev <= 0.0 or close_prev <= 0.0:
                continue

            target_open = float(split_df.iloc[target_idx]["Open"])
            target_close = float(target_row["Close"])
            # Strictly causal close-to-close return from last visible candle t-1 to t+h-1.
            target_return = (target_close - close_prev) / close_prev

            target_class, label_id, threshold = classify_target_return(
                target_return=target_return,
                atr14_prev=atr14_prev,
                close_prev=close_prev,
                multiplier=atr_multiplier,
                horizon=horizon,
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
                    "window_bars": window_size,
                    "horizon_bars": horizon,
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
    labels_path: Path,
    index_path: Path,
    atr_multiplier: float,
    horizon: int,
) -> None:
    """Print per-stock image counts, split breakdown, and class distribution."""
    print("\n" + "=" * 76)
    print("PHASE 2.2–2.4: CANDLESTICK IMAGE & CAUSAL LABEL GENERATION SUMMARY")
    print("=" * 76)
    print(
        f"Threshold rule: tau = {atr_multiplier:.2f} * sqrt({horizon}) * "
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
    overall_counts = index_df["target_class"].value_counts().to_dict() if overall_total else {}
    print("\n" + "-" * 76)
    print(f"OVERALL DATASET: {overall_total} images")
    for cls in ("UP", "DOWN", "NEUTRAL"):
        cnt = int(overall_counts.get(cls, 0))
        pct = cnt / overall_total if overall_total else 0.0
        print(f"  {cls:<8}: {cnt:6d} ({pct:.1%})")
    print(f"Saved labels metadata : {labels_path}")
    print(f"Saved dataset index   : {index_path}")
    print("=" * 76 + "\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for candlestick image generation."""
    parser = argparse.ArgumentParser(description="Generate 224x224 candlestick images and causal labels.")
    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MINUTES.keys()),
        default=DEFAULT_INTERVAL,
        help="Processed interval folder (default: 5m -> data/processed/).",
    )
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--atr-multiplier", type=float, default=ATR_THRESHOLD_MULTIPLIER)
    parser.add_argument(
        "--allow-overnight-target",
        action="store_true",
        help="Allow target horizon to span across overnight sessions (recommended for 1h/1d).",
    )
    parser.add_argument("--stocks", nargs="+", default=None)
    parser.add_argument("--all-nifty10", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Generate candlestick images and metadata CSVs for selected stocks."""
    args = parse_args()
    processed_dir = (
        PROCESSED_DATA_DIR if args.interval == DEFAULT_INTERVAL else PROCESSED_DATA_DIR / args.interval
    )
    images_root = processed_dir / "images"
    labels_path = processed_dir / "labels.csv"
    index_path = processed_dir / "dataset_index.csv"

    if args.all_nifty10:
        selected_stocks = tuple(NIFTY50_TICKERS.keys())
    elif args.stocks:
        selected_stocks = tuple(s.upper().removesuffix(".NS") for s in args.stocks)
    else:
        selected_stocks = STOCKS

    allow_overnight = args.allow_overnight_target or (args.interval in ("1h", "1d"))

    images_root.mkdir(parents=True, exist_ok=True)
    all_labels: list[dict] = []
    all_index: list[dict] = []
    stats_list: list[StockGenerationStats] = []

    for stock in selected_stocks:
        print(f"Generating 224x224 candlestick images for {stock} ({args.interval})...")
        labels_rows, index_rows, stats = generate_for_stock(
            stock=stock,
            processed_dir=processed_dir,
            images_root=images_root,
            window_size=args.window_size,
            horizon=args.horizon,
            stride=args.stride,
            atr_multiplier=args.atr_multiplier,
            allow_overnight_target=allow_overnight,
            include_ma20=True,
        )
        all_labels.extend(labels_rows)
        all_index.extend(index_rows)
        stats_list.append(stats)

    labels_df = pd.DataFrame(all_labels)
    index_df = pd.DataFrame(all_index)

    labels_df.to_csv(labels_path, index=False)
    index_df.to_csv(index_path, index=False)

    print_generation_summary(
        stats_list=stats_list,
        index_df=index_df,
        labels_path=labels_path,
        index_path=index_path,
        atr_multiplier=args.atr_multiplier,
        horizon=args.horizon,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
