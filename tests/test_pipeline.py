"""Unit tests for causal data, image rendering, normalization, and SQLite prediction store."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_collector import drop_incomplete_candle
from src.dataset import preprocess_rgb_array
from src.explainability import compute_attention_overlay, detect_recent_patterns
from src.image_generator import classify_target_return, render_candlestick_image
from src.predict import PredictionResult, PredictionStore, apply_confidence_gate
from src.preprocess import compute_causal_indicators
from src.cnn_model import build_cnn_model
import torch


def _make_sample_ohlcv(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    ts = pd.date_range("2026-11-01 09:15:00+05:30", periods=n, freq="1h")
    close = 1000.0 + np.cumsum(rng.normal(0.0, 2.0, size=n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + np.abs(rng.normal(1.0, 0.5, size=n))
    low = np.minimum(open_, close) - np.abs(rng.normal(1.0, 0.5, size=n))
    vol = rng.integers(10_000, 100_000, size=n)
    df = pd.DataFrame(
        {
            "Timestamp": ts,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
            "IsSessionStart": [i % 7 == 0 for i in range(n)],
        }
    )
    return compute_causal_indicators(df)


def test_drop_incomplete_candle() -> None:
    df = pd.DataFrame(
        {
            "Timestamp": [
                "2026-12-11 14:15:00+05:30",
                "2026-12-11 15:15:00+05:30",
            ],
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.5],
            "Close": [101.0, 102.5],
            "Volume": [1000, 500],
        }
    )
    now = pd.Timestamp("2026-12-11 15:40:00+05:30")
    out = drop_incomplete_candle(df, interval="1h", now_ist=now)
    assert len(out) == 1
    assert out["Close"].iloc[-1] == 101.0


def test_render_candlestick_image_shape_and_dtype() -> None:
    df = _make_sample_ohlcv(80).iloc[-60:]
    img = render_candlestick_image(df)
    assert img.shape == (224, 224, 3)
    assert img.dtype == np.uint8


def test_preprocess_rgb_array_uint8_low_values() -> None:
    arr = np.ones((224, 224, 3), dtype=np.uint8)
    tensor = preprocess_rgb_array(arr)
    assert tuple(tensor.shape) == (3, 224, 224)
    assert float(tensor.max()) < -0.99


def test_classify_target_return_thresholds() -> None:
    cls_up, id_up, _ = classify_target_return(0.01, atr14_prev=5.0, close_prev=1000.0)
    cls_dn, id_dn, _ = classify_target_return(-0.01, atr14_prev=5.0, close_prev=1000.0)
    cls_neu, id_neu, _ = classify_target_return(0.0001, atr14_prev=5.0, close_prev=1000.0)
    assert (cls_up, id_up) == ("UP", 2)
    assert (cls_dn, id_dn) == ("DOWN", 0)
    assert (cls_neu, id_neu) == ("NEUTRAL", 1)


def test_prediction_store_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "test_preds.db"
    store = PredictionStore(db_path=db_path)
    res = PredictionResult(
        symbol="RELIANCE",
        ticker="RELIANCE.NS",
        interval="1h",
        model_name="resnet18",
        mode="live",
        window_start_timestamp="2026-12-01 09:15:00+05:30",
        window_end_timestamp="2026-12-11 14:15:00+05:30",
        target_timestamp="2026-12-11 15:15:00+05:30",
        last_close=1300.0,
        atr14_prev=8.0,
        rsi14_prev=55.0,
        ema9_prev=1298.0,
        ma20_prev=1295.0,
        predicted_class="UP",
        confidence=0.48,
        probabilities={"DOWN": 0.22, "NEUTRAL": 0.30, "UP": 0.48},
        chart_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
    )
    store.log_prediction(res)
    hist = store.get_history(symbol="RELIANCE")
    assert len(hist) == 1
    assert hist.iloc[0]["predicted_class"] == "UP"

    closed_df = pd.DataFrame(
        {
            "Timestamp": [
                "2026-12-11 14:15:00+05:30",
                "2026-12-11 15:15:00+05:30",
            ],
            "Close": [1300.0, 1308.0],
        }
    )
    updated = store.resolve_pending_actuals("RELIANCE", "1h", closed_df)
    assert updated == 1
    hist2 = store.get_history(symbol="RELIANCE")
    assert hist2.iloc[0]["actual_class"] == "UP"
    assert int(hist2.iloc[0]["is_correct"]) == 1


def test_confidence_gate_and_explainability() -> None:
    assert apply_confidence_gate("UP", 0.45, threshold=0.41) == "BULLISH"
    assert apply_confidence_gate("DOWN", 0.36, threshold=0.41) == "HOLD (LOW CONF)"
    assert apply_confidence_gate("NEUTRAL", 0.50, threshold=0.41) == "NEUTRAL"

    df = _make_sample_ohlcv(80).iloc[-60:]
    patterns = detect_recent_patterns(df)
    assert len(patterns) >= 1

    chart = render_candlestick_image(df)
    tensor = preprocess_rgb_array(chart).unsqueeze(0)
    cnn = build_cnn_model()
    overlay = compute_attention_overlay(cnn, "cnn", tensor, chart, target_class_idx=2)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8
