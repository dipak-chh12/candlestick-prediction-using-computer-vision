"""FastAPI Backend for Candlestick Prediction Using Computer Vision.

Exposes REST endpoints for:
- Metadata (stocks, intervals, available trained checkpoints)
- Market Replay index range & bar-by-bar causal prediction
- Live/Delayed yfinance causal prediction
- Grad-CAM attention & 224x224 CV input image payloads (base64 PNG)
- SQLite prediction history & Actual-vs-Predicted scoreboard
- Offline evaluation metrics (`results/metrics.json`) and static artifacts
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Literal, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_INTERVAL,
    INTERVAL_MINUTES,
    METRICS_JSON_PATH,
    MODELS_DIR,
    NIFTY50_TICKERS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    SESSION_CLOSE,
    SESSION_START,
    TEST_SPLIT,
    TIMEZONE,
    TRAINING_HISTORY_DIR,
    WINDOW_SIZE,
)
from src.explainability import blend_attention_heatmap
from src.image_generator import render_candlestick_image
from src.predict import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    CandlestickPredictor,
    PredictionResult,
    PredictionStore,
)
from src.preprocess import compute_causal_indicators

app = FastAPI(
    title="Candlestick Prediction CV API",
    description="Backend API for Computer Vision Candlestick Prediction & Grad-CAM Dashboard",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")

_PREDICTOR_CACHE: dict[str, CandlestickPredictor] = {}
_DATAFRAME_CACHE: dict[tuple[str, str], pd.DataFrame] = {}


def _get_predictor(model_name: str) -> CandlestickPredictor:
    ckpt_path = MODELS_DIR / f"{model_name}_model.pth"
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found for model '{model_name}'.")
    key = str(ckpt_path)
    if key not in _PREDICTOR_CACHE:
        _PREDICTOR_CACHE[key] = CandlestickPredictor(checkpoint_path=ckpt_path)
    return _PREDICTOR_CACHE[key]


def _list_available_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    priority = ["resnet18", "vit_tiny", "cnn", "efficientnet_b0", "vit"]
    found = {p.stem.removesuffix("_model") for p in MODELS_DIR.glob("*_model.pth")}
    ordered = [m for m in priority if m in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered


def _load_replay_df(symbol: str, interval: str) -> pd.DataFrame:
    key = (symbol.upper(), interval)
    if key in _DATAFRAME_CACHE:
        return _DATAFRAME_CACHE[key]

    processed_dir = (
        PROCESSED_DATA_DIR if interval == DEFAULT_INTERVAL else PROCESSED_DATA_DIR / interval
    )
    csv_path = processed_dir / f"{symbol.upper()}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raw_dir = PROJECT_ROOT / "data" / "raw"
        raw_path = (raw_dir if interval == DEFAULT_INTERVAL else raw_dir / interval) / f"{symbol.upper()}.csv"
        if not raw_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No dataset found for {symbol.upper()} ({interval}).",
            )
        df = pd.read_csv(raw_path)
        df = compute_causal_indicators(df)
        df["Split"] = "all"

    df["Timestamp_dt"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["Timestamp_dt"]).sort_values("Timestamp_dt").reset_index(drop=True)
    _DATAFRAME_CACHE[key] = df
    return df


def _rgb_to_data_url(rgb_array) -> str:
    img = Image.fromarray(rgb_array, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_verbose_explanation(res: PredictionResult, conf_threshold: float) -> dict[str, object]:
    """Generate a simple, jargon-free explanation anyone can understand and present."""
    if res.ema9_prev > res.ma20_prev:
        trend_bias = (
            f"The Blue fast line (₹{res.ema9_prev:,.1f}) is above the Yellow slow line (₹{res.ma20_prev:,.1f}), "
            "pointing to upward momentum."
        )
    else:
        trend_bias = (
            f"The Blue fast line (₹{res.ema9_prev:,.1f}) is below the Yellow slow line (₹{res.ma20_prev:,.1f}), "
            "pointing to downward momentum."
        )

    if res.rsi14_prev >= 70:
        rsi_note = f"Buying pressure is stretched (momentum gauge {res.rsi14_prev:.0f}/100 — overbought)."
    elif res.rsi14_prev <= 30:
        rsi_note = f"Selling pressure is stretched (momentum gauge {res.rsi14_prev:.0f}/100 — oversold)."
    else:
        rsi_note = f"Price momentum is balanced (momentum gauge {res.rsi14_prev:.0f}/100)."

    if res.gated_signal == "HOLD (LOW CONF)":
        gate_note = (
            f"The AI leans slightly toward {res.predicted_class} ({res.confidence:.0%}), "
            f"below your {conf_threshold:.0%} safety filter — so it recommends waiting."
        )
    elif res.gated_signal == "NEUTRAL":
        gate_note = (
            f"The AI expects price to stay flat/sideways ({res.confidence:.0%} confidence)."
        )
    else:
        direction_word = "go UP" if res.predicted_class == "UP" else "go DOWN"
        gate_note = (
            f"The AI expects the next candle after ₹{res.last_close:,.2f} to {direction_word} "
            f"({res.confidence:.0%} confidence, clearing the {conf_threshold:.0%} safety filter)."
        )

    patterns_str = ", ".join(res.detected_patterns) if res.detected_patterns else "No strong single-candle pattern"
    summary = (
        f"Snapshot of all 60 candles ending at ₹{res.last_close:,.2f} was read by the Vision model. "
        f"{gate_note}"
    )
    return {
        "summary": summary,
        "trend_note": trend_bias,
        "rsi_note": rsi_note,
        "gate_note": gate_note,
        "patterns_note": patterns_str,
    }


def _serialize_candles(df_window: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _, r in df_window.iterrows():
        ts_unix = int(pd.to_datetime(r["Timestamp"], utc=True).timestamp())
        rows.append(
            {
                "time": ts_unix,
                "label": str(r["Timestamp"])[:16],
                "open": round(float(r["Open"]), 2),
                "high": round(float(r["High"]), 2),
                "low": round(float(r["Low"]), 2),
                "close": round(float(r["Close"]), 2),
                "volume": int(float(r["Volume"])),
                "ema9": None if pd.isna(r.get("EMA9")) else round(float(r["EMA9"]), 2),
                "ma20": None if pd.isna(r.get("MA20")) else round(float(r["MA20"]), 2),
                "rsi14": None if pd.isna(r.get("RSI14")) else round(float(r["RSI14"]), 2),
            }
        )
    return rows


class PredictRequest(BaseModel):
    mode: Literal["replay", "live"] = "replay"
    symbol: str = "RELIANCE"
    interval: str = "1h"
    model: str = "resnet18"
    bar_index: Optional[int] = None
    conf_threshold: float = Field(default=DEFAULT_CONFIDENCE_THRESHOLD, ge=0.33, le=0.80)
    include_gradcam: bool = True
    log_prediction: bool = True


def _get_nse_market_status() -> dict[str, object]:
    """Compute whether NSE regular session (Mon-Fri 09:15-15:30 IST) is currently open."""
    now_ist = pd.Timestamp.now(tz=TIMEZONE)
    is_weekday = now_ist.weekday() < 5
    t = now_ist.time()
    is_open = is_weekday and (SESSION_START <= t < SESSION_CLOSE)
    if is_open:
        label = "NSE Market Open"
    elif not is_weekday:
        label = "NSE Closed (Weekend)"
    else:
        label = "NSE Closed (After Hours)"
    return {
        "is_open": bool(is_open),
        "label": label,
        "ist_now": now_ist.strftime("%Y-%m-%d %H:%M IST"),
    }


@app.get("/api/meta")
def get_metadata() -> dict[str, object]:
    """Return available stocks, intervals, market status, and trained CV models."""
    models = _list_available_models()
    return {
        "stocks": list(NIFTY50_TICKERS.keys()),
        "tickers": NIFTY50_TICKERS,
        "intervals": list(INTERVAL_MINUTES.keys()),
        "default_interval": DEFAULT_INTERVAL if DEFAULT_INTERVAL in INTERVAL_MINUTES else "1h",
        "recommended_interval": "1h",
        "models": models,
        "default_model": models[0] if models else None,
        "default_conf_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "window_size": WINDOW_SIZE,
        "market_status": _get_nse_market_status(),
    }


@app.get("/api/replay/range")
def get_replay_range(
    symbol: str = Query("RELIANCE"),
    interval: str = Query("1h"),
) -> dict[str, object]:
    """Return valid index bounds for untouched-test replay on a stock/interval."""
    df = _load_replay_df(symbol=symbol, interval=interval)
    if len(df) < WINDOW_SIZE + 2:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset for {symbol} ({interval}) has fewer than {WINDOW_SIZE + 2} bars.",
        )
    test_indices = df.index[df.get("Split", "") == TEST_SPLIT].tolist()
    min_idx = max(WINDOW_SIZE - 1, test_indices[0] if test_indices else WINDOW_SIZE - 1)
    max_idx = len(df) - 2
    return {
        "key": f"{symbol.upper()}:{interval}",
        "symbol": symbol.upper(),
        "interval": interval,
        "total_bars": len(df),
        "min_idx": int(min_idx),
        "max_idx": int(max_idx),
        "default_idx": int(min_idx),
        "earliest_test_ts": str(df.iloc[min_idx]["Timestamp"])[:16],
        "latest_test_ts": str(df.iloc[max_idx]["Timestamp"])[:16],
    }


@app.get("/api/replay/next_signal")
def find_next_high_conf_signal(
    symbol: str = Query("RELIANCE"),
    interval: str = Query("1h"),
    model: str = Query("resnet18"),
    start_idx: int = Query(0),
    conf_threshold: float = Query(DEFAULT_CONFIDENCE_THRESHOLD),
) -> dict[str, object]:
    """Scan forward in replay test split to the next bar clearing `conf_threshold`."""
    df_replay = _load_replay_df(symbol=symbol, interval=interval)
    test_indices = df_replay.index[df_replay.get("Split", "") == TEST_SPLIT].tolist()
    min_idx = max(WINDOW_SIZE - 1, test_indices[0] if test_indices else WINDOW_SIZE - 1)
    max_idx = len(df_replay) - 2
    predictor = _get_predictor(model)

    cur = max(min_idx, start_idx + 1)
    if cur > max_idx:
        cur = min_idx

    # Scan up to 40 bars forward to find a confident directional signal
    for offset in range(min(40, max_idx - min_idx + 1)):
        idx = min_idx + ((cur - min_idx + offset) % (max_idx - min_idx + 1))
        res = predictor.predict_replay_at_index(
            df=df_replay,
            end_idx=idx,
            symbol=symbol,
            interval=interval,
            window_size=WINDOW_SIZE,
            confidence_threshold=conf_threshold,
            include_gradcam=False,
        )
        if res.predicted_class != "NEUTRAL" and res.confidence >= conf_threshold:
            return {"found": True, "bar_index": int(idx), "confidence": res.confidence}

    return {"found": False, "bar_index": int(cur), "confidence": None}


@app.post("/api/predict")
def run_prediction(req: PredictRequest) -> dict[str, object]:
    """Run causal CV prediction in either Replay or Live yfinance mode."""
    t0 = time.perf_counter()
    symbol = req.symbol.upper().removesuffix(".NS")
    if req.interval not in INTERVAL_MINUTES:
        raise HTTPException(status_code=400, detail=f"Unsupported interval: {req.interval}")

    predictor = _get_predictor(req.model)
    store = PredictionStore()

    if req.mode == "live":
        try:
            res, closed_df = predictor.predict_live(
                symbol=symbol,
                interval=req.interval,
                confidence_threshold=req.conf_threshold,
                include_gradcam=req.include_gradcam,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Live fetch failed: {exc}") from exc
        if req.log_prediction:
            store.resolve_pending_actuals(res.symbol, res.interval, closed_df)
            store.log_prediction(res)
        chart_df = closed_df.tail(WINDOW_SIZE).reset_index(drop=True)
    else:
        df_replay = _load_replay_df(symbol=symbol, interval=req.interval)
        test_indices = df_replay.index[df_replay.get("Split", "") == TEST_SPLIT].tolist()
        min_idx = max(WINDOW_SIZE - 1, test_indices[0] if test_indices else WINDOW_SIZE - 1)
        max_idx = len(df_replay) - 2
        idx = req.bar_index if req.bar_index is not None else min_idx
        idx = max(min_idx, min(idx, max_idx))

        res = predictor.predict_replay_at_index(
            df=df_replay,
            end_idx=idx,
            symbol=symbol,
            interval=req.interval,
            window_size=WINDOW_SIZE,
            confidence_threshold=req.conf_threshold,
            include_gradcam=req.include_gradcam,
        )
        if req.log_prediction:
            store.log_prediction(res)
        chart_df = df_replay.iloc[idx - WINDOW_SIZE + 1 : idx + 1].reset_index(drop=True)

    chart_light_rgb = render_candlestick_image(chart_df, light_theme=True)
    gradcam_light_rgb = (
        blend_attention_heatmap(
            base_rgb=chart_light_rgb,
            cam_resized=res.gradcam_heatmap,
            alpha=0.45,
            adaptive_light=True,
        )
        if res.gradcam_heatmap is not None
        else None
    )

    prev_bar_close = float(chart_df["Close"].iloc[-2]) if len(chart_df) >= 2 else res.last_close
    bar_change_pct = ((res.last_close - prev_bar_close) / prev_bar_close * 100.0) if prev_bar_close > 0 else 0.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "inference_ms": elapsed_ms,
        "market_status": _get_nse_market_status(),
        "prediction": {
            "symbol": res.symbol,
            "ticker": res.ticker,
            "interval": res.interval,
            "model_name": res.model_name,
            "mode": res.mode,
            "window_start_timestamp": res.window_start_timestamp,
            "window_end_timestamp": res.window_end_timestamp,
            "target_timestamp": res.target_timestamp,
            "last_close": res.last_close,
            "bar_change_pct": round(bar_change_pct, 2),
            "atr14_prev": res.atr14_prev,
            "rsi14_prev": res.rsi14_prev,
            "ema9_prev": res.ema9_prev,
            "ma20_prev": res.ma20_prev,
            "predicted_class": res.predicted_class,
            "gated_signal": res.gated_signal,
            "confidence": res.confidence,
            "probabilities": res.probabilities,
            "detected_patterns": res.detected_patterns,
            "actual_close": res.actual_close,
            "actual_return": res.actual_return,
            "actual_class": res.actual_class,
            "is_correct": res.is_correct,
        },
        "explanation": _build_verbose_explanation(res, req.conf_threshold),
        "candles": _serialize_candles(chart_df),
        "chart_image": _rgb_to_data_url(res.chart_rgb),
        "gradcam_image": _rgb_to_data_url(res.gradcam_rgb) if res.gradcam_rgb is not None else None,
        "chart_image_light": _rgb_to_data_url(chart_light_rgb),
        "gradcam_image_light": _rgb_to_data_url(gradcam_light_rgb) if gradcam_light_rgb is not None else None,
    }


@app.get("/api/history")
def get_prediction_history(
    symbol: Optional[str] = None,
    limit: int = Query(150, ge=1, le=500),
) -> dict[str, object]:
    """Return logged prediction history and cumulative hit rate."""
    store = PredictionStore()
    df = store.get_history(symbol=symbol, limit=limit)
    if df.empty:
        return {"total": 0, "scored": 0, "hit_rate": None, "rows": []}

    scored = df.dropna(subset=["is_correct"])
    hit_rate = float(scored["is_correct"].mean()) if not scored.empty else None
    clean_df = df.where(pd.notna(df), None)
    return {
        "total": int(len(clean_df)),
        "scored": int(len(scored)),
        "hit_rate": hit_rate,
        "rows": clean_df.to_dict(orient="records"),
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, object]:
    """Return untouched test evaluation metrics and chart paths."""
    if not METRICS_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="results/metrics.json not found.")
    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary_rows = []
    confusion_matrices = {}
    if "majority_baseline" in data:
        m = data["majority_baseline"]["metrics"]
        summary_rows.append(
            {
                "key": "majority",
                "model": f"Majority ({data['majority_baseline']['majority_class_from_train']})",
                "kind": "Baseline",
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "directional_accuracy": m.get("directional_accuracy_up_down", 0.0),
                "top25_accuracy": None,
            }
        )
    if data.get("xgboost_ta_baseline"):
        m = data["xgboost_ta_baseline"]["test_metrics"]
        summary_rows.append(
            {
                "key": "xgboost_ta",
                "model": "XGBoost (OHLCV+TA)",
                "kind": "Tabular ML",
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "directional_accuracy": m.get("directional_accuracy_up_down", 0.0),
                "top25_accuracy": m.get("top25_confidence_accuracy"),
            }
        )
        confusion_matrices["XGBoost TA"] = m.get("confusion_matrix")
    for key, label, kind in (
        ("resnet18", "ResNet18 (Pretrained)", "Transfer CV"),
        ("cnn", "CandlestickCNN (4×4 Spatial)", "Custom CNN"),
        ("vit_tiny", "ViT-Tiny (Pretrained)", "Transfer ViT"),
        ("vit", "CandlestickViT (Scratch)", "Custom ViT"),
    ):
        if key in data:
            m = data[key]["test_metrics"]
            summary_rows.append(
                {
                    "key": key,
                    "model": label,
                    "kind": kind,
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_f1": m["macro_f1"],
                    "directional_accuracy": m.get("directional_accuracy_up_down", 0.0),
                    "top25_accuracy": m.get("top25_confidence_accuracy"),
                }
            )
            confusion_matrices[label] = m.get("confusion_matrix")

    artifacts = {}
    for k, rel in data.get("artifacts", {}).items():
        if rel and isinstance(rel, str) and rel.startswith("results/"):
            artifacts[k] = f"/{rel}"

    histories = {}
    for key in ("resnet18", "cnn", "vit_tiny", "vit"):
        hp = TRAINING_HISTORY_DIR / f"{key}_history.csv"
        if hp.exists():
            hdf = pd.read_csv(hp)
            histories[key] = hdf.to_dict(orient="records")

    return {
        "interval": data.get("interval", "1h"),
        "dataset": data.get("dataset", {}),
        "summary": summary_rows,
        "confusion_matrices": confusion_matrices,
        "histories": histories,
        "artifacts": artifacts,
    }


# Serve production React build from frontend/dist if present
_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(_FRONTEND_DIST / "assets")), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        target = _FRONTEND_DIST / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(target)
        return FileResponse(_FRONTEND_DIST / "index.html")
