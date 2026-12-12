"""Phase 5: Causal Live & Replay Candlestick Inference Pipeline + SQLite Logger.

Loads any trained checkpoint (`resnet18`, `efficientnet_b0`, `vit_tiny`, `cnn`,
`vit`), fetches or accepts strictly closed OHLCV candles, computes causal
indicators (`EMA9`, `MA20`, `RSI14`, `ATR14`), renders the exact 224x224 RGB
chart in memory via `render_candlestick_image()`, outputs class probabilities,
confidence-gated directional signals, Grad-CAM visual attention overlays, and
classical candlestick pattern tags, and logs predictions to SQLite
(`data/predictions.db`).
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.config import (
    DEFAULT_INTERVAL,
    ID_TO_CLASS,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    INTERVAL_MINUTES,
    MODELS_DIR,
    NIFTY50_TICKERS,
    PREDICTIONS_DB_PATH,
    TIMEZONE,
    WINDOW_SIZE,
    get_device,
)
from src.data_collector import fetch_recent_closed_candles
from src.dataset import preprocess_rgb_array
from src.evaluate import load_saved_model
from src.explainability import (
    blend_attention_heatmap,
    compute_attention_heatmap,
    detect_recent_patterns,
)
from src.image_generator import classify_target_return, render_candlestick_image
from src.preprocess import compute_causal_indicators

DEFAULT_CONFIDENCE_THRESHOLD = 0.41


@dataclass
class PredictionResult:
    """Structured inference result for a single 60-candle window."""

    symbol: str
    ticker: str
    interval: str
    model_name: str
    mode: str
    window_start_timestamp: str
    window_end_timestamp: str
    target_timestamp: str
    last_close: float
    atr14_prev: float
    rsi14_prev: float
    ema9_prev: float
    ma20_prev: float
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    chart_rgb: np.ndarray
    gated_signal: str = "NEUTRAL"
    gradcam_rgb: Optional[np.ndarray] = None
    gradcam_heatmap: Optional[np.ndarray] = None
    detected_patterns: list[str] = field(default_factory=list)
    actual_close: Optional[float] = None
    actual_return: Optional[float] = None
    actual_class: Optional[str] = None
    is_correct: Optional[bool] = None


def apply_confidence_gate(
    predicted_class: str,
    confidence: float,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> str:
    """Gate directional predictions so low-confidence calls become HOLD / NEUTRAL."""
    if predicted_class == "NEUTRAL":
        return "NEUTRAL"
    if confidence < threshold:
        return "HOLD (LOW CONF)"
    return "BULLISH" if predicted_class == "UP" else "BEARISH"


def estimate_next_target_timestamp(last_ts_str: str, interval: str) -> str:
    """Estimate the timestamp of the upcoming candle after `last_ts_str`."""
    ts = pd.to_datetime(last_ts_str, utc=True).tz_convert(TIMEZONE)
    if interval == "1d":
        return str(ts + pd.Timedelta(days=1))
    minutes = INTERVAL_MINUTES.get(interval, 60)
    nxt = ts + pd.Timedelta(minutes=minutes)
    if nxt.hour > 15 or (nxt.hour == 15 and nxt.minute >= 30):
        next_day = (ts + pd.Timedelta(days=1)).normalize()
        nxt = next_day + pd.Timedelta(hours=9, minutes=15)
    return str(nxt)


class CandlestickPredictor:
    """Stateless wrapper around a saved PyTorch candlestick checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: Optional[torch.device] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or get_device(prefer_mps=True, prefer_cuda=True)
        self.model, self.checkpoint = load_saved_model(self.checkpoint_path, device=self.device)
        self.model_name: str = str(self.checkpoint["model_type"])
        self.image_size: int = int(self.checkpoint.get("image_size", IMAGE_SIZE))
        self.image_mean: tuple[float, float, float] = tuple(
            self.checkpoint.get("image_mean", IMAGE_MEAN)
        )
        self.image_std: tuple[float, float, float] = tuple(
            self.checkpoint.get("image_std", IMAGE_STD)
        )
        raw_id_map = self.checkpoint.get("id_to_class", ID_TO_CLASS)
        self.id_to_class: dict[int, str] = {int(k): str(v) for k, v in raw_id_map.items()}

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort chronologically and compute causal indicators without lookahead."""
        out = df.copy()
        out["Timestamp_dt"] = pd.to_datetime(out["Timestamp"], errors="coerce", utc=True)
        out = out.dropna(subset=["Timestamp_dt"]).sort_values("Timestamp_dt").reset_index(drop=True)
        local_ts = out["Timestamp_dt"].dt.tz_convert(TIMEZONE)
        out["Timestamp"] = local_ts.astype(str)
        if "SessionDate" not in out.columns:
            out["SessionDate"] = local_ts.dt.strftime("%Y-%m-%d")
        if "IsSessionStart" not in out.columns:
            out["IsSessionStart"] = out["SessionDate"] != out["SessionDate"].shift(1)

        needed = {"EMA9", "MA20", "RSI14", "ATR14"}
        if not needed.issubset(out.columns) or out[list(needed)].iloc[-1].isna().any():
            out = compute_causal_indicators(out)
        return out

    def predict_from_ohlcv(
        self,
        df: pd.DataFrame,
        symbol: str,
        interval: str = DEFAULT_INTERVAL,
        window_size: int = WINDOW_SIZE,
        mode: str = "live",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        include_gradcam: bool = True,
    ) -> PredictionResult:
        """Run causal inference on the latest `window_size` completed candles of `df`."""
        prepared = self._prepare_dataframe(df)
        if len(prepared) < window_size:
            raise ValueError(
                f"Need at least {window_size} closed candles for {symbol}, got {len(prepared)}."
            )

        window_df = prepared.iloc[-window_size:].reset_index(drop=True)
        chart_rgb = render_candlestick_image(
            window_df,
            include_ma20=True,
            include_ema9=True,
            include_rsi14=True,
        )
        tensor = preprocess_rgb_array(
            chart_rgb,
            image_size=self.image_size,
            mean=self.image_mean,
            std=self.image_std,
        )
        batch = tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(batch)
            probs_arr = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        probs_dict = {
            self.id_to_class[i]: float(probs_arr[i]) for i in range(len(probs_arr))
        }
        best_idx = int(np.argmax(probs_arr))
        predicted_class = self.id_to_class[best_idx]
        confidence = float(probs_arr[best_idx])
        gated_signal = apply_confidence_gate(
            predicted_class=predicted_class,
            confidence=confidence,
            threshold=confidence_threshold,
        )

        gradcam_rgb = None
        gradcam_heatmap = None
        if include_gradcam:
            gradcam_heatmap = compute_attention_heatmap(
                model=self.model,
                model_type=self.model_name,
                input_tensor=batch,
                target_class_idx=best_idx,
                height=chart_rgb.shape[0],
                width=chart_rgb.shape[1],
            )
            gradcam_rgb = blend_attention_heatmap(
                base_rgb=chart_rgb,
                cam_resized=gradcam_heatmap,
                alpha=0.45,
                adaptive_light=False,
            )

        patterns = detect_recent_patterns(window_df)

        last_row = window_df.iloc[-1]
        win_start = str(window_df["Timestamp"].iloc[0])
        win_end = str(last_row["Timestamp"])
        ticker = NIFTY50_TICKERS.get(symbol.upper(), f"{symbol.upper()}.NS")

        return PredictionResult(
            symbol=symbol.upper(),
            ticker=ticker,
            interval=interval,
            model_name=self.model_name,
            mode=mode,
            window_start_timestamp=win_start,
            window_end_timestamp=win_end,
            target_timestamp=estimate_next_target_timestamp(win_end, interval),
            last_close=float(last_row["Close"]),
            atr14_prev=float(last_row["ATR14"]) if pd.notna(last_row["ATR14"]) else 0.0,
            rsi14_prev=float(last_row["RSI14"]) if pd.notna(last_row["RSI14"]) else 50.0,
            ema9_prev=float(last_row["EMA9"]) if pd.notna(last_row["EMA9"]) else float(last_row["Close"]),
            ma20_prev=float(last_row["MA20"]) if pd.notna(last_row["MA20"]) else float(last_row["Close"]),
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=probs_dict,
            chart_rgb=chart_rgb,
            gated_signal=gated_signal,
            gradcam_rgb=gradcam_rgb,
            gradcam_heatmap=gradcam_heatmap,
            detected_patterns=patterns,
        )

    def predict_live(
        self,
        symbol: str,
        interval: str = DEFAULT_INTERVAL,
        lookback_bars: int = 120,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        include_gradcam: bool = True,
    ) -> tuple[PredictionResult, pd.DataFrame]:
        """Fetch latest closed candles from yfinance and run causal prediction."""
        clean_sym = symbol.upper().removesuffix(".NS")
        ticker = NIFTY50_TICKERS.get(clean_sym, f"{clean_sym}.NS")
        closed_df = fetch_recent_closed_candles(
            ticker=ticker,
            interval=interval,
            lookback_bars=max(lookback_bars, WINDOW_SIZE + 30),
        )
        result = self.predict_from_ohlcv(
            df=closed_df,
            symbol=clean_sym,
            interval=interval,
            window_size=WINDOW_SIZE,
            mode="live",
            confidence_threshold=confidence_threshold,
            include_gradcam=include_gradcam,
        )
        return result, self._prepare_dataframe(closed_df)

    def predict_replay_at_index(
        self,
        df: pd.DataFrame,
        end_idx: int,
        symbol: str,
        interval: str = DEFAULT_INTERVAL,
        window_size: int = WINDOW_SIZE,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        include_gradcam: bool = True,
    ) -> PredictionResult:
        """Strictly causal replay prediction at bar index `end_idx`, scored if next bar exists."""
        if end_idx < window_size - 1 or end_idx >= len(df):
            raise IndexError(
                f"end_idx={end_idx} out of valid replay range [{window_size - 1}, {len(df) - 1}]."
            )

        causal_slice = df.iloc[: end_idx + 1].copy()
        res = self.predict_from_ohlcv(
            df=causal_slice,
            symbol=symbol,
            interval=interval,
            window_size=window_size,
            mode="replay",
            confidence_threshold=confidence_threshold,
            include_gradcam=include_gradcam,
        )

        if end_idx + 1 < len(df):
            next_row = df.iloc[end_idx + 1]
            actual_close = float(next_row["Close"])
            actual_return = (actual_close - res.last_close) / res.last_close
            actual_class, _, _ = classify_target_return(
                target_return=actual_return,
                atr14_prev=max(res.atr14_prev, 1e-6),
                close_prev=res.last_close,
            )
            res.target_timestamp = str(next_row["Timestamp"])
            res.actual_close = actual_close
            res.actual_return = float(actual_return)
            res.actual_class = actual_class
            res.is_correct = res.predicted_class == actual_class

        return res


class PredictionStore:
    """SQLite persistence layer for live & replay predictions and outcome scoring."""

    def __init__(self, db_path: Path = PREDICTIONS_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    interval TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    window_start_ts TEXT NOT NULL,
                    window_end_ts TEXT NOT NULL,
                    target_ts TEXT NOT NULL,
                    last_close REAL NOT NULL,
                    atr14_prev REAL NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_down REAL NOT NULL,
                    prob_neutral REAL NOT NULL,
                    prob_up REAL NOT NULL,
                    actual_close REAL,
                    actual_return REAL,
                    actual_class TEXT,
                    is_correct INTEGER,
                    UNIQUE(mode, symbol, interval, model_name, window_end_ts)
                )
                """
            )
            conn.commit()

    def log_prediction(self, res: PredictionResult) -> None:
        """Insert or update a prediction record."""
        now_utc = datetime.now(timezone.utc).isoformat()
        is_corr_int = None if res.is_correct is None else int(res.is_correct)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    created_at, mode, symbol, interval, model_name,
                    window_start_ts, window_end_ts, target_ts,
                    last_close, atr14_prev, predicted_class, confidence,
                    prob_down, prob_neutral, prob_up,
                    actual_close, actual_return, actual_class, is_correct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mode, symbol, interval, model_name, window_end_ts)
                DO UPDATE SET
                    predicted_class=excluded.predicted_class,
                    confidence=excluded.confidence,
                    prob_down=excluded.prob_down,
                    prob_neutral=excluded.prob_neutral,
                    prob_up=excluded.prob_up,
                    actual_close=COALESCE(excluded.actual_close, predictions.actual_close),
                    actual_return=COALESCE(excluded.actual_return, predictions.actual_return),
                    actual_class=COALESCE(excluded.actual_class, predictions.actual_class),
                    is_correct=COALESCE(excluded.is_correct, predictions.is_correct)
                """,
                (
                    now_utc,
                    res.mode,
                    res.symbol,
                    res.interval,
                    res.model_name,
                    res.window_start_timestamp,
                    res.window_end_timestamp,
                    res.target_timestamp,
                    res.last_close,
                    res.atr14_prev,
                    res.predicted_class,
                    res.confidence,
                    res.probabilities.get("DOWN", 0.0),
                    res.probabilities.get("NEUTRAL", 0.0),
                    res.probabilities.get("UP", 0.0),
                    res.actual_close,
                    res.actual_return,
                    res.actual_class,
                    is_corr_int,
                ),
            )
            conn.commit()

    def resolve_pending_actuals(
        self,
        symbol: str,
        interval: str,
        closed_df: pd.DataFrame,
    ) -> int:
        """Score previously logged predictions once the following candle has closed."""
        if closed_df.empty:
            return 0
        df = closed_df.copy()
        df["ts_utc"] = pd.to_datetime(df["Timestamp"], utc=True)
        df = df.sort_values("ts_utc").reset_index(drop=True)

        updated = 0
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, window_end_ts, last_close, atr14_prev, predicted_class
                FROM predictions
                WHERE symbol = ? AND interval = ? AND actual_class IS NULL
                """,
                (symbol.upper(), interval),
            ).fetchall()

            for row_id, win_end_ts, last_close, atr14_prev, pred_cls in rows:
                end_utc = pd.to_datetime(win_end_ts, utc=True)
                later = df[df["ts_utc"] > end_utc]
                if later.empty:
                    continue
                target_row = later.iloc[0]
                act_close = float(target_row["Close"])
                act_ret = (act_close - float(last_close)) / float(last_close)
                act_cls, _, _ = classify_target_return(
                    target_return=act_ret,
                    atr14_prev=max(float(atr14_prev), 1e-6),
                    close_prev=float(last_close),
                )
                is_corr = int(pred_cls == act_cls)
                conn.execute(
                    """
                    UPDATE predictions
                    SET target_ts = ?, actual_close = ?, actual_return = ?,
                        actual_class = ?, is_correct = ?
                    WHERE id = ?
                    """,
                    (str(target_row["Timestamp"]), act_close, act_ret, act_cls, is_corr, row_id),
                )
                updated += 1
            conn.commit()
        return updated

    def get_history(
        self,
        symbol: Optional[str] = None,
        mode: Optional[str] = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        """Retrieve logged predictions ordered most-recent first."""
        query = "SELECT * FROM predictions WHERE 1=1"
        params: list[object] = []
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol.upper())
        if mode:
            query += " AND mode = ?"
            params.append(mode)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)


def resolve_checkpoint_path(model_name: str) -> Path:
    """Resolve checkpoint file path in `models/` for a given model name."""
    path = MODELS_DIR / f"{model_name}_model.pth"
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found for '{model_name}' at {path}. Train models first via src/train.py."
        )
    return path


def parse_args() -> argparse.Namespace:
    """Parse CLI options for live candlestick prediction."""
    parser = argparse.ArgumentParser(description="Run causal candlestick prediction on live yfinance data.")
    parser.add_argument("--symbol", default="RELIANCE", help="NSE symbol (e.g. RELIANCE, TCS, INFY).")
    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MINUTES.keys()),
        default="1h",
        help="Candle interval (default: 1h).",
    )
    parser.add_argument("--model", default="resnet18", help="Model name (default: resnet18).")
    parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--no-log", action="store_true", help="Skip SQLite prediction logging.")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for live/delayed single-stock inference."""
    args = parse_args()
    ckpt_path = resolve_checkpoint_path(args.model)
    predictor = CandlestickPredictor(checkpoint_path=ckpt_path)
    result, closed_df = predictor.predict_live(
        symbol=args.symbol,
        interval=args.interval,
        confidence_threshold=args.conf_threshold,
        include_gradcam=False,
    )

    if not args.no_log:
        store = PredictionStore()
        store.resolve_pending_actuals(result.symbol, result.interval, closed_df)
        store.log_prediction(result)

    print("\n" + "=" * 72)
    print(f"CAUSAL CANDLESTICK PREDICTION ({result.symbol} | {result.interval} | {result.model_name.upper()})")
    print("=" * 72)
    print(f"Window range     : {result.window_start_timestamp} -> {result.window_end_timestamp}")
    print(f"Target candle    : {result.target_timestamp}")
    print(f"Last close       : ₹{result.last_close:,.2f} (RSI14={result.rsi14_prev:.1f}, ATR14={result.atr14_prev:.2f})")
    print(f"Raw prediction   : {result.predicted_class} (confidence={result.confidence:.2%})")
    print(f"Gated signal     : {result.gated_signal} (threshold={args.conf_threshold:.0%})")
    print(f"Candle patterns  : {', '.join(result.detected_patterns)}")
    print(
        f"Probabilities    : DOWN={result.probabilities['DOWN']:.3f} | "
        f"NEUTRAL={result.probabilities['NEUTRAL']:.3f} | "
        f"UP={result.probabilities['UP']:.3f}"
    )
    print("=" * 72 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
