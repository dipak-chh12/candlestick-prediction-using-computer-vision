"""Streamlit + Plotly Interactive Dashboard for Candlestick Prediction Using Computer Vision.

Supports:
- Stock selection across NIFTY 50 symbols (RELIANCE, TCS, INFY, HDFCBANK, etc.)
- Multi-timeframe interactive candlestick + EMA9/MA20 + Volume + RSI14 charts
- Dual operation: Market Replay Mode (untouched test split) & Live/Delayed Mode (yfinance)
- Exact 224x224 CV model input preview + UP / NEUTRAL / DOWN probabilities & confidence
- Persistent SQLite Actual-vs-Predicted tracking (data/predictions.db)
- Offline test evaluation metrics, confusion matrices, and baseline comparison
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (
    DEFAULT_INTERVAL,
    INTERVAL_MINUTES,
    METRICS_JSON_PATH,
    MODELS_DIR,
    NIFTY50_TICKERS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TEST_SPLIT,
    WINDOW_SIZE,
)
from src.predict import CandlestickPredictor, PredictionResult, PredictionStore
from src.preprocess import compute_causal_indicators

st.set_page_config(
    page_title="Candlestick Prediction — Computer Vision",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource
def get_predictor(checkpoint_path: str) -> CandlestickPredictor:
    """Cache loaded PyTorch model checkpoint across Streamlit reruns."""
    return CandlestickPredictor(checkpoint_path=Path(checkpoint_path))


def get_store() -> PredictionStore:
    """Return SQLite prediction store."""
    return PredictionStore()


@st.cache_data(ttl=60)
def load_replay_dataframe(symbol: str, interval: str) -> pd.DataFrame:
    """Load preprocessed CSV (or raw CSV with indicators) for replay mode."""
    processed_dir = (
        PROCESSED_DATA_DIR if interval == DEFAULT_INTERVAL else PROCESSED_DATA_DIR / interval
    )
    csv_path = processed_dir / f"{symbol}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raw_dir = PROJECT_ROOT / "data" / "raw"
        raw_path = (raw_dir if interval == DEFAULT_INTERVAL else raw_dir / interval) / f"{symbol}.csv"
        if not raw_path.exists():
            return pd.DataFrame()
        df = pd.read_csv(raw_path)
        df = compute_causal_indicators(df)
        df["Split"] = "all"

    df["Timestamp_dt"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["Timestamp_dt"]).sort_values("Timestamp_dt").reset_index(drop=True)
    return df


def list_available_models() -> list[str]:
    """Discover trained model checkpoints in `models/`."""
    if not MODELS_DIR.exists():
        return []
    priority = ["resnet18", "efficientnet_b0", "vit_tiny", "vit", "cnn"]
    found = {p.stem.removesuffix("_model") for p in MODELS_DIR.glob("*_model.pth")}
    ordered = [m for m in priority if m in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered


def build_interactive_chart(df_window: pd.DataFrame, title: str) -> go.Figure:
    """Build an interactive Plotly Candlestick + EMA9/MA20 + Volume + RSI14 chart."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.60, 0.20, 0.20],
    )

    x_vals = df_window["Timestamp"].astype(str)
    fig.add_trace(
        go.Candlestick(
            x=x_vals,
            open=df_window["Open"],
            high=df_window["High"],
            low=df_window["Low"],
            close=df_window["Close"],
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            name="OHLC",
        ),
        row=1,
        col=1,
    )

    if "EMA9" in df_window.columns:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df_window["EMA9"],
                mode="lines",
                line=dict(color="#4fc3f7", width=1.4),
                name="EMA9",
            ),
            row=1,
            col=1,
        )

    if "MA20" in df_window.columns:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df_window["MA20"],
                mode="lines",
                line=dict(color="#ffb300", width=1.4),
                name="MA20",
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "#26a69a" if c >= o else "#ef5350"
        for o, c in zip(df_window["Open"], df_window["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=x_vals,
            y=df_window["Volume"],
            marker_color=vol_colors,
            opacity=0.75,
            name="Volume",
        ),
        row=2,
        col=1,
    )

    if "RSI14" in df_window.columns:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df_window["RSI14"],
                mode="lines",
                line=dict(color="#ba68c8", width=1.6),
                name="RSI14",
            ),
            row=3,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dot", line_color="gray", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="gray", row=3, col=1)

    fig.update_layout(
        title=title,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=560,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(type="category", nticks=8)
    return fig


def render_signal_badge(label: str) -> str:
    """Return human-readable bullish/bearish/neutral/gated badge."""
    mapping = {
        "UP": "🟢 BULLISH (UP)",
        "BULLISH": "🟢 BULLISH (HIGH CONF)",
        "DOWN": "🔴 BEARISH (DOWN)",
        "BEARISH": "🔴 BEARISH (HIGH CONF)",
        "NEUTRAL": "🟡 NEUTRAL",
        "HOLD (LOW CONF)": "⚪ HOLD (LOW CONF)",
    }
    return mapping.get(label, label)


def render_prediction_panel(res: PredictionResult, chart_df: pd.DataFrame) -> None:
    """Render top KPIs, pattern tags, interactive chart, CV input + Grad-CAM, and probs."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Last Close", f"₹{res.last_close:,.2f}")
    c2.metric("AI Signal (Gated)", render_signal_badge(res.gated_signal), delta=f"Raw: {res.predicted_class}")
    c3.metric("Confidence", f"{res.confidence:.1%}")
    c4.metric("RSI(14) / ATR(14)", f"{res.rsi14_prev:.1f} / {res.atr14_prev:.2f}")

    if res.actual_class is not None:
        outcome_txt = f"{res.actual_class} ({res.actual_return:+.2%})"
        status_txt = "✅ Match" if res.is_correct else "❌ Miss"
        c5.metric("Actual Next Candle", outcome_txt, delta=status_txt)
    else:
        c5.metric("Target Candle", res.target_timestamp[:16])

    if res.detected_patterns:
        st.caption(f"🕯️ **Latest Closed Candle Patterns:** {' • '.join(res.detected_patterns)}")

    left_col, right_col = st.columns([2.0, 1.2])
    with left_col:
        fig = build_interactive_chart(
            chart_df,
            title=f"{res.symbol} ({res.interval}) — Input Window ({res.window_start_timestamp[:16]} → {res.window_end_timestamp[:16]})",
        )
        st.plotly_chart(fig, width="stretch")

    with right_col:
        st.subheader("CV Input & Grad-CAM Attention")
        if res.gradcam_rgb is not None:
            img_a, img_b = st.columns(2)
            img_a.image(res.chart_rgb, caption="224×224 Model Input", width="stretch")
            img_b.image(res.gradcam_rgb, caption="Grad-CAM Attention", width="stretch")
        else:
            st.image(
                res.chart_rgb,
                caption=f"Exact tensor input rendered for {res.model_name.upper()}",
                width="stretch",
            )

        st.subheader("Class Probabilities")
        prob_df = pd.DataFrame(
            {
                "Direction": ["UP", "NEUTRAL", "DOWN"],
                "Probability": [
                    res.probabilities.get("UP", 0.0),
                    res.probabilities.get("NEUTRAL", 0.0),
                    res.probabilities.get("DOWN", 0.0),
                ],
            }
        )
        prob_fig = go.Figure(
            go.Bar(
                x=prob_df["Probability"] * 100,
                y=prob_df["Direction"],
                orientation="h",
                marker_color=["#26a69a", "#ffb300", "#ef5350"],
                text=[f"{v:.1f}%" for v in prob_df["Probability"] * 100],
                textposition="auto",
            )
        )
        prob_fig.update_layout(
            template="plotly_dark",
            height=200,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(range=[0, 100], title="Softmax Probability (%)"),
        )
        st.plotly_chart(prob_fig, width="stretch")
        st.caption(
            "Note: Probabilities reflect model softmax scores on historical candle patterns "
            "and are for academic research only, not financial advice."
        )


def main() -> None:
    st.title("📈 Candlestick Prediction Using Computer Vision")
    st.caption(
        "B.Tech CSE (AI/ML) Major Project — NSE Stock Direction Prediction via Vision Models"
    )

    available_models = list_available_models()
    if not available_models:
        st.error("No trained `.pth` checkpoints found in `models/`. Run `python3 src/train.py` first.")
        return

    with st.sidebar:
        st.header("Configuration")
        mode = st.radio(
            "Operation Mode",
            ["Market Replay (Demo / Off-Hours)", "Live / Delayed (yfinance)"],
            index=0,
        )
        symbol = st.selectbox("NSE Stock Symbol", list(NIFTY50_TICKERS.keys()), index=0)
        interval = st.selectbox(
            "Timeframe",
            list(INTERVAL_MINUTES.keys()),
            index=list(INTERVAL_MINUTES.keys()).index("1h"),
        )
        model_name = st.selectbox("Vision Model", available_models, index=0)
        conf_threshold = st.slider(
            "Confidence Gate Threshold",
            min_value=0.33,
            max_value=0.60,
            value=0.41,
            step=0.01,
            help="Directional predictions below this softmax confidence are gated as HOLD (LOW CONF).",
        )
        show_gradcam = st.checkbox("Show Grad-CAM Attention", value=True)

        auto_refresh = False
        refresh_secs = 60
        if mode.startswith("Live"):
            auto_refresh = st.checkbox("Auto-refresh", value=False)
            refresh_secs = st.slider("Refresh Interval (sec)", 30, 300, 60, step=30)

    ckpt_path = MODELS_DIR / f"{model_name}_model.pth"
    predictor = get_predictor(str(ckpt_path))
    store = get_store()

    tab1, tab2, tab3 = st.tabs(
        ["🔮 Live / Replay Prediction", "📜 Prediction History & Accuracy", "📊 Model Benchmarks"]
    )

    with tab1:
        if mode.startswith("Live"):
            col_btn, col_info = st.columns([1, 3])
            with col_btn:
                st.button("🔄 Fetch Latest Closed Candles", width="stretch")
            with col_info:
                st.info(
                    "Live Mode uses `yfinance` and automatically drops any incomplete/forming candle "
                    "so predictions remain strictly causal."
                )
            try:
                res, closed_df = predictor.predict_live(
                    symbol=symbol,
                    interval=interval,
                    confidence_threshold=conf_threshold,
                    include_gradcam=show_gradcam,
                )
                resolved = store.resolve_pending_actuals(res.symbol, res.interval, closed_df)
                store.log_prediction(res)
                if resolved > 0:
                    st.toast(f"Scored {resolved} completed prediction(s) against actual closes.")
                render_prediction_panel(res, closed_df.tail(WINDOW_SIZE))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to fetch live data for {symbol} ({interval}): {exc}")

            if auto_refresh:
                time.sleep(refresh_secs)
                st.rerun()

        else:
            df_replay = load_replay_dataframe(symbol=symbol, interval=interval)
            if df_replay.empty or len(df_replay) < WINDOW_SIZE + 2:
                st.warning(
                    f"No processed/raw dataset with >= {WINDOW_SIZE + 2} bars found for {symbol} ({interval})."
                )
            else:
                test_indices = df_replay.index[df_replay.get("Split", "") == TEST_SPLIT].tolist()
                min_idx = max(WINDOW_SIZE - 1, test_indices[0] if test_indices else WINDOW_SIZE - 1)
                max_idx = len(df_replay) - 2

                state_key = f"replay_idx_{symbol}_{interval}"
                if state_key not in st.session_state:
                    st.session_state[state_key] = min_idx
                st.session_state[state_key] = int(
                    min(max(st.session_state[state_key], min_idx), max_idx)
                )

                b1, b2, b3, b4 = st.columns([1, 1, 1, 3])
                if b1.button("⬅️ Prev (-1)"):
                    st.session_state[state_key] = max(min_idx, st.session_state[state_key] - 1)
                if b2.button("➡️ Next Candle (+1)"):
                    st.session_state[state_key] = min(max_idx, st.session_state[state_key] + 1)
                if b3.button("⏩ Step (+5)"):
                    st.session_state[state_key] = min(max_idx, st.session_state[state_key] + 5)

                chosen_idx = b4.slider(
                    "Replay Bar Index (Untouched Test Window)",
                    min_value=min_idx,
                    max_value=max_idx,
                    value=st.session_state[state_key],
                )
                st.session_state[state_key] = chosen_idx

                res = predictor.predict_replay_at_index(
                    df=df_replay,
                    end_idx=chosen_idx,
                    symbol=symbol,
                    interval=interval,
                    window_size=WINDOW_SIZE,
                    confidence_threshold=conf_threshold,
                    include_gradcam=show_gradcam,
                )
                store.log_prediction(res)
                chart_slice = df_replay.iloc[chosen_idx - WINDOW_SIZE + 1 : chosen_idx + 1]
                render_prediction_panel(res, chart_slice)

    with tab2:
        st.subheader("Logged Predictions & Actual-vs-Predicted Scoreboard")
        hist_df = store.get_history(limit=300)
        if hist_df.empty:
            st.info("No predictions logged yet. Run Live or Replay predictions in Tab 1.")
        else:
            scored = hist_df.dropna(subset=["is_correct"])
            k1, k2, k3 = st.columns(3)
            k1.metric("Total Logged Predictions", len(hist_df))
            k2.metric("Scored Outcomes", len(scored))
            acc_val = f"{scored['is_correct'].mean():.1%}" if not scored.empty else "N/A"
            k3.metric("Logged Hit Rate", acc_val)

            display_cols = [
                "mode",
                "symbol",
                "interval",
                "model_name",
                "window_end_ts",
                "target_ts",
                "last_close",
                "predicted_class",
                "confidence",
                "actual_class",
                "actual_return",
                "is_correct",
            ]
            st.dataframe(hist_df[display_cols], width="stretch")

    with tab3:
        st.subheader("Offline Untouched Test Set Evaluation")
        if not METRICS_JSON_PATH.exists():
            st.info("Run `python3 src/evaluate.py --interval 1h` to generate `results/metrics.json`.")
        else:
            with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)

            rows = []
            if "majority_baseline" in metrics_data:
                m = metrics_data["majority_baseline"]["metrics"]
                rows.append(
                    {
                        "Model": f"Majority ({metrics_data['majority_baseline']['majority_class_from_train']})",
                        "Accuracy": m["accuracy"],
                        "Balanced Acc": m["balanced_accuracy"],
                        "Macro F1": m["macro_f1"],
                        "Dir Acc (U/D)": m.get("directional_accuracy_up_down", 0.0),
                    }
                )
            if metrics_data.get("xgboost_ta_baseline"):
                m = metrics_data["xgboost_ta_baseline"]["test_metrics"]
                rows.append(
                    {
                        "Model": "XGBoost (OHLCV+TA)",
                        "Accuracy": m["accuracy"],
                        "Balanced Acc": m["balanced_accuracy"],
                        "Macro F1": m["macro_f1"],
                        "Dir Acc (U/D)": m.get("directional_accuracy_up_down", 0.0),
                    }
                )
            for key in ("resnet18", "efficientnet_b0", "vit_tiny", "vit", "cnn"):
                if key in metrics_data:
                    m = metrics_data[key]["test_metrics"]
                    rows.append(
                        {
                            "Model": key.upper(),
                            "Accuracy": m["accuracy"],
                            "Balanced Acc": m["balanced_accuracy"],
                            "Macro F1": m["macro_f1"],
                            "Dir Acc (U/D)": m.get("directional_accuracy_up_down", 0.0),
                        }
                    )

            st.dataframe(
                pd.DataFrame(rows).style.format(
                    {
                        "Accuracy": "{:.2%}",
                        "Balanced Acc": "{:.2%}",
                        "Macro F1": "{:.4f}",
                        "Dir Acc (U/D)": "{:.2%}",
                    }
                ),
                width="stretch",
            )

            artifacts = metrics_data.get("artifacts", {})
            img_cols = st.columns(2)
            for idx, key in enumerate(["model_comparison", "loss_curves", "accuracy_curves", "resnet18_confusion_matrix", "vit_tiny_confusion_matrix", "cnn_confusion_matrix", "vit_confusion_matrix"]):
                rel = artifacts.get(key)
                if rel and (PROJECT_ROOT / rel).exists():
                    with img_cols[idx % 2]:
                        st.image(str(PROJECT_ROOT / rel), caption=key.replace("_", " ").title(), width="stretch")


if __name__ == "__main__":
    main()
