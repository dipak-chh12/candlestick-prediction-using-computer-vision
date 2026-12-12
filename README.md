---
title: Candlestick Prediction Project
emoji: 📈
colorFrom: green
colorTo: slate
sdk: gradio
sdk_version: "6.33.0"
app_file: hf_app.py
---

# Candlestick Prediction Using Computer Vision

B.Tech CSE (AI/ML) Major Project — predicting short-term NSE stock price direction (`UP`, `NEUTRAL`, `DOWN`) purely from rendered 224×224 candlestick + technical indicator chart images using Transfer Learning (`ResNet18`), a spatial-preserving custom CNN (`CandlestickCNN`), and a custom Vision Transformer (`CandlestickViT`), with live/delayed `yfinance` inference and Market Replay support.

## Project Structure

- `app.py` — Streamlit + Plotly interactive dashboard (Market Replay Mode, Live/Delayed `yfinance` Mode, Prediction History scoreboard, and Model Benchmarks).
- `src/config.py` — Central configuration (paths, NIFTY 50 tickers, NSE session hours, CUDA/MPS/CPU device selection).
- `src/data_collector.py` — Multi-timeframe (`5m`, `15m`, `1h`, `1d`) `yfinance` OHLCV downloader with incremental CSV merging and causal closed-candle live fetching.
- `src/preprocess.py` — `Asia/Kolkata` timezone normalization, NSE session filtering, chronological day-level splits (`train`/`val`/`test`), and causal indicators (`EMA9`, `MA20`, `RSI14`, `ATR14`).
- `src/image_generator.py` — Deterministic 224×224 RGB renderer (Candlesticks + EMA9 + MA20 + Volume + RSI14) and ATR-scaled causal 3-class labeler.
- `src/dataset.py` — PyTorch `Dataset` / `DataLoader` with strict chronological split & zero-leakage verification.
- `src/cnn_model.py`, `src/vit_model.py`, `src/transfer_models.py` — Custom CNN, custom ViT, and pretrained `ResNet18` / `EfficientNet-B0` / `ViT-Tiny` architectures.
- `src/train.py` — Training loop with linear warmup, CosineAnnealingLR, balanced class weights, label smoothing, and per-class recall monitoring.
- `src/evaluate.py` — Untouched test set evaluation, Majority & XGBoost TA baselines, expanding-window walk-forward checks, confusion matrices, and `results/metrics.json`.
- `src/predict.py` — Standalone causal inference engine + SQLite logger (`data/predictions.db`).
- `notebooks/` — Executable Jupyter notebooks importing directly from `src/`.
- `tests/` — Pytest unit tests for causality, chart rendering, normalization, and SQLite prediction logging.

## Quickstart Commands

```bash
# 1. Install dependencies
python3 -m pip install -r requirements.txt

# 2. Collect multi-timeframe NSE data (example: 1h across 10 NIFTY 50 stocks)
python3 src/data_collector.py --interval 1h --all-nifty10
python3 src/validate_data.py --interval 1h --all-nifty10

# 3. Preprocess & generate 224x224 candlestick images
python3 src/preprocess.py --interval 1h --all-nifty10
python3 src/image_generator.py --interval 1h --all-nifty10 --stride 2
python3 src/validate_processed_data.py --interval 1h --all-nifty10

# 4. Train & evaluate models
python3 src/train.py --interval 1h --model core --epochs 8 --patience 4 --batch-size 64
python3 src/evaluate.py --interval 1h

# 5. Run live/delayed CLI inference
python3 -m src.predict --symbol RELIANCE --interval 1h --model resnet18

# 6. Launch modern React + shadcn/ui + TradingView Lightweight Charts dashboard (recommended)
cd frontend && npm install && npm run build && cd ..
python3 -m uvicorn api:app --host 127.0.0.1 --port 8000

# (Alternative) Launch Streamlit prototype dashboard
streamlit run app.py

# 7. Run unit tests
python3 -m pytest -v tests/test_pipeline.py
```

> **Disclaimer:** Softmax probabilities and directional signals reflect historical pattern statistics for academic research and demonstration only and do not constitute financial or investment advice.
