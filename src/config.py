"""Phase 3: Central Configuration for Dataset Loading and Deep Learning Models.

Defines paths, image geometry, normalization constants, class mappings,
hyperparameters for the custom Vision Transformer (ViT) and CNN baseline,
random seed utilities, and automatic Apple Silicon MPS / CPU device selection.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from datetime import time
from pathlib import Path

import numpy as np
import torch

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
IMAGES_DIR = PROCESSED_DATA_DIR / "images"
LABELS_CSV_PATH = PROCESSED_DATA_DIR / "labels.csv"
DATASET_INDEX_PATH = PROCESSED_DATA_DIR / "dataset_index.csv"
PREDICTIONS_DB_PATH = DATA_DIR / "predictions.db"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
TRAINING_HISTORY_DIR = RESULTS_DIR / "training_history"
CONFUSION_MATRICES_DIR = RESULTS_DIR / "confusion_matrices"

VIT_CHECKPOINT_PATH = MODELS_DIR / "vit_model.pth"
CNN_CHECKPOINT_PATH = MODELS_DIR / "cnn_model.pth"
METRICS_JSON_PATH = RESULTS_DIR / "metrics.json"
MODEL_COMPARISON_PATH = RESULTS_DIR / "model_comparison.png"
SAMPLE_PREDICTIONS_CSV_PATH = RESULTS_DIR / "sample_predictions.csv"
SAMPLE_PREDICTIONS_GRID_PATH = RESULTS_DIR / "sample_predictions_grid.png"

# Market & timeframe settings (NSE India)
TIMEZONE: str = "Asia/Kolkata"
SESSION_START: time = time(9, 15, 0)
SESSION_END: time = time(15, 25, 0)
SESSION_CLOSE: time = time(15, 30, 0)

DEFAULT_INTERVAL: str = "5m"
INTERVAL_MINUTES: dict[str, int] = {
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "1d": 1440,
}
INTERVAL_MAX_PERIOD: dict[str, str] = {
    "5m": "60d",
    "15m": "60d",
    "1h": "730d",
    "1d": "5y",
}

# Dataset & image geometry
STOCK_TICKERS: dict[str, str] = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
}
NIFTY50_TICKERS: dict[str, str] = {
    **STOCK_TICKERS,
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "ITC": "ITC.NS",
    "LT": "LT.NS",
    "AXISBANK": "AXISBANK.NS",
}
STOCKS: tuple[str, ...] = tuple(STOCK_TICKERS.keys())
IMAGE_SIZE: int = 224
IN_CHANNELS: int = 3
WINDOW_SIZE: int = 60

# Consistent channel normalization: [0, 1] -> [-1, 1]
IMAGE_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
IMAGE_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)

# Three-class directional classification mapping
NUM_CLASSES: int = 3
CLASS_TO_ID: dict[str, int] = {
    "DOWN": 0,
    "NEUTRAL": 1,
    "UP": 2,
}
ID_TO_CLASS: dict[int, str] = {v: k for k, v in CLASS_TO_ID.items()}

# Chronological split identifiers
TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
TEST_SPLIT = "test"

# Reproducibility & DataLoader settings
RANDOM_SEED: int = 42
BATCH_SIZE: int = 32
NUM_WORKERS: int = 0  # Safe default on macOS / MPS

# Phase 4 training hyperparameters
LEARNING_RATE: float = 1e-4
WEIGHT_DECAY: float = 0.01
MAX_EPOCHS: int = 30
EARLY_STOPPING_PATIENCE: int = 5


@dataclass(frozen=True)
class ViTConfig:
    """Hyperparameters for the custom lightweight Vision Transformer."""

    image_size: int = IMAGE_SIZE
    in_channels: int = IN_CHANNELS
    patch_size: int = 16
    num_classes: int = NUM_CLASSES
    embed_dim: int = 128
    num_blocks: int = 4
    num_heads: int = 4
    mlp_dim: int = 256
    dropout: float = 0.1

    @property
    def num_patches(self) -> int:
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})."
            )
        grid = self.image_size // self.patch_size
        return grid * grid


@dataclass(frozen=True)
class CNNConfig:
    """Hyperparameters for the custom lightweight CNN baseline."""

    image_size: int = IMAGE_SIZE
    in_channels: int = IN_CHANNELS
    num_classes: int = NUM_CLASSES
    conv_channels: tuple[int, ...] = (32, 64, 128, 128)
    fc_dim: int = 64
    dropout: float = 0.3


DEFAULT_VIT_CONFIG = ViTConfig()
DEFAULT_CNN_CONFIG = CNNConfig()


def get_device(prefer_mps: bool = True, prefer_cuda: bool = True) -> torch.device:
    """Select CUDA GPU or Apple Silicon MPS when available, otherwise CPU."""
    if (
        os.getenv("CANDLESTICK_FORCE_CPU") == "1"
        or os.getenv("SPACES_ZERO_GPU")
        or os.getenv("SPACE_ID")
    ):
        return torch.device("cpu")
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (CPU/CUDA/MPS)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
