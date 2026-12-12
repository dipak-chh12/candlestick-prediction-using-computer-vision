"""Phase 3: PyTorch Dataset & Chronological DataLoader Pipeline.

Loads 224x224 RGB candlestick images and causal directional labels from
`data/processed/dataset_index.csv`, enforces strict chronological session-level
separation across train / val / test splits, applies deterministic RGB
normalization, and preserves stock and timestamp metadata per sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import (
    BATCH_SIZE,
    CLASS_TO_ID,
    DATASET_INDEX_PATH,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    NUM_WORKERS,
    PROJECT_ROOT,
    RANDOM_SEED,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
)


def preprocess_rgb_array(
    rgb_array: np.ndarray,
    image_size: int = IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGE_MEAN,
    std: tuple[float, float, float] = IMAGE_STD,
) -> torch.Tensor:
    """Convert an HxWx3 RGB uint8/float array into a normalized CHW float32 tensor."""
    if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb_array.shape}.")

    is_uint8 = rgb_array.dtype == np.uint8
    if rgb_array.shape[0] != image_size or rgb_array.shape[1] != image_size:
        pil_img = Image.fromarray(rgb_array.astype(np.uint8), mode="RGB")
        pil_img = pil_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
        rgb_array = np.asarray(pil_img, dtype=np.float32)
    else:
        rgb_array = rgb_array.astype(np.float32)

    # Scale [0, 255] -> [0.0, 1.0], then normalize channel-wise.
    if is_uint8 or rgb_array.max() > 1.0:
        rgb_array = rgb_array / 255.0

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (rgb_array - mean_arr) / std_arr

    # Transpose HWC -> CHW
    chw = np.transpose(normalized, (2, 0, 1)).copy()
    return torch.from_numpy(chw)


def load_and_preprocess_image(
    image_path: Path,
    image_size: int = IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGE_MEAN,
    std: tuple[float, float, float] = IMAGE_STD,
) -> torch.Tensor:
    """Load an RGB image quickly via OpenCV (PIL fallback), resize if needed, normalize."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is not None:
        arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if arr.shape[0] != image_size or arr.shape[1] != image_size:
            arr = cv2.resize(arr, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        arr = arr.astype(np.float32) / 255.0
    else:
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            if rgb_img.size != (image_size, image_size):
                rgb_img = rgb_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb_img, dtype=np.float32) / 255.0

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean_arr) / std_arr
    chw = np.transpose(normalized, (2, 0, 1)).copy()
    return torch.from_numpy(chw)


def verify_chronological_splits(index_df: pd.DataFrame) -> None:
    """Verify strict chronological non-overlapping splits per stock."""
    required_cols = {
        "stock",
        "split",
        "window_start_timestamp",
        "window_end_timestamp",
        "target_timestamp",
        "target_class",
        "image_path",
    }
    missing = required_cols - set(index_df.columns)
    if missing:
        raise ValueError(f"dataset_index.csv missing required columns: {sorted(missing)}")

    for stock, sub in index_df.groupby("stock"):
        ws = pd.to_datetime(sub["window_start_timestamp"])
        we = pd.to_datetime(sub["window_end_timestamp"])
        tt = pd.to_datetime(sub["target_timestamp"])

        if not (ws < we).all() or not (we < tt).all():
            raise ValueError(f"Temporal ordering violation detected in {stock}.")

        tr_mask = sub["split"] == TRAIN_SPLIT
        va_mask = sub["split"] == VAL_SPLIT
        te_mask = sub["split"] == TEST_SPLIT

        if tr_mask.any() and va_mask.any():
            if not (tt[tr_mask].max() < ws[va_mask].min()):
                raise ValueError(
                    f"Split leakage in {stock}: train targets overlap val windows."
                )
        if va_mask.any() and te_mask.any():
            if not (tt[va_mask].max() < ws[te_mask].min()):
                raise ValueError(
                    f"Split leakage in {stock}: val targets overlap test windows."
                )


class CandlestickDataset(Dataset):
    """PyTorch Dataset for 224x224 candlestick chart images and 3-class labels."""

    def __init__(
        self,
        index_df: pd.DataFrame,
        project_root: Path = PROJECT_ROOT,
        image_size: int = IMAGE_SIZE,
        mean: tuple[float, float, float] = IMAGE_MEAN,
        std: tuple[float, float, float] = IMAGE_STD,
        return_metadata: bool = True,
    ) -> None:
        if index_df.empty:
            raise ValueError("Cannot construct CandlestickDataset from an empty DataFrame.")

        self.df = index_df.reset_index(drop=True)
        self.project_root = Path(project_root)
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self.return_metadata = return_metadata

        # Map target_class strictly to numerical IDs (DOWN=0, NEUTRAL=1, UP=2).
        unknown_classes = set(self.df["target_class"].unique()) - set(CLASS_TO_ID.keys())
        if unknown_classes:
            raise ValueError(f"Unknown target classes in dataset: {unknown_classes}")

        self.labels = self.df["target_class"].map(CLASS_TO_ID).astype(np.int64).to_numpy()
        self.image_paths = [
            self.project_root / str(rel_path) for rel_path in self.df["image_path"]
        ]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image_tensor = load_and_preprocess_image(
            image_path=self.image_paths[idx],
            image_size=self.image_size,
            mean=self.mean,
            std=self.std,
        )
        label_tensor = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        if not self.return_metadata:
            return image_tensor, label_tensor

        row = self.df.iloc[idx]
        metadata = {
            "sample_id": str(row.get("sample_id", idx)),
            "stock": str(row["stock"]),
            "split": str(row["split"]),
            "image_path": str(row["image_path"]),
            "window_start_timestamp": str(row["window_start_timestamp"]),
            "window_end_timestamp": str(row["window_end_timestamp"]),
            "target_timestamp": str(row["target_timestamp"]),
            "target_class": str(row["target_class"]),
        }
        return image_tensor, label_tensor, metadata


def load_dataset_index(
    index_path: Path = DATASET_INDEX_PATH,
    stocks: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load dataset metadata and verify chronological split integrity."""
    index_path = Path(index_path)
    if not index_path.exists():
        raise FileNotFoundError(f"Dataset index not found: {index_path}")

    df = pd.read_csv(index_path)
    if stocks is not None:
        df = df[df["stock"].isin(list(stocks))].reset_index(drop=True)

    verify_chronological_splits(df)
    return df


def create_dataloaders(
    index_path: Path = DATASET_INDEX_PATH,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    stocks: Optional[Sequence[str]] = None,
    include_test: bool = False,
    return_metadata: bool = True,
    seed: int = RANDOM_SEED,
    mean: tuple[float, float, float] = IMAGE_MEAN,
    std: tuple[float, float, float] = IMAGE_STD,
) -> dict[str, DataLoader]:
    """Create chronological train, val (and optionally isolated test) DataLoaders.

    Args:
        index_path: Path to `data/processed/dataset_index.csv`.
        batch_size: Mini-batch size.
        num_workers: Number of DataLoader worker processes.
        stocks: Optional subset of stocks to load.
        include_test: Keep False during training/tuning so test samples are not
            loaded until final evaluation.
        return_metadata: Whether each batch includes stock & timestamp metadata.
        seed: Random seed controlling train-batch shuffling generator.

    Returns:
        Dictionary mapping split name ('train', 'val', and optionally 'test')
        to its DataLoader.
    """
    df = load_dataset_index(index_path=index_path, stocks=stocks)

    split_names = [TRAIN_SPLIT, VAL_SPLIT]
    if include_test:
        split_names.append(TEST_SPLIT)

    loaders: dict[str, DataLoader] = {}
    generator = torch.Generator()
    generator.manual_seed(seed)

    for split_name in split_names:
        split_df = df[df["split"] == split_name].reset_index(drop=True)
        dataset = CandlestickDataset(
            index_df=split_df,
            mean=mean,
            std=std,
            return_metadata=return_metadata,
        )
        is_train = split_name == TRAIN_SPLIT
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=False,  # Not needed on MPS / CPU
            generator=generator if is_train else None,
        )

    return loaders
