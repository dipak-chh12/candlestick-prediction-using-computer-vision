"""Phase 4: Model Training Pipeline for Custom ViT and CNN Baseline.

Trains `CandlestickViT` and `CandlestickCNN` separately on the chronological
training and validation splits (test split is strictly untouched), using
AdamW, balanced CrossEntropyLoss weights computed from the training set,
early stopping on validation loss, and automatic Apple Silicon MPS -> CPU
selection with a safe CPU fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.cnn_model import build_cnn_model
from src.config import (
    BATCH_SIZE,
    CLASS_TO_ID,
    CNN_CHECKPOINT_PATH,
    DEFAULT_CNN_CONFIG,
    DEFAULT_VIT_CONFIG,
    EARLY_STOPPING_PATIENCE,
    ID_TO_CLASS,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_WORKERS,
    RANDOM_SEED,
    TRAINING_HISTORY_DIR,
    VIT_CHECKPOINT_PATH,
    WEIGHT_DECAY,
    get_device,
    set_seed,
)
from src.dataset import create_dataloaders
from src.vit_model import build_vit_model


def compute_train_class_weights(train_labels: np.ndarray) -> tuple[torch.Tensor, dict[str, int]]:
    """Compute inverse-frequency balanced class weights strictly from training labels."""
    counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    if (counts == 0).any():
        raise ValueError(f"Training set is missing one or more classes: counts={counts.tolist()}")

    total = float(counts.sum())
    weights = total / (NUM_CLASSES * counts.astype(np.float64))
    count_dict = {ID_TO_CLASS[i]: int(counts[i]) for i in range(NUM_CLASSES)}
    return torch.tensor(weights, dtype=torch.float32), count_dict


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (mean_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.detach().item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate model on validation split and return (mean_loss, accuracy, macro_f1)."""
    model.eval()
    running_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += float(loss.detach().item()) * batch_size
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    total = len(y_true)
    accuracy = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return running_loss / max(total, 1), accuracy, macro_f1


def _train_on_device(
    model_name: str,
    model_builder: Callable[[], nn.Module],
    model_config_dict: dict,
    checkpoint_path: Path,
    history_csv_path: Path,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> dict[str, object]:
    """Execute full training + early stopping loop on a specific torch.device."""
    set_seed(seed)
    model = model_builder().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    history_rows: list[dict[str, float | int]] = []

    print(f"\n{'=' * 76}")
    print(f"TRAINING {model_name.upper()} ON DEVICE: {device}")
    print(f"{'=' * 76}")

    total_start = time.time()
    for epoch in range(1, max_epochs + 1):
        ep_start = time.time()
        train_loss, train_acc = run_train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc, val_f1 = run_eval_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
        ep_time = time.time() - ep_start

        improved = val_loss < (best_val_loss - 1e-6)
        if improved:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0

            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_type": model_name,
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config_dict,
                    "class_to_id": CLASS_TO_ID,
                    "id_to_class": ID_TO_CLASS,
                    "image_size": IMAGE_SIZE,
                    "image_mean": IMAGE_MEAN,
                    "image_std": IMAGE_STD,
                    "class_weights": class_weights.cpu().tolist(),
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_accuracy": best_val_acc,
                    "best_val_macro_f1": best_val_f1,
                    "optimizer": "AdamW",
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "batch_size": BATCH_SIZE,
                    "random_seed": seed,
                    "device_trained": str(device),
                },
                checkpoint_path,
            )
        else:
            epochs_no_improve += 1

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "epoch_seconds": ep_time,
                "is_best": int(improved),
            }
        )

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} ({ep_time:4.1f}s) | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}{marker}"
        )

        if epochs_no_improve >= patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no val_loss improvement for {patience} consecutive epochs)."
            )
            break

    total_time = time.time() - total_start
    history_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

    print(
        f"Finished {model_name}: best_epoch={best_epoch}, "
        f"best_val_loss={best_val_loss:.4f}, best_val_acc={best_val_acc:.4f}, "
        f"total_time={total_time:.1f}s -> saved {checkpoint_path}"
    )

    return {
        "model_name": model_name,
        "device_used": str(device),
        "epochs_completed": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_acc,
        "best_val_macro_f1": best_val_f1,
        "total_seconds": total_time,
        "checkpoint_path": str(checkpoint_path),
        "history_csv_path": str(history_csv_path),
    }


def train_with_mps_fallback(
    model_name: str,
    model_builder: Callable[[], nn.Module],
    model_config_dict: dict,
    checkpoint_path: Path,
    history_csv_path: Path,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    preferred_device: torch.device,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> dict[str, object]:
    """Run training on preferred_device and safely fall back to CPU if MPS errors."""
    try:
        return _train_on_device(
            model_name=model_name,
            model_builder=model_builder,
            model_config_dict=model_config_dict,
            checkpoint_path=checkpoint_path,
            history_csv_path=history_csv_path,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            device=preferred_device,
            max_epochs=max_epochs,
            patience=patience,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed,
        )
    except RuntimeError as exc:
        if preferred_device.type != "mps":
            raise
        print(
            f"\n[WARN] MPS runtime failure encountered during {model_name} training: {exc}\n"
            "Falling back safely to CPU and restarting training for this model..."
        )
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        cpu_device = torch.device("cpu")
        return _train_on_device(
            model_name=model_name,
            model_builder=model_builder,
            model_config_dict=model_config_dict,
            checkpoint_path=checkpoint_path,
            history_csv_path=history_csv_path,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            device=cpu_device,
            max_epochs=max_epochs,
            patience=patience,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed,
        )


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides."""
    parser = argparse.ArgumentParser(description="Train custom ViT and CNN models.")
    parser.add_argument(
        "--model",
        choices=("both", "vit", "cnn"),
        default="both",
        help="Which model(s) to train (default: both).",
    )
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cpu"),
        default="auto",
        help="Compute device preference (default: auto -> MPS if available else CPU).",
    )
    return parser.parse_args()


def main() -> int:
    """Run Phase 4 training for ViT and CNN without accessing the test set."""
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = get_device(prefer_mps=True)
    elif args.device == "mps":
        device = get_device(prefer_mps=True)
    else:
        device = torch.device("cpu")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    # Strictly load ONLY train and val splits (test set stays untouched).
    loaders = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS,
        include_test=False,
        return_metadata=False,
        seed=args.seed,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    class_weights, train_counts = compute_train_class_weights(train_loader.dataset.labels)
    val_counts = {
        ID_TO_CLASS[i]: int((val_loader.dataset.labels == i).sum())
        for i in range(NUM_CLASSES)
    }

    print("\n" + "=" * 76)
    print("PHASE 4: TRAINING SETUP (TEST SET STRICTLY EXCLUDED)")
    print("=" * 76)
    print(f"Selected device       : {device}")
    print(f"Train samples         : {len(train_loader.dataset)} -> {train_counts}")
    print(f"Val samples           : {len(val_loader.dataset)} -> {val_counts}")
    print(
        "Balanced class weights: "
        + ", ".join(f"{ID_TO_CLASS[i]}={class_weights[i]:.4f}" for i in range(NUM_CLASSES))
    )
    print(
        f"Hyperparameters       : optimizer=AdamW, lr={args.lr}, weight_decay={args.weight_decay}, "
        f"batch_size={args.batch_size}, max_epochs={args.epochs}, patience={args.patience}, seed={args.seed}"
    )

    summaries: dict[str, object] = {
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
        "class_weights": {ID_TO_CLASS[i]: float(class_weights[i]) for i in range(NUM_CLASSES)},
        "models": {},
    }

    if args.model in ("both", "vit"):
        summaries["models"]["vit"] = train_with_mps_fallback(
            model_name="vit",
            model_builder=build_vit_model,
            model_config_dict=asdict(DEFAULT_VIT_CONFIG),
            checkpoint_path=VIT_CHECKPOINT_PATH,
            history_csv_path=TRAINING_HISTORY_DIR / "vit_history.csv",
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            preferred_device=device,
            max_epochs=args.epochs,
            patience=args.patience,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
        )

    if args.model in ("both", "cnn"):
        summaries["models"]["cnn"] = train_with_mps_fallback(
            model_name="cnn",
            model_builder=build_cnn_model,
            model_config_dict=asdict(DEFAULT_CNN_CONFIG),
            checkpoint_path=CNN_CHECKPOINT_PATH,
            history_csv_path=TRAINING_HISTORY_DIR / "cnn_history.csv",
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            preferred_device=device,
            max_epochs=args.epochs,
            patience=args.patience,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
        )

    summary_path = TRAINING_HISTORY_DIR / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved training summary: {summary_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
