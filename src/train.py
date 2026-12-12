"""Phase 4: Model Training Pipeline (Transfer Learning + Custom Baselines).

Trains pretrained transfer models (`resnet18`, `efficientnet_b0`, `vit_tiny`)
and/or custom baselines (`cnn`, `vit`) strictly on chronological train and
validation splits (test split stays untouched), using AdamW, linear warmup +
CosineAnnealingLR, balanced CrossEntropyLoss with label smoothing, per-class
recall anti-collapse monitoring, and CUDA / MPS / CPU support.
"""

from __future__ import annotations

import argparse
import json
import math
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
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader

from src.cnn_model import build_cnn_model
from src.config import (
    BATCH_SIZE,
    CLASS_TO_ID,
    CNN_CHECKPOINT_PATH,
    DATASET_INDEX_PATH,
    DEFAULT_CNN_CONFIG,
    DEFAULT_INTERVAL,
    DEFAULT_VIT_CONFIG,
    EARLY_STOPPING_PATIENCE,
    ID_TO_CLASS,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    INTERVAL_MINUTES,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_WORKERS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TRAINING_HISTORY_DIR,
    VIT_CHECKPOINT_PATH,
    WEIGHT_DECAY,
    get_device,
    set_seed,
)
from src.dataset import create_dataloaders
from src.transfer_models import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    TransferModelConfig,
    build_transfer_model,
)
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
) -> tuple[float, float, float, float, dict[str, float]]:
    """Evaluate validation split returning (loss, acc, macro_f1, min_recall, per_class_recall)."""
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
    recalls = recall_score(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0
    )
    per_class_recall = {ID_TO_CLASS[i]: float(recalls[i]) for i in range(NUM_CLASSES)}
    min_recall = float(np.min(recalls))
    return running_loss / max(total, 1), accuracy, macro_f1, min_recall, per_class_recall


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    max_epochs: int,
    warmup_epochs: int = 2,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine annealing decay."""
    warmup = max(0, min(warmup_epochs, max_epochs - 1))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        progress = float(epoch_idx - warmup) / float(max(1, max_epochs - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _train_on_device(
    model_name: str,
    model_builder: Callable[[], nn.Module],
    model_config_dict: dict,
    checkpoint_path: Path,
    history_csv_path: Path,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
    interval: str,
    device: torch.device,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    label_smoothing: float,
    seed: int,
) -> dict[str, object]:
    """Execute training + validation macro-F1 / loss checkpointing on device."""
    set_seed(seed)
    model = model_builder().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = _build_scheduler(optimizer, max_epochs=max_epochs, warmup_epochs=2)

    # Select best non-collapsed checkpoint prioritizing macro_f1 (with min_recall > 0.05)
    best_score = -1.0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    history_rows: list[dict[str, float | int]] = []

    print(f"\n{'=' * 78}")
    print(f"TRAINING {model_name.upper()} ON DEVICE: {device} (interval={interval}, lr={learning_rate})")
    print(f"{'=' * 78}")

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
        val_loss, val_acc, val_f1, min_rec, cls_rec = run_eval_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
        scheduler.step()
        ep_time = time.time() - ep_start

        # Prefer balanced non-collapsed checkpoints; break ties with lower val_loss
        non_collapsed = min_rec >= 0.05
        composite_score = val_f1 if non_collapsed else (val_f1 * 0.25)
        improved = (composite_score > best_score + 1e-4) or (
            abs(composite_score - best_score) <= 1e-4 and val_loss < best_val_loss - 1e-5
        )
        if improved:
            best_score = composite_score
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
                    "image_mean": image_mean,
                    "image_std": image_std,
                    "interval": interval,
                    "class_weights": class_weights.cpu().tolist(),
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_accuracy": best_val_acc,
                    "best_val_macro_f1": best_val_f1,
                    "optimizer": "AdamW",
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "label_smoothing": label_smoothing,
                    "batch_size": train_loader.batch_size,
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
                "val_min_recall": min_rec,
                "epoch_seconds": ep_time,
                "is_best": int(improved),
            }
        )

        marker = " *BEST*" if improved else ""
        rec_str = f"D:{cls_rec['DOWN']:.2f} N:{cls_rec['NEUTRAL']:.2f} U:{cls_rec['UP']:.2f}"
        print(
            f"Ep {epoch:02d}/{max_epochs:02d} ({ep_time:4.1f}s) | "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
            f"va_loss={val_loss:.4f} va_acc={val_acc:.4f} va_f1={val_f1:.4f} [{rec_str}]{marker}",
            flush=True,
        )

        if epochs_no_improve >= patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no macro-F1/loss improvement for {patience} consecutive epochs)."
            )
            break

    total_time = time.time() - total_start
    history_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

    print(
        f"Finished {model_name}: best_epoch={best_epoch}, "
        f"best_val_loss={best_val_loss:.4f}, best_val_acc={best_val_acc:.4f}, "
        f"best_val_f1={best_val_f1:.4f}, time={total_time:.1f}s -> {checkpoint_path}"
    )

    def _rel_path(p: Path) -> str:
        try:
            return str(p.relative_to(_PROJECT_ROOT))
        except ValueError:
            return str(p)

    return {
        "model_name": model_name,
        "device_used": str(device),
        "epochs_completed": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_acc,
        "best_val_macro_f1": best_val_f1,
        "total_seconds": total_time,
        "checkpoint_path": _rel_path(checkpoint_path),
        "history_csv_path": _rel_path(history_csv_path),
    }


def train_with_mps_fallback(
    preferred_device: torch.device,
    **kwargs,
) -> dict[str, object]:
    """Run training on preferred_device and safely fall back to CPU if MPS errors."""
    try:
        return _train_on_device(device=preferred_device, **kwargs)
    except RuntimeError as exc:
        if preferred_device.type != "mps":
            raise
        print(
            f"\n[WARN] MPS runtime failure encountered during {kwargs['model_name']} training: {exc}\n"
            "Falling back safely to CPU and restarting training for this model..."
        )
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        return _train_on_device(device=torch.device("cpu"), **kwargs)


def parse_args() -> argparse.Namespace:
    """Parse CLI overrides for training."""
    parser = argparse.ArgumentParser(description="Train candlestick vision models.")
    parser.add_argument(
        "--model",
        choices=("core", "both", "resnet18", "efficientnet_b0", "vit_tiny", "cnn", "vit"),
        default="core",
        help="core = resnet18 + cnn + vit; both = vit + cnn; or single architecture.",
    )
    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MINUTES.keys()),
        default=DEFAULT_INTERVAL,
        help="Processed dataset interval to train on (default: 5m -> data/processed/).",
    )
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=None, help="Optional LR override.")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Compute device preference (default: auto -> CUDA -> MPS -> CPU).",
    )
    return parser.parse_args()


def _resolve_model_specs(model_arg: str) -> list[str]:
    if model_arg == "core":
        return ["resnet18", "cnn", "vit"]
    if model_arg == "both":
        return ["vit", "cnn"]
    return [model_arg]


def main() -> int:
    """Run Phase 4 training without accessing the test set."""
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = get_device(prefer_mps=True, prefer_cuda=True)
    elif args.device == "cuda":
        device = get_device(prefer_mps=False, prefer_cuda=True)
    elif args.device == "mps":
        device = get_device(prefer_mps=True, prefer_cuda=False)
    else:
        device = torch.device("cpu")

    processed_dir = (
        PROCESSED_DATA_DIR if args.interval == DEFAULT_INTERVAL else PROCESSED_DATA_DIR / args.interval
    )
    index_path = processed_dir / "dataset_index.csv"
    if not index_path.exists():
        index_path = DATASET_INDEX_PATH

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    specs = _resolve_model_specs(args.model)
    summaries: dict[str, object] = {
        "interval": args.interval,
        "index_path": str(index_path.relative_to(_PROJECT_ROOT)),
        "models": {},
    }

    for spec in specs:
        is_transfer = spec in ("resnet18", "efficientnet_b0", "vit_tiny")
        mean = IMAGENET_MEAN if is_transfer else IMAGE_MEAN
        std = IMAGENET_STD if is_transfer else IMAGE_STD
        lr = args.lr if args.lr is not None else (2e-4 if is_transfer else LEARNING_RATE)

        loaders = create_dataloaders(
            index_path=index_path,
            batch_size=args.batch_size,
            num_workers=NUM_WORKERS,
            include_test=False,
            return_metadata=False,
            seed=args.seed,
            mean=mean,
            std=std,
        )
        train_loader = loaders["train"]
        val_loader = loaders["val"]

        class_weights, train_counts = compute_train_class_weights(train_loader.dataset.labels)
        val_counts = {
            ID_TO_CLASS[i]: int((val_loader.dataset.labels == i).sum())
            for i in range(NUM_CLASSES)
        }
        summaries["train_samples"] = len(train_loader.dataset)
        summaries["val_samples"] = len(val_loader.dataset)
        summaries["train_class_counts"] = train_counts
        summaries["val_class_counts"] = val_counts
        summaries["class_weights"] = {ID_TO_CLASS[i]: float(class_weights[i]) for i in range(NUM_CLASSES)}

        if spec == "vit":
            builder = build_vit_model
            cfg_dict = asdict(DEFAULT_VIT_CONFIG)
            ckpt_path = VIT_CHECKPOINT_PATH
        elif spec == "cnn":
            builder = build_cnn_model
            cfg_dict = asdict(DEFAULT_CNN_CONFIG)
            ckpt_path = CNN_CHECKPOINT_PATH
        else:
            t_cfg = TransferModelConfig(arch=spec, num_classes=NUM_CLASSES, dropout=0.3, pretrained=True)
            builder = lambda c=t_cfg: build_transfer_model(c)
            cfg_dict = asdict(t_cfg)
            ckpt_path = MODELS_DIR / f"{spec}_model.pth"

        summaries["models"][spec] = train_with_mps_fallback(
            preferred_device=device,
            model_name=spec,
            model_builder=builder,
            model_config_dict=cfg_dict,
            checkpoint_path=ckpt_path,
            history_csv_path=TRAINING_HISTORY_DIR / f"{spec}_history.csv",
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            image_mean=mean,
            image_std=std,
            interval=args.interval,
            max_epochs=args.epochs,
            patience=args.patience,
            learning_rate=lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            seed=args.seed,
        )

    summary_path = TRAINING_HISTORY_DIR / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved training summary: {summary_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
