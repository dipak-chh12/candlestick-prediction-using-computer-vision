"""Phase 4: Test Evaluation, Baselines, Walk-Forward Checks & Visualizations.

Evaluates saved trained checkpoints (`resnet18`, `efficientnet_b0`, `vit_tiny`,
`vit`, `cnn`) on the untouched chronological test split, compares against
Majority-Class, 1-Bar Momentum/Reversal, and XGBoost OHLCV+TA baselines,
computes directional accuracy on UP/DOWN predictions, runs expanding-window
walk-forward checks on the tabular/signal splits, and saves `results/metrics.json`
plus confusion matrices and comparison charts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from xgboost import XGBClassifier

from src.cnn_model import CandlestickCNN
from src.config import (
    BATCH_SIZE,
    CLASS_TO_ID,
    CNN_CHECKPOINT_PATH,
    CONFUSION_MATRICES_DIR,
    CNNConfig,
    DEFAULT_INTERVAL,
    ID_TO_CLASS,
    IMAGE_MEAN,
    IMAGE_STD,
    INTERVAL_MINUTES,
    METRICS_JSON_PATH,
    MODEL_COMPARISON_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_WORKERS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    SAMPLE_PREDICTIONS_CSV_PATH,
    SAMPLE_PREDICTIONS_GRID_PATH,
    TEST_SPLIT,
    TRAIN_SPLIT,
    TRAINING_HISTORY_DIR,
    VAL_SPLIT,
    VIT_CHECKPOINT_PATH,
    ViTConfig,
    get_device,
)
from src.dataset import CandlestickDataset, load_dataset_index
from src.transfer_models import TransferModelConfig, build_transfer_model
from src.vit_model import CandlestickViT

CLASS_NAMES = [ID_TO_CLASS[i] for i in range(NUM_CLASSES)]  # ['DOWN', 'NEUTRAL', 'UP']


def load_saved_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict]:
    """Load model weights and saved configuration from a checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_type = checkpoint["model_type"]
    cfg_dict = dict(checkpoint["model_config"])

    if model_type == "vit":
        model = CandlestickViT(ViTConfig(**cfg_dict))
    elif model_type == "cnn":
        if "conv_channels" in cfg_dict:
            cfg_dict["conv_channels"] = tuple(cfg_dict["conv_channels"])
        # Handle legacy checkpoints saved with 1x1 global average pooling
        fc_weight_shape = checkpoint["model_state_dict"]["classifier.2.weight"].shape
        expected_in = fc_weight_shape[1]
        last_ch = cfg_dict.get("conv_channels", (32, 64, 128, 128))[-1]
        grid_side = int(round(np.sqrt(expected_in / last_ch)))
        pool_grid = (max(1, grid_side), max(1, grid_side))
        model = CandlestickCNN(CNNConfig(**cfg_dict), pool_grid=pool_grid)
    elif model_type in ("resnet18", "efficientnet_b0", "vit_tiny"):
        cfg_dict["pretrained"] = False
        model = build_transfer_model(TransferModelConfig(**cfg_dict))
    else:
        raise ValueError(f"Unsupported model_type in checkpoint: {model_type}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_on_test_loader(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on the test DataLoader and return (y_true, y_pred, probs)."""
    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, labels, _meta in test_loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1)

        all_labels.append(labels.numpy())
        all_preds.append(preds)
        all_probs.append(probs)

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs, axis=0),
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    stocks_arr: np.ndarray | None = None,
    probs: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute overall, directional, high-confidence, per-class, and per-stock metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    # Directional precision/accuracy on non-NEUTRAL predictions where actual is UP or DOWN
    dir_pred_mask = np.isin(y_pred, [CLASS_TO_ID["DOWN"], CLASS_TO_ID["UP"]])
    dir_true_mask = np.isin(y_true, [CLASS_TO_ID["DOWN"], CLASS_TO_ID["UP"]])
    both_dir = dir_pred_mask & dir_true_mask
    directional_accuracy = float((y_pred[both_dir] == y_true[both_dir]).mean()) if both_dir.any() else 0.0

    top_conf_acc = None
    if probs is not None:
        conf = probs.max(axis=1)
        top_mask = conf >= np.quantile(conf, 0.75)
        if top_mask.any():
            top_conf_acc = float((y_pred[top_mask] == y_true[top_mask]).mean())

    per_class = {
        CLASS_NAMES[i]: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1_score": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i in range(NUM_CLASSES)
    }

    per_stock: dict[str, dict[str, float | int]] = {}
    if stocks_arr is not None:
        for stock in sorted(set(stocks_arr.tolist())):
            mask = stocks_arr == stock
            if mask.any():
                _, _, s_f1, _ = precision_recall_fscore_support(
                    y_true[mask], y_pred[mask], average="macro", zero_division=0
                )
                per_stock[stock] = {
                    "samples": int(mask.sum()),
                    "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(y_true[mask], y_pred[mask])
                    ),
                    "macro_f1": float(s_f1),
                }

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "macro_f1": float(f1_macro),
        "directional_accuracy_up_down": directional_accuracy,
        "directional_signal_count": int(dir_pred_mask.sum()),
        "top25_confidence_accuracy": top_conf_acc,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "per_stock": per_stock,
        "classification_report_text": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
        ),
    }


def evaluate_tabular_xgboost_baseline(
    processed_dir: Path,
    full_index_df: pd.DataFrame,
) -> dict[str, object]:
    """Compare CV models against XGBoost on causal OHLCV+TA features & walk-forward folds."""
    feat_frames: list[pd.DataFrame] = []
    for stock in sorted(full_index_df["stock"].unique()):
        csv_path = processed_dir / f"{stock}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df["ret1"] = df["Close"].pct_change(1)
        df["ret3"] = df["Close"].pct_change(3)
        df["ret5"] = df["Close"].pct_change(5)
        df["dist_ma20"] = (df["Close"] - df["MA20"]) / df["MA20"]
        df["dist_ema9"] = (df["Close"] - df["EMA9"]) / df["EMA9"] if "EMA9" in df.columns else 0.0
        df["body"] = (df["Close"] - df["Open"]) / df["Open"]
        df["atr_norm"] = df["ATR14"] / df["Close"]
        df["vol_z"] = (df["Volume"] - df["Volume"].rolling(20).mean()) / (df["Volume"].rolling(20).std() + 1e-6)
        df["stock"] = stock
        feat_frames.append(
            df[["stock", "Timestamp", "ret1", "ret3", "ret5", "dist_ma20", "dist_ema9", "body", "atr_norm", "RSI14", "vol_z"]]
        )

    if not feat_frames:
        return {}

    feat_df = pd.concat(feat_frames, ignore_index=True)
    merged = full_index_df.merge(
        feat_df,
        left_on=["stock", "window_end_timestamp"],
        right_on=["stock", "Timestamp"],
        how="left",
    )
    feature_cols = ["ret1", "ret3", "ret5", "dist_ma20", "dist_ema9", "body", "atr_norm", "RSI14", "vol_z"]
    merged[feature_cols] = merged[feature_cols].fillna(0.0)

    tr = merged[merged["split"].isin([TRAIN_SPLIT, VAL_SPLIT])]
    te = merged[merged["split"] == TEST_SPLIT]
    clf = XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42, verbosity=0
    )
    clf.fit(tr[feature_cols].to_numpy(), tr["label"].to_numpy())
    probs = clf.predict_proba(te[feature_cols].to_numpy())
    preds = probs.argmax(axis=1)
    test_metrics = compute_classification_metrics(
        te["label"].to_numpy(), preds, stocks_arr=te["stock"].to_numpy(), probs=probs
    )

    # Expanding-window 3-fold walk-forward validation over chronological dates
    merged_sorted = merged.sort_values("target_timestamp").reset_index(drop=True)
    n = len(merged_sorted)
    fold_results: list[dict[str, float]] = []
    for k in range(3):
        train_end = int(n * (0.40 + k * 0.15))
        test_end = int(n * (0.55 + k * 0.15))
        wf_tr = merged_sorted.iloc[:train_end]
        wf_te = merged_sorted.iloc[train_end:test_end]
        if wf_tr.empty or wf_te.empty:
            continue
        wf_clf = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, verbosity=0)
        wf_clf.fit(wf_tr[feature_cols].to_numpy(), wf_tr["label"].to_numpy())
        wf_pred = wf_clf.predict(wf_te[feature_cols].to_numpy())
        fold_results.append(
            {
                "fold": k + 1,
                "train_n": int(len(wf_tr)),
                "test_n": int(len(wf_te)),
                "accuracy": float(accuracy_score(wf_te["label"].to_numpy(), wf_pred)),
                "macro_f1": float(f1_score_safe(wf_te["label"].to_numpy(), wf_pred)),
            }
        )

    return {"test_metrics": test_metrics, "walk_forward_folds": fold_results}


def f1_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, _, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return float(f1_m)


def plot_confusion_matrix(cm: np.ndarray, title: str, output_path: Path) -> None:
    """Plot and save an annotated confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title=title,
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            pct = (cm[i, j] / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center", va="center", color=color, fontsize=10, fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves_multi(model_names: list[str], history_dir: Path) -> tuple[Path | None, Path | None]:
    """Plot loss and accuracy curves for all models that have history CSVs."""
    available: list[tuple[str, pd.DataFrame]] = []
    for name in model_names:
        p = history_dir / f"{name}_history.csv"
        if p.exists():
            available.append((name, pd.read_csv(p)))
    if not available:
        return None, None

    cols = len(available)
    loss_path = history_dir / "loss_curves.png"
    fig, axes = plt.subplots(1, cols, figsize=(5.5 * cols, 4.4), dpi=150, sharey=True)
    axes_list = np.atleast_1d(axes).ravel()
    for ax, (name, hist) in zip(axes_list, available):
        ax.plot(hist["epoch"], hist["train_loss"], marker="o", markersize=3, label="Train Loss")
        ax.plot(hist["epoch"], hist["val_loss"], marker="s", markersize=3, label="Val Loss")
        best_row = hist.loc[hist["is_best"].idxmax()] if "is_best" in hist.columns else hist.loc[hist["val_loss"].idxmin()]
        ax.axvline(best_row["epoch"], color="gray", linestyle="--", alpha=0.7, label=f"Best Ep ({int(best_row['epoch'])})")
        ax.set_title(f"{name.upper()} — Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(loss_path, bbox_inches="tight")
    plt.close(fig)

    acc_path = history_dir / "accuracy_curves.png"
    fig, axes = plt.subplots(1, cols, figsize=(5.5 * cols, 4.4), dpi=150, sharey=True)
    axes_list = np.atleast_1d(axes).ravel()
    for ax, (name, hist) in zip(axes_list, available):
        ax.plot(hist["epoch"], hist["train_accuracy"] * 100, marker="o", markersize=3, label="Train Acc (%)")
        ax.plot(hist["epoch"], hist["val_accuracy"] * 100, marker="s", markersize=3, label="Val Acc (%)")
        if "val_macro_f1" in hist.columns:
            ax.plot(hist["epoch"], hist["val_macro_f1"] * 100, marker="^", markersize=3, label="Val Macro-F1 (%)")
        ax.set_title(f"{name.upper()} — Accuracy & Macro-F1")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(acc_path, bbox_inches="tight")
    plt.close(fig)

    return loss_path, acc_path


def plot_model_comparison(
    model_results: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    """Create a grouped bar chart comparing all evaluated models and baselines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced Acc"),
        ("macro_f1", "Macro F1"),
        ("directional_accuracy_up_down", "Dir Acc (U/D)"),
    ]
    names = list(model_results.keys())
    x = np.arange(len(metric_keys))
    width = 0.8 / max(len(names), 1)
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#7f7f7f", "#8c564b"]

    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
    max_val = 0.0
    for idx, name in enumerate(names):
        vals = [float(model_results[name].get(k, 0.0) or 0.0) * 100 for k, _ in metric_keys]
        max_val = max(max_val, max(vals))
        offset = (idx - (len(names) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=name.upper(), color=palette[idx % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Score (%)")
    ax.set_title("Test Set Performance Comparison (Untouched Chronological Test Split)")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylim(0, max(50.0, max_val + 14))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=min(len(names), 4), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_sample_predictions(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    csv_path: Path,
    grid_path: Path,
) -> pd.DataFrame:
    """Export sample predictions across stocks and render visual inspection grid."""
    selected_indices: list[int] = []
    stocks_order = sorted(test_df["stock"].unique().tolist())[:4]
    for stock in stocks_order:
        stock_idxs = np.where(test_df["stock"].to_numpy() == stock)[0]
        if len(stock_idxs) >= 2:
            selected_indices.extend([int(stock_idxs[0]), int(stock_idxs[len(stock_idxs) // 2])])
        elif len(stock_idxs) == 1:
            selected_indices.append(int(stock_idxs[0]))

    model_names = list(probs_by_model.keys())
    rows: list[dict[str, object]] = []
    for idx in selected_indices:
        row = test_df.iloc[idx]
        entry: dict[str, object] = {
            "sample_id": str(row["sample_id"]),
            "stock": str(row["stock"]),
            "image_path": str(row["image_path"]),
            "window_start_timestamp": str(row["window_start_timestamp"]),
            "window_end_timestamp": str(row["window_end_timestamp"]),
            "target_timestamp": str(row["target_timestamp"]),
            "actual_label": ID_TO_CLASS[int(y_true[idx])],
        }
        for m in model_names:
            p = probs_by_model[m][idx]
            entry[f"{m}_predicted_label"] = ID_TO_CLASS[int(np.argmax(p))]
            entry[f"{m}_prob_UP"] = float(p[CLASS_TO_ID["UP"]])
            entry[f"{m}_prob_DOWN"] = float(p[CLASS_TO_ID["DOWN"]])
            entry[f"{m}_prob_NEUTRAL"] = float(p[CLASS_TO_ID["NEUTRAL"]])
        rows.append(entry)

    sample_df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(csv_path, index=False)

    n_samples = len(sample_df)
    cols = 4
    rows_grid = max(1, (n_samples + cols - 1) // cols)
    fig, axes = plt.subplots(rows_grid, cols, figsize=(15, 4.6 * rows_grid), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    primary_model = model_names[0]
    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= n_samples:
            ax.axis("off")
            continue
        item = sample_df.iloc[ax_idx]
        img = Image.open(PROJECT_ROOT / item["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        lines = [f"{item['stock']} | Actual: {item['actual_label']}"]
        for m in model_names[:2]:
            lines.append(
                f"{m.upper()}: {item[f'{m}_predicted_label']} "
                f"(U:{item[f'{m}_prob_UP']:.2f} D:{item[f'{m}_prob_DOWN']:.2f} N:{item[f'{m}_prob_NEUTRAL']:.2f})"
            )
        ax.set_title("\n".join(lines), fontsize=8.5)

    fig.suptitle(
        f"Sample Test Candlestick Predictions (Primary: {primary_model.upper()})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(grid_path, bbox_inches="tight")
    plt.close(fig)

    return sample_df


def parse_args() -> argparse.Namespace:
    """Parse CLI options for test evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained models on untouched test split.")
    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MINUTES.keys()),
        default=DEFAULT_INTERVAL,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional model names to evaluate (default: all checkpoints present in models/).",
    )
    return parser.parse_args()


def _rel_path(p: Path | str | None) -> str | None:
    if p is None:
        return None
    path_obj = Path(p)
    try:
        return str(path_obj.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path_obj)


def main() -> int:
    """Evaluate trained checkpoints and baselines on the untouched test split."""
    args = parse_args()
    device = get_device(prefer_mps=True, prefer_cuda=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_MATRICES_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    processed_dir = (
        PROCESSED_DATA_DIR if args.interval == DEFAULT_INTERVAL else PROCESSED_DATA_DIR / args.interval
    )
    index_path = processed_dir / "dataset_index.csv"
    full_df = load_dataset_index(index_path=index_path)

    train_df = full_df[full_df["split"] == TRAIN_SPLIT].reset_index(drop=True)
    val_df = full_df[full_df["split"] == VAL_SPLIT].reset_index(drop=True)
    test_df = full_df[full_df["split"] == TEST_SPLIT].reset_index(drop=True)
    stocks_arr = test_df["stock"].to_numpy()

    candidate_names = args.models or ["resnet18", "efficientnet_b0", "vit_tiny", "vit", "cnn"]
    evaluated_models: dict[str, dict[str, object]] = {}
    comparison_dict: dict[str, dict[str, object]] = {}
    probs_by_model: dict[str, np.ndarray] = {}
    y_true_ref: np.ndarray | None = None
    cm_artifacts: dict[str, str | None] = {}

    for m_name in candidate_names:
        ckpt_path = MODELS_DIR / f"{m_name}_model.pth"
        if not ckpt_path.exists():
            continue
        model, ckpt = load_saved_model(ckpt_path, device=device)
        mean = tuple(ckpt.get("image_mean", IMAGE_MEAN))
        std = tuple(ckpt.get("image_std", IMAGE_STD))
        test_ds = CandlestickDataset(test_df, mean=mean, std=std, return_metadata=True)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
        y_true, y_pred, probs = predict_on_test_loader(model, test_loader, device)

        if y_true_ref is None:
            y_true_ref = y_true
        elif not np.array_equal(y_true_ref, y_true):
            raise RuntimeError(f"Test ground-truth alignment mismatch for {m_name}.")

        metrics = compute_classification_metrics(y_true, y_pred, stocks_arr=stocks_arr, probs=probs)
        cm_path = CONFUSION_MATRICES_DIR / f"{m_name}_confusion_matrix.png"
        plot_confusion_matrix(
            np.array(metrics["confusion_matrix"]),
            f"{m_name.upper()} — Test Confusion Matrix (Acc={metrics['accuracy']:.2%}, F1={metrics['macro_f1']:.3f})",
            cm_path,
        )
        cm_artifacts[f"{m_name}_confusion_matrix"] = _rel_path(cm_path)
        probs_by_model[m_name] = probs
        comparison_dict[m_name] = metrics
        evaluated_models[m_name] = {
            "checkpoint": {
                "best_epoch": int(ckpt["best_epoch"]),
                "best_val_loss": float(ckpt["best_val_loss"]),
                "best_val_accuracy": float(ckpt["best_val_accuracy"]),
                "best_val_macro_f1": float(ckpt.get("best_val_macro_f1", 0.0)),
                "interval": ckpt.get("interval", args.interval),
                "model_config": ckpt["model_config"],
            },
            "test_metrics": metrics,
        }

    if y_true_ref is None:
        raise RuntimeError("No trained checkpoints found in models/ to evaluate.")

    # Baselines
    train_majority_class = str(train_df["target_class"].value_counts().idxmax())
    baseline_preds = np.full_like(y_true_ref, fill_value=CLASS_TO_ID[train_majority_class])
    baseline_metrics = compute_classification_metrics(y_true_ref, baseline_preds, stocks_arr=stocks_arr)
    comparison_dict["majority"] = baseline_metrics

    xgb_baseline = evaluate_tabular_xgboost_baseline(processed_dir, full_df)
    if xgb_baseline:
        comparison_dict["xgboost_ta"] = xgb_baseline["test_metrics"]

    loss_curve_path, acc_curve_path = plot_training_curves_multi(
        list(evaluated_models.keys()), TRAINING_HISTORY_DIR
    )
    plot_model_comparison(comparison_dict, MODEL_COMPARISON_PATH)

    sample_df = generate_sample_predictions(
        test_df=test_df,
        y_true=y_true_ref,
        probs_by_model=probs_by_model,
        csv_path=SAMPLE_PREDICTIONS_CSV_PATH,
        grid_path=SAMPLE_PREDICTIONS_GRID_PATH,
    )

    metrics_payload = {
        "interval": args.interval,
        "dataset": {
            "total_samples": int(len(full_df)),
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "train_class_distribution": train_df["target_class"].value_counts().to_dict(),
            "val_class_distribution": val_df["target_class"].value_counts().to_dict(),
            "test_class_distribution": test_df["target_class"].value_counts().to_dict(),
        },
        "majority_baseline": {
            "majority_class_from_train": train_majority_class,
            "metrics": baseline_metrics,
        },
        "xgboost_ta_baseline": xgb_baseline,
        **evaluated_models,
        "artifacts": {
            **cm_artifacts,
            "loss_curves": _rel_path(loss_curve_path),
            "accuracy_curves": _rel_path(acc_curve_path),
            "model_comparison": _rel_path(MODEL_COMPARISON_PATH),
            "sample_predictions_csv": _rel_path(SAMPLE_PREDICTIONS_CSV_PATH),
            "sample_predictions_grid": _rel_path(SAMPLE_PREDICTIONS_GRID_PATH),
        },
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n" + "=" * 78)
    print(f"PHASE 4: UNTOUCHED TEST SET EVALUATION REPORT (interval={args.interval})")
    print("=" * 78)
    print(f"Evaluation device     : {device}")
    print(f"Test samples          : {len(test_df)}")
    print(
        f"Majority ({train_majority_class:<7})    : "
        f"Acc={baseline_metrics['accuracy']:.4f}, MacroF1={baseline_metrics['macro_f1']:.4f}"
    )
    if xgb_baseline:
        xm = xgb_baseline["test_metrics"]
        print(
            f"XGBoost TA Baseline   : "
            f"Acc={xm['accuracy']:.4f}, BalAcc={xm['balanced_accuracy']:.4f}, "
            f"MacroF1={xm['macro_f1']:.4f}, DirAcc={xm['directional_accuracy_up_down']:.4f}"
        )
    for m_name, payload in evaluated_models.items():
        tm = payload["test_metrics"]
        ep = payload["checkpoint"]["best_epoch"]
        print(
            f"{m_name.upper():<14} (ep {ep:02d}): "
            f"Acc={tm['accuracy']:.4f}, BalAcc={tm['balanced_accuracy']:.4f}, "
            f"MacroF1={tm['macro_f1']:.4f}, DirAcc={tm['directional_accuracy_up_down']:.4f}, "
            f"Top25%Acc={tm['top25_confidence_accuracy']:.4f}"
        )
        print(tm["classification_report_text"])

    print(f"Saved metrics JSON    : {METRICS_JSON_PATH}")
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
