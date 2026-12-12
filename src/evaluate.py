"""Phase 4: Test Evaluation, Visualization, and Sample Prediction Pipeline.

Evaluates the saved best ViT and CNN checkpoints on the untouched chronological
test split, compares against a majority-class baseline, saves metrics to
`results/metrics.json`, generates confusion matrices, loss/accuracy curves,
model comparison charts, and tests individual candlestick images with softmax
class probabilities.
"""

from __future__ import annotations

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

from src.cnn_model import CandlestickCNN
from src.config import (
    BATCH_SIZE,
    CLASS_TO_ID,
    CNN_CHECKPOINT_PATH,
    CONFUSION_MATRICES_DIR,
    CNNConfig,
    ID_TO_CLASS,
    METRICS_JSON_PATH,
    MODEL_COMPARISON_PATH,
    NUM_CLASSES,
    NUM_WORKERS,
    PROJECT_ROOT,
    RESULTS_DIR,
    SAMPLE_PREDICTIONS_CSV_PATH,
    SAMPLE_PREDICTIONS_GRID_PATH,
    STOCKS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    TRAINING_HISTORY_DIR,
    VAL_SPLIT,
    VIT_CHECKPOINT_PATH,
    ViTConfig,
    get_device,
)
from src.dataset import CandlestickDataset, load_dataset_index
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
    cfg_dict = checkpoint["model_config"]

    if model_type == "vit":
        cfg_dict = dict(cfg_dict)
        model = CandlestickViT(ViTConfig(**cfg_dict))
    elif model_type == "cnn":
        cfg_dict = dict(cfg_dict)
        if "conv_channels" in cfg_dict:
            cfg_dict["conv_channels"] = tuple(cfg_dict["conv_channels"])
        model = CandlestickCNN(CNNConfig(**cfg_dict))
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
) -> dict[str, object]:
    """Compute overall, per-class, and optional per-stock test metrics."""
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
        for stock in STOCKS:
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
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "per_stock": per_stock,
        "classification_report_text": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
        ),
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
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
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            pct = (cm[i, j] / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    vit_hist: pd.DataFrame,
    cnn_hist: pd.DataFrame,
    history_dir: Path,
) -> tuple[Path, Path]:
    """Generate separate loss and accuracy training/validation curve plots."""
    history_dir.mkdir(parents=True, exist_ok=True)

    # 1. Loss curves
    loss_path = history_dir / "loss_curves.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, sharey=True)
    for ax, hist, name in (
        (axes[0], vit_hist, "Custom ViT"),
        (axes[1], cnn_hist, "Custom CNN Baseline"),
    ):
        ax.plot(hist["epoch"], hist["train_loss"], marker="o", markersize=4, label="Train Loss")
        ax.plot(hist["epoch"], hist["val_loss"], marker="s", markersize=4, label="Val Loss")
        best_row = hist.loc[hist["val_loss"].idxmin()]
        ax.axvline(best_row["epoch"], color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({int(best_row['epoch'])})")
        ax.set_title(f"{name} — Loss Curves")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()
    fig.savefig(loss_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Accuracy curves
    acc_path = history_dir / "accuracy_curves.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, sharey=True)
    for ax, hist, name in (
        (axes[0], vit_hist, "Custom ViT"),
        (axes[1], cnn_hist, "Custom CNN Baseline"),
    ):
        ax.plot(hist["epoch"], hist["train_accuracy"] * 100, marker="o", markersize=4, label="Train Accuracy (%)")
        ax.plot(hist["epoch"], hist["val_accuracy"] * 100, marker="s", markersize=4, label="Val Accuracy (%)")
        best_row = hist.loc[hist["val_loss"].idxmin()]
        ax.axvline(best_row["epoch"], color="gray", linestyle="--", alpha=0.7, label=f"Best Checkpoint (Ep {int(best_row['epoch'])})")
        ax.set_title(f"{name} — Accuracy Curves")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()
    fig.savefig(acc_path, bbox_inches="tight")
    plt.close(fig)

    return loss_path, acc_path


def plot_model_comparison(
    vit_metrics: dict[str, object],
    cnn_metrics: dict[str, object],
    baseline_metrics: dict[str, object],
    output_path: Path,
) -> None:
    """Create a grouped bar chart comparing ViT, CNN, and Majority Baseline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced Acc"),
        ("macro_f1", "Macro F1"),
        ("macro_precision", "Macro Prec"),
        ("macro_recall", "Macro Recall"),
    ]

    x = np.arange(len(metric_keys))
    width = 0.25

    vit_vals = [float(vit_metrics[k]) * 100 for k, _ in metric_keys]
    cnn_vals = [float(cnn_metrics[k]) * 100 for k, _ in metric_keys]
    base_vals = [float(baseline_metrics[k]) * 100 for k, _ in metric_keys]

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=150)
    b1 = ax.bar(x - width, vit_vals, width, label="Custom ViT", color="#1f77b4")
    b2 = ax.bar(x, cnn_vals, width, label="Custom CNN Baseline", color="#2ca02c")
    b3 = ax.bar(x + width, base_vals, width, label="Majority-Class Baseline", color="#7f7f7f")

    ax.set_ylabel("Score (%)")
    ax.set_title("Test Set Performance Comparison (Untouched Chronological Test Split)")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylim(0, max(max(vit_vals), max(cnn_vals), max(base_vals)) + 15)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_sample_predictions(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    vit_probs: np.ndarray,
    cnn_probs: np.ndarray,
    csv_path: Path,
    grid_path: Path,
) -> pd.DataFrame:
    """Select representative test samples across all 4 stocks and export predictions."""
    selected_indices: list[int] = []
    for stock in STOCKS:
        stock_idxs = np.where(test_df["stock"].to_numpy() == stock)[0]
        if len(stock_idxs) >= 2:
            selected_indices.extend([int(stock_idxs[0]), int(stock_idxs[len(stock_idxs) // 2])])
        elif len(stock_idxs) == 1:
            selected_indices.append(int(stock_idxs[0]))

    rows: list[dict[str, object]] = []
    for idx in selected_indices:
        row = test_df.iloc[idx]
        v_p = vit_probs[idx]
        c_p = cnn_probs[idx]
        v_pred = ID_TO_CLASS[int(np.argmax(v_p))]
        c_pred = ID_TO_CLASS[int(np.argmax(c_p))]
        actual = ID_TO_CLASS[int(y_true[idx])]

        rows.append(
            {
                "sample_id": str(row["sample_id"]),
                "stock": str(row["stock"]),
                "image_path": str(row["image_path"]),
                "window_start_timestamp": str(row["window_start_timestamp"]),
                "window_end_timestamp": str(row["window_end_timestamp"]),
                "target_timestamp": str(row["target_timestamp"]),
                "actual_label": actual,
                "vit_predicted_label": v_pred,
                "vit_prob_UP": float(v_p[CLASS_TO_ID["UP"]]),
                "vit_prob_DOWN": float(v_p[CLASS_TO_ID["DOWN"]]),
                "vit_prob_NEUTRAL": float(v_p[CLASS_TO_ID["NEUTRAL"]]),
                "cnn_predicted_label": c_pred,
                "cnn_prob_UP": float(c_p[CLASS_TO_ID["UP"]]),
                "cnn_prob_DOWN": float(c_p[CLASS_TO_ID["DOWN"]]),
                "cnn_prob_NEUTRAL": float(c_p[CLASS_TO_ID["NEUTRAL"]]),
            }
        )

    sample_df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(csv_path, index=False)

    # Render visual sample inspection grid
    n_samples = len(sample_df)
    cols = 4
    rows_grid = max(1, (n_samples + cols - 1) // cols)
    fig, axes = plt.subplots(rows_grid, cols, figsize=(15, 4.4 * rows_grid), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= n_samples:
            ax.axis("off")
            continue
        item = sample_df.iloc[ax_idx]
        img = Image.open(PROJECT_ROOT / item["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        title_str = (
            f"{item['stock']} | Actual: {item['actual_label']}\n"
            f"ViT: {item['vit_predicted_label']} "
            f"(U:{item['vit_prob_UP']:.2f} D:{item['vit_prob_DOWN']:.2f} N:{item['vit_prob_NEUTRAL']:.2f})\n"
            f"CNN: {item['cnn_predicted_label']} "
            f"(U:{item['cnn_prob_UP']:.2f} D:{item['cnn_prob_DOWN']:.2f} N:{item['cnn_prob_NEUTRAL']:.2f})"
        )
        ax.set_title(title_str, fontsize=8.5)

    fig.suptitle(
        "Sample Test Candlestick Predictions (Softmax Probabilities — Not Guaranteed Confidence)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(grid_path, bbox_inches="tight")
    plt.close(fig)

    return sample_df


def main() -> int:
    """Evaluate ViT, CNN, and majority baseline on the untouched test split."""
    device = get_device(prefer_mps=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_MATRICES_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    full_df = load_dataset_index()
    train_df = full_df[full_df["split"] == TRAIN_SPLIT].reset_index(drop=True)
    val_df = full_df[full_df["split"] == VAL_SPLIT].reset_index(drop=True)
    test_df = full_df[full_df["split"] == TEST_SPLIT].reset_index(drop=True)

    test_dataset = CandlestickDataset(test_df, return_metadata=True)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    vit_model, vit_ckpt = load_saved_model(VIT_CHECKPOINT_PATH, device=device)
    cnn_model, cnn_ckpt = load_saved_model(CNN_CHECKPOINT_PATH, device=device)

    y_true, vit_preds, vit_probs = predict_on_test_loader(vit_model, test_loader, device)
    y_true_cnn, cnn_preds, cnn_probs = predict_on_test_loader(cnn_model, test_loader, device)
    if not np.array_equal(y_true, y_true_cnn):
        raise RuntimeError("Test ground-truth alignment mismatch between ViT and CNN.")

    stocks_arr = test_df["stock"].to_numpy()
    vit_metrics = compute_classification_metrics(y_true, vit_preds, stocks_arr=stocks_arr)
    cnn_metrics = compute_classification_metrics(y_true, cnn_preds, stocks_arr=stocks_arr)

    # Majority-class baseline determined strictly from the training split.
    train_majority_class = str(train_df["target_class"].value_counts().idxmax())
    train_majority_id = CLASS_TO_ID[train_majority_class]
    baseline_preds = np.full_like(y_true, fill_value=train_majority_id)
    baseline_metrics = compute_classification_metrics(y_true, baseline_preds, stocks_arr=stocks_arr)

    # Save confusion matrices
    vit_cm_path = CONFUSION_MATRICES_DIR / "vit_confusion_matrix.png"
    cnn_cm_path = CONFUSION_MATRICES_DIR / "cnn_confusion_matrix.png"
    plot_confusion_matrix(
        np.array(vit_metrics["confusion_matrix"]),
        f"Custom ViT — Test Confusion Matrix (Acc={vit_metrics['accuracy']:.2%})",
        vit_cm_path,
    )
    plot_confusion_matrix(
        np.array(cnn_metrics["confusion_matrix"]),
        f"Custom CNN — Test Confusion Matrix (Acc={cnn_metrics['accuracy']:.2%})",
        cnn_cm_path,
    )

    # Plot training history curves if CSVs exist
    vit_hist_path = TRAINING_HISTORY_DIR / "vit_history.csv"
    cnn_hist_path = TRAINING_HISTORY_DIR / "cnn_history.csv"
    loss_curve_path = None
    acc_curve_path = None
    if vit_hist_path.exists() and cnn_hist_path.exists():
        vit_hist = pd.read_csv(vit_hist_path)
        cnn_hist = pd.read_csv(cnn_hist_path)
        l_path, a_path = plot_training_curves(vit_hist, cnn_hist, TRAINING_HISTORY_DIR)
        loss_curve_path = str(l_path)
        acc_curve_path = str(a_path)

    # Save model comparison chart
    plot_model_comparison(vit_metrics, cnn_metrics, baseline_metrics, MODEL_COMPARISON_PATH)

    # Test individual sample predictions across all 4 stocks
    sample_df = generate_sample_predictions(
        test_df=test_df,
        y_true=y_true,
        vit_probs=vit_probs,
        cnn_probs=cnn_probs,
        csv_path=SAMPLE_PREDICTIONS_CSV_PATH,
        grid_path=SAMPLE_PREDICTIONS_GRID_PATH,
    )

    # Persist structured metrics.json
    metrics_payload = {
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
        "vit": {
            "checkpoint": {
                "best_epoch": int(vit_ckpt["best_epoch"]),
                "best_val_loss": float(vit_ckpt["best_val_loss"]),
                "best_val_accuracy": float(vit_ckpt["best_val_accuracy"]),
                "model_config": vit_ckpt["model_config"],
            },
            "test_metrics": vit_metrics,
        },
        "cnn": {
            "checkpoint": {
                "best_epoch": int(cnn_ckpt["best_epoch"]),
                "best_val_loss": float(cnn_ckpt["best_val_loss"]),
                "best_val_accuracy": float(cnn_ckpt["best_val_accuracy"]),
                "model_config": cnn_ckpt["model_config"],
            },
            "test_metrics": cnn_metrics,
        },
        "artifacts": {
            "vit_confusion_matrix": str(vit_cm_path),
            "cnn_confusion_matrix": str(cnn_cm_path),
            "loss_curves": loss_curve_path,
            "accuracy_curves": acc_curve_path,
            "model_comparison": str(MODEL_COMPARISON_PATH),
            "sample_predictions_csv": str(SAMPLE_PREDICTIONS_CSV_PATH),
            "sample_predictions_grid": str(SAMPLE_PREDICTIONS_GRID_PATH),
        },
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n" + "=" * 78)
    print("PHASE 4: UNTOUCHED TEST SET EVALUATION REPORT")
    print("=" * 78)
    print(f"Evaluation device     : {device}")
    print(f"Test samples          : {len(test_df)}")
    print(f"Majority baseline     : {train_majority_class} -> Acc={baseline_metrics['accuracy']:.4f}, MacroF1={baseline_metrics['macro_f1']:.4f}")
    print(
        f"Custom ViT (ep {vit_ckpt['best_epoch']:02d})   : "
        f"Acc={vit_metrics['accuracy']:.4f}, BalAcc={vit_metrics['balanced_accuracy']:.4f}, "
        f"Prec={vit_metrics['macro_precision']:.4f}, Rec={vit_metrics['macro_recall']:.4f}, "
        f"MacroF1={vit_metrics['macro_f1']:.4f}"
    )
    print(
        f"Custom CNN (ep {cnn_ckpt['best_epoch']:02d})   : "
        f"Acc={cnn_metrics['accuracy']:.4f}, BalAcc={cnn_metrics['balanced_accuracy']:.4f}, "
        f"Prec={cnn_metrics['macro_precision']:.4f}, Rec={cnn_metrics['macro_recall']:.4f}, "
        f"MacroF1={cnn_metrics['macro_f1']:.4f}"
    )

    print("\n--- Custom ViT Classification Report ---")
    print(vit_metrics["classification_report_text"])

    print("--- Custom CNN Classification Report ---")
    print(cnn_metrics["classification_report_text"])

    print("--- Sample Individual Test Predictions (Softmax Probabilities Only) ---")
    for _, r in sample_df.iterrows():
        print(
            f"{r['sample_id']} | {r['target_timestamp']} | Actual={r['actual_label']:<7} | "
            f"ViT={r['vit_predicted_label']:<7} (U={r['vit_prob_UP']:.3f}, D={r['vit_prob_DOWN']:.3f}, N={r['vit_prob_NEUTRAL']:.3f}) | "
            f"CNN={r['cnn_predicted_label']:<7} (U={r['cnn_prob_UP']:.3f}, D={r['cnn_prob_DOWN']:.3f}, N={r['cnn_prob_NEUTRAL']:.3f})"
        )
    print(
        "\nDisclaimer: Softmax probabilities reflect normalized model logits on historical "
        "5-minute candlestick patterns and do not guarantee future prediction accuracy or trading profit."
    )
    print(f"Saved metrics JSON    : {METRICS_JSON_PATH}")
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
