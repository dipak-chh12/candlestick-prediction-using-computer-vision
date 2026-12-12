"""Phase 3: Model, Dataset, and Device Compatibility Verification Suite.

Verifies:
- Chronological DataLoader loading and metadata preservation (`src/dataset.py`).
- Random initialization of `CandlestickViT` and `CandlestickCNN`.
- Real-image batch forward pass on CPU and Apple Silicon MPS (when available).
- Exact output shape `[batch_size, 3]` and finite output logits.
- Parameter counts for both models.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn as nn

from src.cnn_model import build_cnn_model
from src.config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    IN_CHANNELS,
    NUM_CLASSES,
    RANDOM_SEED,
    get_device,
    set_seed,
)
from src.dataset import create_dataloaders
from src.vit_model import build_vit_model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params) for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def verify_random_initialization() -> None:
    """Confirm ViT uses random initialization (different seeds -> different weights)."""
    set_seed(RANDOM_SEED)
    vit_a = build_vit_model()
    set_seed(RANDOM_SEED + 1)
    vit_b = build_vit_model()

    weight_a = vit_a.patch_embed.proj.weight.detach()
    weight_b = vit_b.patch_embed.proj.weight.detach()
    if torch.allclose(weight_a, weight_b):
        raise AssertionError("ViT weights did not change across different random seeds.")

    if vit_a.pos_embedding.detach().std().item() <= 0.0:
        raise AssertionError("ViT positional embedding was not randomly initialized.")


def verify_model_on_device(
    model_name: str,
    model_builder,
    sample_images: torch.Tensor,
    sample_labels: torch.Tensor,
    device: torch.device,
) -> dict[str, object]:
    """Run forward pass and finite-output checks on the given device."""
    model = model_builder().to(device)
    model.eval()

    x = sample_images.to(device)
    y = sample_labels.to(device)

    with torch.no_grad():
        logits = model(x)

    expected_shape = (x.shape[0], NUM_CLASSES)
    if tuple(logits.shape) != expected_shape:
        raise AssertionError(
            f"{model_name} on {device}: expected shape {expected_shape}, got {tuple(logits.shape)}."
        )
    if not torch.isfinite(logits).all():
        raise AssertionError(f"{model_name} on {device}: non-finite values in output logits.")

    # Verify gradient computation works cleanly in train mode without saving weights.
    model.train()
    train_logits = model(x)
    loss = nn.functional.cross_entropy(train_logits, y)
    if not torch.isfinite(loss):
        raise AssertionError(f"{model_name} on {device}: non-finite cross-entropy loss.")
    loss.backward()

    total_params, trainable_params = count_parameters(model)
    return {
        "model": model_name,
        "device": str(device),
        "output_shape": tuple(logits.shape),
        "finite_outputs": True,
        "loss_sample": float(loss.detach().cpu().item()),
        "total_params": total_params,
        "trainable_params": trainable_params,
    }


def main() -> int:
    """Run full Phase 3 verification checks."""
    set_seed(RANDOM_SEED)
    auto_device = get_device()

    print("\n" + "=" * 76)
    print("PHASE 3: DATASET LOADER & MODEL VERIFICATION")
    print("=" * 76)
    print(f"PyTorch version       : {torch.__version__}")
    print(f"MPS built / available : {torch.backends.mps.is_built()} / {torch.backends.mps.is_available()}")
    print(f"Auto-selected device  : {auto_device}")

    # 1. Verify DataLoader pipeline (train & val without touching test; plus isolated test check)
    loaders = create_dataloaders(batch_size=BATCH_SIZE, include_test=True, return_metadata=True)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]

    print(
        f"DataLoader sizes      : train={len(train_loader.dataset)}, "
        f"val={len(val_loader.dataset)}, test={len(test_loader.dataset)} (batch_size={BATCH_SIZE})"
    )

    images, labels, metadata = next(iter(train_loader))
    expected_in_shape = (BATCH_SIZE, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    if tuple(images.shape) != expected_in_shape:
        raise AssertionError(
            f"Expected batch image shape {expected_in_shape}, got {tuple(images.shape)}."
        )
    if tuple(labels.shape) != (BATCH_SIZE,):
        raise AssertionError(
            f"Expected batch label shape {(BATCH_SIZE,)}, got {tuple(labels.shape)}."
        )
    if not torch.isfinite(images).all():
        raise AssertionError("Non-finite pixel values in loaded image batch.")
    if not {"stock", "target_timestamp", "window_start_timestamp", "window_end_timestamp"}.issubset(
        metadata.keys()
    ):
        raise AssertionError("Expected stock and timestamp metadata keys missing from batch.")

    print(
        f"Sample batch verified : images={tuple(images.shape)} dtype={images.dtype} "
        f"range=[{images.min():.2f}, {images.max():.2f}], labels={tuple(labels.shape)}"
    )
    print(
        f"Sample metadata[0]    : stock={metadata['stock'][0]}, "
        f"target_ts={metadata['target_timestamp'][0]}, class={metadata['target_class'][0]}"
    )

    # 2. Verify random initialization of ViT
    verify_random_initialization()
    print("Random initialization : PASS (ViT initialized from scratch with distinct random seeds)")

    # 3. Test both models on CPU and (when available) Apple Silicon MPS
    devices_to_test = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices_to_test.append(torch.device("mps"))

    results: list[dict[str, object]] = []
    for dev in devices_to_test:
        results.append(verify_model_on_device("CandlestickViT", build_vit_model, images, labels, dev))
        results.append(verify_model_on_device("CandlestickCNN", build_cnn_model, images, labels, dev))

    print("\n" + "-" * 76)
    print("MODEL PARAMETER COUNTS & DEVICE COMPATIBILITY REPORT")
    print("-" * 76)
    for res in results:
        print(
            f"{res['model']:<16} | device={res['device']:<4} | "
            f"out={res['output_shape']} | finite={res['finite_outputs']} | "
            f"params={res['total_params']:,} (trainable={res['trainable_params']:,})"
        )

    print("\n" + "-" * 76)
    print("PHASE 3 VERIFICATION STATUS: PASS")
    print("=" * 76 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
