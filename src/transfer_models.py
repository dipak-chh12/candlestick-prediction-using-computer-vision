"""Phase 3: Pretrained Transfer Learning Vision Backbones.

Provides ImageNet-pretrained vision backbones (`resnet18`, `efficientnet_b0`,
and `vit_tiny`) adapted for 3-class candlestick direction prediction
(DOWN=0, NEUTRAL=1, UP=2) with configurable dropout heads.
"""

from __future__ import annotations

from dataclasses import dataclass

import timm
import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

SUPPORTED_TRANSFER_ARCHS = ("resnet18", "efficientnet_b0", "vit_tiny")


@dataclass(frozen=True)
class TransferModelConfig:
    """Configuration for a pretrained transfer-learning vision classifier."""

    arch: str = "resnet18"
    num_classes: int = NUM_CLASSES
    dropout: float = 0.3
    pretrained: bool = True
    freeze_early: bool = True


def build_transfer_model(config: TransferModelConfig) -> nn.Module:
    """Construct a pretrained torchvision or timm backbone with a 3-class head."""
    arch = config.arch.lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if config.pretrained else None
        model = models.resnet18(weights=weights)
        if config.freeze_early:
            for name, param in model.named_parameters():
                if not any(k in name for k in ("layer3", "layer4", "fc")):
                    param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=config.dropout),
            nn.Linear(in_features, config.num_classes),
        )
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if config.pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=config.dropout),
            nn.Linear(in_features, config.num_classes),
        )
        return model

    if arch == "vit_tiny":
        model = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=config.pretrained,
            num_classes=config.num_classes,
            drop_rate=config.dropout,
        )
        if config.freeze_early:
            for name, param in model.named_parameters():
                # Keep upper transformer blocks (6..11), norm, and head trainable
                if not any(
                    name.startswith(prefix)
                    for prefix in ("blocks.6.", "blocks.7.", "blocks.8.", "blocks.9.", "blocks.10.", "blocks.11.", "norm.", "head.")
                ):
                    param.requires_grad = False
        return model

    raise ValueError(
        f"Unsupported transfer architecture '{config.arch}'. "
        f"Choose from: {SUPPORTED_TRANSFER_ARCHS}"
    )
