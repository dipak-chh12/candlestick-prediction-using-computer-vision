"""Phase 3: Custom Lightweight CNN Baseline Model from Scratch.

Implements a compact convolutional baseline for 224x224 RGB candlestick
classification into 3 classes (DOWN=0, NEUTRAL=1, UP=2) using Conv2d,
BatchNorm2d, ReLU, MaxPool2d, Dropout, and a fully connected classification head.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import CNNConfig, DEFAULT_CNN_CONFIG


class ConvBlock(nn.Module):
    """Standard Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d building block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CandlestickCNN(nn.Module):
    """Lightweight custom CNN baseline trained from random initialization."""

    def __init__(self, config: CNNConfig = DEFAULT_CNN_CONFIG) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        in_ch = config.in_channels
        for out_ch in config.conv_channels:
            layers.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=config.dropout),
            nn.Linear(in_ch, config.fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=config.dropout),
            nn.Linear(config.fc_dim, config.num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize convolutional, normalization, and linear layers from scratch."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits


def build_cnn_model(config: CNNConfig = DEFAULT_CNN_CONFIG) -> CandlestickCNN:
    """Factory helper to construct a randomly initialized CandlestickCNN."""
    return CandlestickCNN(config=config)
