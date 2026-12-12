"""Phase 3: Custom Lightweight CNN Baseline Model (Spatial-Preserving).

Implements a compact convolutional baseline for 224x224 RGB candlestick
classification into 3 classes (DOWN=0, NEUTRAL=1, UP=2) using Conv2d,
BatchNorm2d, ReLU, MaxPool2d, spatial-grid pooling (preserving left-to-right
time ordering and vertical price/RSI zones), Dropout, and an MLP head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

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

    def __init__(
        self,
        config: CNNConfig = DEFAULT_CNN_CONFIG,
        pool_grid: tuple[int, int] = (4, 4),
    ) -> None:
        super().__init__()
        self.config = config
        self.pool_grid = pool_grid

        layers: list[nn.Module] = []
        in_ch = config.in_channels
        for out_ch in config.conv_channels:
            layers.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        # Preserve 4x4 spatial quadrants (temporal left-to-right & price/RSI top-to-bottom)
        self.spatial_pool = nn.AdaptiveAvgPool2d(pool_grid)
        flat_dim = in_ch * pool_grid[0] * pool_grid[1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=config.dropout),
            nn.Linear(flat_dim, config.fc_dim),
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
        if x.device.type == "mps" and (
            x.shape[-2] % self.pool_grid[0] != 0 or x.shape[-1] % self.pool_grid[1] != 0
        ):
            # PyTorch MPS adaptive pooling requires input dims divisible by output_size
            x = F.adaptive_avg_pool2d(x.cpu(), self.pool_grid).to(x.device)
        else:
            x = self.spatial_pool(x)
        logits = self.classifier(x)
        return logits


def build_cnn_model(config: CNNConfig = DEFAULT_CNN_CONFIG) -> CandlestickCNN:
    """Factory helper to construct a randomly initialized CandlestickCNN."""
    return CandlestickCNN(config=config)
