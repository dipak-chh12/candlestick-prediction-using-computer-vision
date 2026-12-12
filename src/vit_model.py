"""Phase 3: Custom Lightweight Vision Transformer (ViT) from Scratch.

Implements all Vision Transformer components using PyTorch with random
initialization (no pretrained weights or external vision backbones):
1. Patch embedding (`PatchEmbedding`)
2. Learnable class token (`cls_token`)
3. Learnable positional embeddings (`pos_embedding`)
4. Multi-head self-attention (`MultiHeadSelfAttention`)
5. Transformer encoder blocks (`TransformerEncoderBlock`)
6. MLP feed-forward layers (`FeedForwardMLP`)
7. Layer normalization (`nn.LayerNorm`)
8. Three-class classification head (`head`)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import DEFAULT_VIT_CONFIG, ViTConfig


class PatchEmbedding(nn.Module):
    """Split (B, C, H, W) images into non-overlapping patches and project to D."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, 224, 224) -> (B, embed_dim, 14, 14) -> (B, 196, embed_dim)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Custom Multi-Head Self-Attention module."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape

        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs, v)  # (B, num_heads, seq_len, head_dim)
        context = context.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)

        out = self.out_proj(context)
        out = self.out_dropout(out)
        return out


class FeedForwardMLP(nn.Module):
    """Position-wise two-layer MLP with GELU activation and dropout."""

    def __init__(
        self,
        embed_dim: int = 128,
        mlp_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """Pre-LayerNorm Transformer encoder block with residual connections."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        mlp_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = FeedForwardMLP(
            embed_dim=embed_dim,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CandlestickViT(nn.Module):
    """Custom lightweight Vision Transformer for 3-class candlestick prediction."""

    def __init__(self, config: ViTConfig = DEFAULT_VIT_CONFIG) -> None:
        super().__init__()
        self.config = config

        self.patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        # Learnable [CLS] token and positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, config.embed_dim))
        self.pos_dropout = nn.Dropout(config.dropout)

        # Stack of Transformer encoder blocks
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_dim=config.mlp_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.num_blocks)
            ]
        )

        # Final LayerNorm and 3-class linear classification head
        self.norm = nn.LayerNorm(config.embed_dim)
        self.head = nn.Linear(config.embed_dim, config.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize all parameters randomly from scratch (no pretrained weights)."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        tokens = self.patch_embed(x)  # (B, 196, 128)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, 128)
        x = torch.cat((cls_tokens, tokens), dim=1)  # (B, 197, 128)
        x = x + self.pos_embedding
        x = self.pos_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        cls_repr = x[:, 0]  # (B, 128)
        logits = self.head(cls_repr)  # (B, 3)
        return logits


def build_vit_model(config: ViTConfig = DEFAULT_VIT_CONFIG) -> CandlestickViT:
    """Factory helper to construct a randomly initialized CandlestickViT."""
    return CandlestickViT(config=config)
