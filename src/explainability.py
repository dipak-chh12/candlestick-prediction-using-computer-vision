"""Visual Explainability (Grad-CAM / Saliency) & Candlestick Pattern Context.

Generates 224x224 Grad-CAM overlays for ResNet18 and CandlestickCNN (and smooth
patch/input gradient saliency overlays for Vision Transformers) so users can
inspect which regions of the candlestick chart drive each prediction, plus a
lightweight detector for classical single/multi-candle formations.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_target_conv_layer(model: nn.Module, model_type: str) -> nn.Module | None:
    """Return the last spatial convolutional layer for Grad-CAM when available."""
    if model_type == "resnet18" and hasattr(model, "layer4"):
        return model.layer4[-1]
    if model_type == "efficientnet_b0" and hasattr(model, "features"):
        return model.features[-1]
    if model_type == "cnn" and hasattr(model, "features"):
        return model.features[-1]
    return None


def compute_attention_heatmap(
    model: nn.Module,
    model_type: str,
    input_tensor: torch.Tensor,
    target_class_idx: int,
    height: int = 224,
    width: int = 224,
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM (CNN/ResNet) or gradient saliency map."""
    target_layer = _resolve_target_conv_layer(model, model_type)

    model.eval()
    x = input_tensor.detach().clone().requires_grad_(target_layer is None)

    if target_layer is not None:
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_mod, _inp, out):
            activations.append(out.detach())

        def bwd_hook(_mod, _grad_in, grad_out):
            gradients.append(grad_out[0].detach())

        h_fwd = target_layer.register_forward_hook(fwd_hook)
        h_bwd = target_layer.register_full_backward_hook(bwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            logits = model(x)
            score = logits[0, target_class_idx]
            score.backward()
        finally:
            h_fwd.remove()
            h_bwd.remove()

        act = activations[0][0]  # (C, H', W')
        grad = gradients[0][0]  # (C, H', W')
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = (weights * act).sum(dim=0)
        cam = F.relu(cam).cpu().numpy()
    else:
        # Smooth input-gradient saliency for ViT architectures
        model.zero_grad(set_to_none=True)
        logits = model(x)
        score = logits[0, target_class_idx]
        score.backward()
        grad_in = x.grad[0].detach().abs().max(dim=0)[0].cpu().numpy()
        cam = cv2.GaussianBlur(grad_in, (15, 15), sigmaX=4.0)

    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max > cam_min + 1e-8:
        cam_norm = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam, dtype=np.float32)

    return cv2.resize(cam_norm.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)


def blend_attention_heatmap(
    base_rgb: np.ndarray,
    cam_resized: np.ndarray,
    alpha: float = 0.45,
    adaptive_light: bool = False,
) -> np.ndarray:
    """Blend a [0, 1] attention map onto an RGB image."""
    cam_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    base_f = base_rgb.astype(np.float32)

    if adaptive_light:
        # Preserve crisp white chart background where focus is near zero; intensify warm hotspots.
        weight = (alpha * np.clip(cam_resized, 0.08, 1.0))[..., None]
        blended = base_f * (1.0 - weight) + heatmap_rgb * weight
        return np.uint8(np.clip(blended, 0, 255))

    return cv2.addWeighted(base_rgb.astype(np.uint8), 1.0 - alpha, heatmap_rgb.astype(np.uint8), alpha, 0)


def compute_attention_overlay(
    model: nn.Module,
    model_type: str,
    input_tensor: torch.Tensor,
    chart_rgb: np.ndarray,
    target_class_idx: int,
    alpha: float = 0.45,
) -> np.ndarray:
    """Compute a 224x224 RGB Grad-CAM (CNN/ResNet) or gradient saliency (ViT) overlay."""
    h, w = chart_rgb.shape[:2]
    cam_resized = compute_attention_heatmap(
        model=model,
        model_type=model_type,
        input_tensor=input_tensor,
        target_class_idx=target_class_idx,
        height=h,
        width=w,
    )
    return blend_attention_heatmap(chart_rgb, cam_resized, alpha=alpha, adaptive_light=False)


def detect_recent_patterns(window_df: pd.DataFrame) -> list[str]:
    """Identify classical candlestick patterns in the latest 2 closed bars."""
    if len(window_df) < 2:
        return []

    prev_row = window_df.iloc[-2]
    last_row = window_df.iloc[-1]

    o1, h1, l1, c1 = float(prev_row["Open"]), float(prev_row["High"]), float(prev_row["Low"]), float(prev_row["Close"])
    o2, h2, l2, c2 = float(last_row["Open"]), float(last_row["High"]), float(last_row["Low"]), float(last_row["Close"])

    rng2 = max(h2 - l2, 1e-8)
    body2 = abs(c2 - o2)
    upper_wick2 = h2 - max(o2, c2)
    lower_wick2 = min(o2, c2) - l2
    body1 = abs(c1 - o1)

    patterns: list[str] = []

    if body2 / rng2 <= 0.12:
        patterns.append("Doji (Indecision)")
    elif body2 / rng2 >= 0.72:
        patterns.append("Bullish Marubozu" if c2 > o2 else "Bearish Marubozu")

    if lower_wick2 >= 2.0 * max(body2, 1e-6) and upper_wick2 <= 0.35 * rng2:
        patterns.append("Hammer / Pin Bar")
    elif upper_wick2 >= 2.0 * max(body2, 1e-6) and lower_wick2 <= 0.35 * rng2:
        patterns.append("Shooting Star")

    # 2-bar engulfing check
    if c1 < o1 and c2 > o2 and o2 <= c1 and c2 >= o1 and body2 > body1:
        patterns.append("Bullish Engulfing")
    elif c1 > o1 and c2 < o2 and o2 >= c1 and c2 <= o1 and body2 > body1:
        patterns.append("Bearish Engulfing")

    return patterns or ["No Classic Reversal Pattern"]
