"""Grad-CAM for 1-D convolutional SER models.

Produces a saliency map of shape (T',) where T' is the temporal resolution of
the last conv block. The map is up-sampled back to the input length so the
user can overlay it on the spectrogram / MFCC.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM1D:
    """Grad-CAM on a user-chosen 1-D convolutional layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients:   torch.Tensor | None = None
        self._hooks = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _m, _in, out):
        self.activations = out.detach()

    def _save_gradient(self, _m, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """Generate Grad-CAM for a single-example input (1, C, T)."""
        self.model.eval()
        x = x.requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # activations / gradients: (1, C', T')
        grads = self.gradients[0]        # (C', T')
        acts  = self.activations[0]      # (C', T')
        weights = grads.mean(dim=1)      # (C',)
        cam = torch.einsum("c,ct->t", weights, acts)
        cam = F.relu(cam)                # non-negative
        if cam.max() > 0:
            cam = cam / (cam.max() + 1e-8)
        cam_np = cam.cpu().numpy()

        # up-sample to input length T
        T = x.shape[-1]
        if cam_np.shape[0] != T:
            cam_np = np.interp(
                np.linspace(0, len(cam_np) - 1, T),
                np.arange(len(cam_np)),
                cam_np,
            )
        return cam_np

    def close(self):
        for h in self._hooks:
            h.remove()


def overlay_cam_on_features(
    feat: np.ndarray,       # (C, T)
    cam: np.ndarray,        # (T,)
    out_path: Path,
    title: str = "",
    class_name: str | None = None,
) -> None:
    """Two-panel plot: raw features on top, with CAM overlay on bottom."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    im0 = axes[0].imshow(feat, aspect="auto", origin="lower", cmap="viridis")
    axes[0].set_ylabel("feature index")
    axes[0].set_title(title or "MFCC + Δ + ΔΔ features")
    fig.colorbar(im0, ax=axes[0], pad=0.01)

    im1 = axes[1].imshow(feat, aspect="auto", origin="lower", cmap="gray", alpha=0.4)
    cam_2d = np.broadcast_to(cam, feat.shape)
    im2 = axes[1].imshow(cam_2d, aspect="auto", origin="lower",
                         cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[1].set_ylabel("feature index")
    axes[1].set_xlabel("time frame")
    subtitle = "Grad-CAM overlay"
    if class_name:
        subtitle += f" (predicted: {class_name})"
    axes[1].set_title(subtitle)
    fig.colorbar(im2, ax=axes[1], pad=0.01)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def get_last_conv(model: torch.nn.Module) -> torch.nn.Module:
    """Return the last Conv1d layer in the model (target layer for Grad-CAM)."""
    last = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv1d):
            last = m
    if last is None:
        raise ValueError("Model has no Conv1d layer for Grad-CAM.")
    return last
