"""Grad-CAM with raw (ReLU-only) heatmaps, so region shares are not distorted by rescaling."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.config import IMG_SIZE


def grad_cam(model: nn.Module, layer: nn.Module, x: torch.Tensor, target: torch.Tensor | None = None):
    """Return (heatmaps N x H x W upsampled to the input size, logits). Default target: predicted class."""
    store = {}

    def hook(_module, _inputs, output):
        store["act"] = output

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(x.clone().requires_grad_(True))
            if target is None:
                target = logits.argmax(1)
            score = logits.gather(1, target[:, None]).sum()
            grad = torch.autograd.grad(score, store["act"])[0]
    finally:
        handle.remove()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    return cam[:, 0].detach(), logits.detach()


def region_shares(cam: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Share of heat per region (N x 3: content, header, artifact). NaN where the heatmap is empty."""
    total = cam.sum(dim=(1, 2))
    mass = (cam[:, None] * masks).sum(dim=(2, 3))
    return torch.where(total[:, None] > 0, mass / total[:, None], torch.nan)
