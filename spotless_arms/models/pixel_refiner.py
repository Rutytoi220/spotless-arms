"""FiLM-conditioned stride-1 PixelRefinerNet for exact 0-px Stage-3 GUI grounding.

Takes:
  1. A lossless native-resolution RGB crop ``[B, 3, H, W]`` (stride=1 everywhere, NO pooling!)
  2. Semantic target embedding ``h_verb`` ``[B, d_model]`` from the VLM + SpotlessLatentAdapter

Outputs a full-resolution 2D spatial probability heatmap over exact pixel coordinates
plus soft-argmax (x_norm, y_norm) in [0, 1] and normalized bbox uncertainty.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from spotless_arms.models.spatial_head import wing_loss


class FiLMConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=1)
        self.norm = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.conv(x))
        gb = self.film(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.gelu(h)


class PixelRefinerNet(nn.Module):
    """Lightweight (~180K param, <5 MB VRAM) stride-1 FiLM-conditioned 2D spatial refiner."""

    def __init__(self, d_model: int = 1024, channels: int = 48, cond_dim: int = 128) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.channels = int(channels)
        self.cond_dim = int(cond_dim)

        self.cond_proj = nn.Sequential(
            nn.Linear(self.d_model, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.GELU(),
        )
        # Stride=1 throughout -> preserves exact 1:1 physical pixel alignment!
        self.block1 = FiLMConvBlock(3, channels, self.cond_dim)
        self.block2 = FiLMConvBlock(channels, channels, self.cond_dim)
        self.block3 = FiLMConvBlock(channels, channels, self.cond_dim)
        self.heatmap_head = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.normal_(self.heatmap_head.weight, std=0.01)
        nn.init.zeros_(self.heatmap_head.bias)

    def forward_dict(self, rgb: torch.Tensor, h_verb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """rgb: ``[B, 3, H, W]`` in [0, 1]; h_verb: ``[B, d_model]`` or ``[B, 1, d_model]``."""
        if h_verb.ndim == 3:
            h_verb = h_verb[:, -1, :]
        dtype = self.cond_proj[0].weight.dtype
        cond = self.cond_proj(h_verb.to(dtype))
        x = rgb.to(dtype)
        x = self.block1(x, cond)
        x = self.block2(x, cond)
        x = self.block3(x, cond)
        logits = self.heatmap_head(x).squeeze(1).float()  # [B, H, W]

        b, h, w = logits.shape
        flat_logits = logits.reshape(b, h * w)
        probs = F.softmax(flat_logits, dim=-1).reshape(b, h, w)

        xs = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) / float(w)
        ys = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) / float(h)
        pred_x = (probs.sum(dim=1) * xs[None, :]).sum(dim=-1, keepdim=True)
        pred_y = (probs.sum(dim=2) * ys[None, :]).sum(dim=-1, keepdim=True)
        coords = torch.cat([pred_x, pred_y], dim=-1)

        # Peak argmax (discrete exact-pixel read)
        peak_idx = flat_logits.argmax(dim=-1)
        peak_y = (peak_idx // w).float() + 0.5
        peak_x = (peak_idx % w).float() + 0.5
        argmax_norm = torch.stack([peak_x / float(w), peak_y / float(h)], dim=-1)

        entropy = -(probs.reshape(b, -1) * (probs.reshape(b, -1) + 1e-8).log()).sum(dim=-1)
        return {
            "logits": logits,
            "probs": probs,
            "coords": coords,
            "argmax_norm": argmax_norm,
            "uncertainty": entropy,
        }


def compute_pixel_refiner_loss(
    out: Dict[str, torch.Tensor],
    gt_xy_norm: torch.Tensor,
    sigma_px: float = 1.2,
    ce_weight: float = 1.0,
    wing_weight: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits = out["logits"]  # [B, H, W]
    b, h, w = logits.shape
    gt_x = gt_xy_norm[:, 0].float() * float(w)
    gt_y = gt_xy_norm[:, 1].float() * float(h)

    xs = torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5
    ys = torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5
    dx2 = (xs[None, None, :] - gt_x[:, None, None]) ** 2
    dy2 = (ys[None, :, None] - gt_y[:, None, None]) ** 2
    target = torch.exp(-0.5 * (dx2 + dy2) / (sigma_px ** 2))
    target = target / target.reshape(b, -1).sum(dim=-1).clamp(min=1e-8)[:, None, None]

    log_probs = F.log_softmax(logits.reshape(b, -1), dim=-1).reshape(b, h, w)
    l_ce = -(target * log_probs).reshape(b, -1).sum(dim=-1).mean()
    l_wing = wing_loss(out["coords"].float(), gt_xy_norm.float(), omega=0.02, epsilon=0.002)
    total = ce_weight * l_ce + wing_weight * l_wing
    return total, {"ce": float(l_ce.detach().item()), "wing": float(l_wing.detach().item()), "total": float(total.detach().item())}
