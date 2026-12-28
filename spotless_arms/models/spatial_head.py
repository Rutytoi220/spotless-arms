"""Spatial Heatmap MotorHead (factorized 1D logits + soft-argmax + sub-pixel residual + bbox)
and Wing loss for near-0 px GUI grounding.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def wing_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    omega: float = 0.015,
    epsilon: float = 0.002,
    reduction: str = "mean",
) -> torch.Tensor:
    """Wing loss giving steep gradients near 0-5 px (normalized space ~0.001-0.015)."""
    delta = (pred - target).abs()
    c = omega - omega * torch.log(torch.tensor(1.0 + omega / epsilon, device=pred.device, dtype=pred.dtype))
    small = omega * torch.log1p(delta / epsilon)
    large = delta - c
    loss = torch.where(delta < omega, small, large)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


class SpatialHeatmapMotorHead(nn.Module):
    """Factorized spatial logit heatmap + soft-argmax + sub-pixel residual + bbox (w, h) head.

    Avoids bimodal coordinate averaging between adjacent UI distractors while keeping
    exact continuous sub-pixel precision.
    """

    def __init__(
        self,
        hidden_size: int = 3584,
        bottleneck: int = 512,
        num_bins: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.num_bins = int(num_bins)
        self.dropout_p = float(dropout)

        self.trunk = nn.Sequential(
            nn.Linear(self.hidden_size, self.bottleneck),
            nn.GELU(),
            nn.LayerNorm(self.bottleneck),
        )
        self.x_logits = nn.Linear(self.bottleneck, self.num_bins)
        self.y_logits = nn.Linear(self.bottleneck, self.num_bins)
        self.subpixel_residual = nn.Linear(self.bottleneck, 2)
        self.bbox_head = nn.Linear(self.bottleneck, 2)  # normalized (w, h)
        self.action_head = nn.Linear(self.bottleneck, 4)  # move, lclick, rclick, done

        nn.init.normal_(self.subpixel_residual.weight, std=0.001)
        nn.init.zeros_(self.subpixel_residual.bias)
        nn.init.normal_(self.bbox_head.weight, std=0.01)
        nn.init.constant_(self.bbox_head.bias, -2.5)
        nn.init.normal_(self.action_head.weight, std=0.01)
        nn.init.zeros_(self.action_head.bias)

        centers = (torch.arange(self.num_bins, dtype=torch.float32) + 0.5) / float(self.num_bins)
        self.register_buffer("bin_centers", centers, persistent=False)

    def forward_dict(self, normed_h: torch.Tensor) -> Dict[str, torch.Tensor]:
        if normed_h.ndim == 3:
            normed_h = normed_h[:, -1, :]
        target_dtype = self.trunk[0].weight.dtype
        z = self.trunk(normed_h.to(target_dtype))
        if self.dropout_p > 0.0 and self.training:
            z = F.dropout(z, p=self.dropout_p, training=True)

        lx = self.x_logits(z).float()
        ly = self.y_logits(z).float()
        px = F.softmax(lx, dim=-1)
        py = F.softmax(ly, dim=-1)

        centers = self.bin_centers.to(device=px.device, dtype=torch.float32)
        x_coarse = (px * centers).sum(dim=-1, keepdim=True)
        y_coarse = (py * centers).sum(dim=-1, keepdim=True)

        # Residual clamped to +/- 1 bin width for crisp sub-pixel refinement
        bin_w = 1.0 / float(self.num_bins)
        resid = torch.tanh(self.subpixel_residual(z).float()) * bin_w
        x_norm = (x_coarse + resid[:, 0:1]).clamp(0.0, 1.0)
        y_norm = (y_coarse + resid[:, 1:2]).clamp(0.0, 1.0)

        bbox_wh = torch.sigmoid(self.bbox_head(z).float())
        action_logits = self.action_head(z).float()
        uncertainty = (-(px * (px + 1e-8).log()).sum(dim=-1) - (py * (py + 1e-8).log()).sum(dim=-1)) / 2.0

        return {
            "x_norm": x_norm,
            "y_norm": y_norm,
            "coords": torch.cat([x_norm, y_norm], dim=-1),
            "x_logits": lx,
            "y_logits": ly,
            "bbox_wh": bbox_wh,
            "action_logits": action_logits,
            "uncertainty": uncertainty,
            "motor_vec": torch.cat([x_norm, y_norm, action_logits], dim=-1),
        }

    def forward(self, normed_h: torch.Tensor) -> torch.Tensor:
        return self.forward_dict(normed_h)["motor_vec"]


def compute_spatial_loss(
    outputs: Dict[str, torch.Tensor],
    gt_xy: torch.Tensor,
    gt_wh: torch.Tensor | None = None,
    gt_actions: torch.Tensor | None = None,
    num_bins: int = 128,
    wing_weight: float = 10.0,
    ce_weight: float = 1.0,
    bbox_weight: float = 1.0,
    action_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combined soft-argmax Wing loss + 1D Gaussian-label CE + aux bbox loss + action BCE."""
    coords = outputs["coords"].float()
    gt_xy = gt_xy.float().clamp(0.0, 1.0)

    l_wing = wing_loss(coords, gt_xy, omega=0.015, epsilon=0.002)

    centers = (torch.arange(num_bins, device=gt_xy.device, dtype=torch.float32) + 0.5) / float(num_bins)
    sigma = max(1.0 / float(num_bins), 0.006)
    qx = torch.exp(-0.5 * ((centers[None, :] - gt_xy[:, 0:1]) / sigma) ** 2)
    qx = qx / qx.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    qy = torch.exp(-0.5 * ((centers[None, :] - gt_xy[:, 1:2]) / sigma) ** 2)
    qy = qy / qy.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    l_ce_x = -(qx * F.log_softmax(outputs["x_logits"].float(), dim=-1)).sum(dim=-1).mean()
    l_ce_y = -(qy * F.log_softmax(outputs["y_logits"].float(), dim=-1)).sum(dim=-1).mean()
    l_ce = 0.5 * (l_ce_x + l_ce_y)

    total = wing_weight * l_wing + ce_weight * l_ce
    parts: Dict[str, float] = {
        "wing": float(l_wing.detach().item()),
        "ce": float(l_ce.detach().item()),
    }

    if gt_wh is not None:
        l_bbox = F.smooth_l1_loss(outputs["bbox_wh"].float(), gt_wh.float().clamp(0.0, 1.0), beta=0.01)
        total = total + bbox_weight * l_bbox
        parts["bbox"] = float(l_bbox.detach().item())

    if gt_actions is not None:
        l_act = F.binary_cross_entropy_with_logits(outputs["action_logits"].float(), gt_actions.float())
        total = total + action_weight * l_act
        parts["action"] = float(l_act.detach().item())

    parts["total"] = float(total.detach().item())
    return total, parts
