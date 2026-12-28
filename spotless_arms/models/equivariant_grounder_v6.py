"""Spotless-Arms v6 Grounder: Equivariant Visual Backbone + Query-Conditioned Spatial Position Bias.

Why v6 R1 (`SpatialCrossAttnDualGrounder`) had 17/25 (68%) wrong-quadrant distractor failures:
  - A strictly translation-equivariant conv + cross-attention network has zero signal for
    prompt phrases like "top left", "middle right", "bottom center"!

Fix (Hypothesis #2):
  - Visual dual-branch encoder (max-salience + avg context, padding_mode="replicate") stays
    100% translation-equivariant.
  - A lightweight text-conditioned spatial position bias head projects the pooled prompt
    embedding into weights over a normalized 2D Fourier/linear basis [x, y, x^2, y^2, sin/cos(pi*x,y)]
    and adds it ONLY as a smooth soft bias to the final grounding logits (plus optional FiLM
    gating scale so prompts WITHOUT position words can emit ~0 bias!).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from spotless_arms.models.equivariant_grounder_v4 import SpatialCrossAttnDualGrounder


def _build_pos_basis(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Return [8, H, W] smooth normalized coordinate basis centered in [-1, 1]."""
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    basis = torch.stack(
        [
            xx,
            yy,
            xx * xx,
            yy * yy,
            torch.sin(math.pi * xx),
            torch.cos(math.pi * xx),
            torch.sin(math.pi * yy),
            torch.cos(math.pi * yy),
        ],
        dim=0,
    )
    return basis  # [8, H, W]


class SpatialCrossAttnPosBiasGrounder(SpatialCrossAttnDualGrounder):
    """Equivariant visual cross-attention + text-conditioned smooth 2D position bias on logits."""

    def __init__(
        self,
        d_model: int = 2048,
        ch: int = 64,
        embed_dim: int = 128,
        num_heads: int = 4,
        padding_mode: str = "replicate",
    ) -> None:
        super().__init__(d_model=d_model, ch=ch, embed_dim=embed_dim, num_heads=num_heads, padding_mode=padding_mode)
        self.pos_head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 8),
        )
        # Initialize small so model starts purely visually equivariant and learns pos bias from prompts
        nn.init.zeros_(self.pos_head[-1].weight)
        nn.init.zeros_(self.pos_head[-1].bias)
        self.pos_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self._basis_cache: Dict[tuple, torch.Tensor] = {}

    def _get_basis(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, device)
        b = self._basis_cache.get(key)
        if b is None:
            b = _build_pos_basis(h, w, device)
            self._basis_cache[key] = b
        return b

    def forward_dict(
        self,
        salience_map: torch.Tensor,
        avg_rgb: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out = super().forward_dict(salience_map, avg_rgb, prompt_tokens, prompt_mask)
        if prompt_tokens.ndim == 2:
            prompt_tokens = prompt_tokens.unsqueeze(1)
        dt = self.pos_head[0].weight.dtype
        if prompt_mask is not None:
            w_mask = prompt_mask.float().unsqueeze(-1)
            p_pool = (prompt_tokens.float() * w_mask).sum(dim=1) / w_mask.sum(dim=1).clamp(min=1e-6)
        else:
            p_pool = prompt_tokens.float().mean(dim=1)

        coeffs = self.pos_head(p_pool.to(dt)).float()  # [B, 8]
        b, h, w = out["logits"].shape
        basis = self._get_basis(h, w, out["logits"].device)  # [8, H, W]
        pos_bias = torch.einsum("bc,chw->bhw", coeffs, basis) * self.pos_scale.float().clamp(0.0, 10.0)

        logits = out["logits"] + pos_bias
        flat = logits.reshape(b, h * w)
        probs = F.softmax(flat, dim=-1).reshape(b, h, w)
        xs = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) / float(w)
        ys = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) / float(h)
        sx = (probs.sum(dim=1) * xs[None, :]).sum(dim=-1, keepdim=True)
        sy = (probs.sum(dim=2) * ys[None, :]).sum(dim=-1, keepdim=True)
        peak = flat.argmax(dim=-1)
        ax = ((peak % w).float() + 0.5) / float(w)
        ay = ((peak // w).float() + 0.5) / float(h)
        return {
            "logits": logits,
            "coords": torch.cat([sx, sy], dim=-1),
            "argmax_norm": torch.stack([ax, ay], dim=-1),
            "probs": probs,
            "pos_bias": pos_bias,
        }
