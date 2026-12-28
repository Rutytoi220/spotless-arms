"""Translation-equivariant dual-branch cross-attention grounder for Spotless-Arms.

Fixes the two exact bottlenecks found in the 05:51 CET overnight report:
  1. Removes global (x, y) CoordConv so Stage 1 stays strictly translation-equivariant
     and generalizes across unseen window offsets, sizes, and app layouts.
  2. Dual-branch feature pyramid:
       - Max-salience branch preserves 1-4 px targets at 100% color & contrast.
       - Avg/strided-conv branch preserves 10-40+ px button shapes & UI context.
       - Learned gating fuses both branches per spatial location.
  3. Spatial patch-level dot-product / cross-attention grounding heatmap matching
     text semantics (query q from h_verb) against every spatial key vector K(x, y).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class EquivariantDualBranchGrounder(nn.Module):
    """Translation-equivariant dual-branch visual encoder + cross-attention dot-product heatmap."""

    def __init__(self, d_model: int = 1024, ch: int = 64, embed_dim: int = 128) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)

        # Branch A: Max-salience (sharp 1-4 px targets)
        self.max_branch = nn.Sequential(
            nn.Conv2d(4, ch, kernel_size=3, padding=1),  # [delta_rgb(3), energy(1)]
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        # Branch B: Avg / strided context (10-40+ px buttons, shadows, gradients)
        self.ctx_branch = nn.Sequential(
            nn.Conv2d(3, ch, kernel_size=3, padding=1),  # [avg_rgb(3)]
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        # Learned spatial fusion gate
        self.fuse_gate = nn.Sequential(
            nn.Conv2d(ch * 2, ch, kernel_size=1),
            nn.Sigmoid(),
        )
        # Visual key projection (strictly translation-equivariant 1x1 conv!)
        self.vis_key = nn.Conv2d(ch, embed_dim, kernel_size=1)
        # Text query projection from VLM + SpotlessLatentAdapter h_verb
        self.text_query = nn.Sequential(
            nn.Linear(self.d_model, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Learnable logit scale (CLIP-style temperature)
        self.logit_scale = nn.Parameter(torch.tensor(2.3, dtype=torch.float32))

    def forward_dict(
        self,
        salience_map: torch.Tensor,
        avg_rgb: torch.Tensor,
        h_verb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute spatial dot-product grounding heatmap.

        Args:
            salience_map: [B, 4, H, W] (max-salience delta RGB + energy)
            avg_rgb:      [B, 3, H, W] (theme-centered avg RGB context)
            h_verb:       [B, d_model] or [B, 1, d_model]
        """
        if h_verb.ndim == 3:
            h_verb = h_verb[:, -1, :]
        dt = self.text_query[0].weight.dtype
        fa = self.max_branch(salience_map.to(dt))
        fb = self.ctx_branch(avg_rgb.to(dt))
        gate = self.fuse_gate(torch.cat([fa, fb], dim=1))
        fused = gate * fa + (1.0 - gate) * fb

        keys = F.normalize(self.vis_key(fused).float(), dim=1)  # [B, E, H, W]
        q = F.normalize(self.text_query(h_verb.to(dt)).float(), dim=-1)  # [B, E]
        scale = self.logit_scale.float().exp().clamp(1.0, 50.0)
        logits = (keys * q[:, :, None, None]).sum(dim=1) * scale  # [B, H, W]

        b, h, w = logits.shape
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
        }
