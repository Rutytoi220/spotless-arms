"""Spotless-Arms v4 Equivariant Grounder + Adaptive Gaussian Dense Heatmap Loss.

Upgrades over v3 (`equivariant_grounder.py`):
  1. Optional `padding_mode="replicate"` (eliminates zero-pad border bias on shifted frames).
  2. Multi-head spatial patch-level text-image cross-attention (`SpatialCrossAttnDualGrounder`):
     token-level prompt embeddings attend over all visual patch keys so prompt words
     match spatial UI regions instead of collapsing into a single global layout vector.
  3. GUI-G2-inspired `compute_adaptive_gaussian_loss`:
     2D Gaussian target heatmap whose variance (sigma_x, sigma_y) scales smoothly with
     the target element's (w, h), plus an expectation-coverage loss term inside the target
     box so 2x2 px icons and 20-40 px buttons train cleanly together without losing precision.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from spotless_arms.models.spatial_head import wing_loss


class SpatialCrossAttnDualGrounder(nn.Module):
    """Translation-equivariant dual-branch encoder + multi-token spatial cross-attention."""

    def __init__(
        self,
        d_model: int = 2048,
        ch: int = 64,
        embed_dim: int = 128,
        num_heads: int = 4,
        padding_mode: str = "replicate",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.padding_mode = padding_mode

        # Branch A: Max-salience (sharp 1-4 px targets)
        self.max_branch = nn.Sequential(
            nn.Conv2d(4, ch, kernel_size=3, padding=1, padding_mode=padding_mode),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode=padding_mode),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        # Branch B: Avg context (10-40+ px buttons, shadows, gradients)
        self.ctx_branch = nn.Sequential(
            nn.Conv2d(3, ch, kernel_size=3, padding=1, padding_mode=padding_mode),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, padding_mode=padding_mode),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.fuse_gate = nn.Sequential(
            nn.Conv2d(ch * 2, ch, kernel_size=1),
            nn.Sigmoid(),
        )
        # Visual tokens (strictly 1x1 convs -> strictly translation-equivariant!)
        self.vis_key = nn.Conv2d(ch, embed_dim, kernel_size=1)
        self.vis_val = nn.Conv2d(ch, embed_dim, kernel_size=1)
        self.vis_norm = nn.GroupNorm(8, embed_dim)

        # Prompt sequence projection -> multi-token spatial cross-attention
        self.txt_proj = nn.Sequential(
            nn.Linear(self.d_model, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, 1, kernel_size=1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.3, dtype=torch.float32))

    def forward_dict(
        self,
        salience_map: torch.Tensor,
        avg_rgb: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute spatial heatmap via patch-level text-image cross-attention.

        Args:
            salience_map:  [B, 4, H, W]
            avg_rgb:       [B, 3, H, W]
            prompt_tokens: [B, T, d_model] or [B, d_model]
            prompt_mask:   optional [B, T] bool (True = valid token)
        """
        if prompt_tokens.ndim == 2:
            prompt_tokens = prompt_tokens.unsqueeze(1)
        dt = self.txt_proj[0].weight.dtype

        fa = self.max_branch(salience_map.to(dt))
        fb = self.ctx_branch(avg_rgb.to(dt))
        gate = self.fuse_gate(torch.cat([fa, fb], dim=1))
        fused = gate * fa + (1.0 - gate) * fb

        v_feat = self.vis_norm(self.vis_key(fused))  # [B, E, H, W]
        b, e, h, w = v_feat.shape
        v_seq = v_feat.flatten(2).transpose(1, 2)  # [B, H*W, E]
        t_seq = self.txt_proj(prompt_tokens.to(dt))  # [B, T, E]

        key_pad_mask = None
        if prompt_mask is not None:
            key_pad_mask = ~prompt_mask.bool()

        # Each visual patch queries the prompt tokens -> semantic alignment per location!
        attended, _ = self.cross_attn(
            query=v_seq,
            key=t_seq,
            value=t_seq,
            key_padding_mask=key_pad_mask,
            need_weights=False,
        )  # [B, H*W, E]
        att_map = attended.transpose(1, 2).reshape(b, e, h, w)

        # Fuse attended semantic map with pooled cosine similarity logits
        if prompt_mask is not None:
            w_mask = prompt_mask.float().unsqueeze(-1)
            q_pool = (t_seq.float() * w_mask).sum(dim=1) / w_mask.sum(dim=1).clamp(min=1e-6)
        else:
            q_pool = t_seq.float().mean(dim=1)
        q_norm = F.normalize(q_pool, dim=-1)
        k_norm = F.normalize(v_feat.float(), dim=1)
        scale = self.logit_scale.float().exp().clamp(1.0, 50.0)
        dot_logits = (k_norm * q_norm[:, :, None, None]).sum(dim=1) * scale  # [B, H, W]

        head_logits = self.out_proj(torch.cat([v_feat, att_map], dim=1)).squeeze(1).float()
        logits = dot_logits + head_logits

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


def compute_adaptive_gaussian_loss(
    out: Dict[str, torch.Tensor],
    gt_xy_norm: torch.Tensor,
    gt_wh_norm: torch.Tensor,
    min_sigma_px: float = 0.8,
    max_sigma_px: float = 6.0,
    coverage_weight: float = 0.5,
    wing_weight: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """GUI-G2-inspired adaptive 2D Gaussian heatmap + bbox coverage + Wing loss.

    - Variance scales proportionally to target element width/height (in heatmap grid cells),
      clamped to [min_sigma_px, max_sigma_px] so 2x2 px icons stay sharp while 20-40 px
      buttons receive smooth dense gradients across their whole surface.
    - Coverage loss encourages total probability mass inside the target bounding box.
    """
    logits = out["logits"]  # [B, H, W]
    b, h, w = logits.shape
    gt_x = gt_xy_norm[:, 0].float() * float(w)
    gt_y = gt_xy_norm[:, 1].float() * float(h)
    bw = (gt_wh_norm[:, 0].float() * float(w)).clamp(min=0.5)
    bh = (gt_wh_norm[:, 1].float() * float(h)).clamp(min=0.5)

    sig_x = (0.35 * bw).clamp(min=min_sigma_px, max=max_sigma_px)
    sig_y = (0.35 * bh).clamp(min=min_sigma_px, max=max_sigma_px)

    xs = torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5
    ys = torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5
    dx2 = ((xs[None, None, :] - gt_x[:, None, None]) / sig_x[:, None, None]) ** 2
    dy2 = ((ys[None, :, None] - gt_y[:, None, None]) / sig_y[:, None, None]) ** 2
    target = torch.exp(-0.5 * (dx2 + dy2))
    target = target / target.reshape(b, -1).sum(dim=-1).clamp(min=1e-8)[:, None, None]

    log_probs = F.log_softmax(logits.reshape(b, -1), dim=-1).reshape(b, h, w)
    l_ce = -(target * log_probs).reshape(b, -1).sum(dim=-1).mean()

    # Soft bbox coverage loss: maximize probability mass inside padded bbox
    probs = out["probs"].float()
    hx = (0.5 * bw).clamp(min=1.0)
    hy = (0.5 * bh).clamp(min=1.0)
    in_x = (xs[None, None, :] - gt_x[:, None, None]).abs() <= hx[:, None, None]
    in_y = (ys[None, :, None] - gt_y[:, None, None]).abs() <= hy[:, None, None]
    box_mask = (in_x & in_y).float()
    mass_in_box = (probs * box_mask).reshape(b, -1).sum(dim=-1).clamp(min=1e-6, max=1.0)
    l_cov = (-mass_in_box.log()).mean()

    l_wing = wing_loss(out["coords"].float(), gt_xy_norm.float(), omega=0.02, epsilon=0.002)
    loss = l_ce + coverage_weight * l_cov + wing_weight * l_wing
    return loss, {
        "loss_total": float(loss.detach().item()),
        "loss_ce": float(l_ce.detach().item()),
        "loss_cov": float(l_cov.detach().item()),
        "loss_wing": float(l_wing.detach().item()),
    }
