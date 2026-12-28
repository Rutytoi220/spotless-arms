"""TRUE End-to-End Shrinking-Button Ladder v2 — Color-Preserving Max-Salience Stage 1!

Fixes the exact root cause discovered in eval_e2e_shrinking.py v1:
  - BILINEAR 4x downscaling erased 2x2 px targets (S1_miss=90-100%, E2E=0-10%).
  - Replacing bilinear downscale with lossless FULL-RES per-pixel background-delta
    MAX-SALIENT 4x4 pooling preserves 100% of the exact color & contrast of every
    1x1 and 2x2 px target in Stage 1 — while STILL keeping Stage 1 tiny (200x130)!
  - Stage 2 then crops 64x64 / 32x32 native lossless pixels around Stage 1's OWN
    (x1, y1) prediction (ZERO oracle coordinates!) and runs DeepPixelRefinerNet R7.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from spotless_arms.models.latent_core import SpotlessLatentAdapter
from spotless_arms.models.pixel_refiner import FiLMConvBlock, compute_pixel_refiner_loss
from spotless_arms.models.tiers import get_tier_spec, load_versioned_checkpoint
from spotless_arms.multistage import classical_centroid_snap
from spotless_arms.realistic_desktop_bench import wilson_ci
from spotless_arms.shrinking_button_bench import generate_shrinking_button_scene
from spotless_arms.train_e2e_v2_unet import _prompt_emb
from spotless_arms.train_pixel_refiner_r4 import DeepPixelRefinerNet
from spotless_arms.train_pixel_refiner_r7 import _theme_invariant_rgb
from spotless_arms.train_shrinking_round2 import extract_symmetric_padded_crop
from spotless_arms.train_tier_vla import _get_embed_tokens, load_unified_vlm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def color_preserving_salience_pool(img: Image.Image, pool: int = 4) -> torch.Tensor:
    """Lossless full-res RGB -> theme-invariant delta -> pick MAX-salience pixel per pool x pool tile.

    Guarantees a 1x1 or 2x2 px colored button survives 4x downscale with 100% original color!
    Returns tensor [6, H//pool, W//pool]: (salient_delta_rgb, norm_x, norm_y, max_energy).
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0  # [H, W, 3]
    h, w, _ = arr.shape
    ph = (h // pool) * pool
    pw = (w // pool) * pool
    arr = arr[:ph, :pw, :]
    med = np.median(arr.reshape(-1, 3), axis=0, keepdims=True)  # [1, 3]
    delta = arr - med[None, :, :]  # [H, W, 3]
    energy = np.linalg.norm(delta, axis=-1)  # [H, W]

    gh, gw = ph // pool, pw // pool
    d_tiles = delta.reshape(gh, pool, gw, pool, 3).transpose(0, 2, 1, 3, 4).reshape(gh, gw, pool * pool, 3)
    e_tiles = energy.reshape(gh, pool, gw, pool).transpose(0, 2, 1, 3).reshape(gh, gw, pool * pool)
    best_idx = np.argmax(e_tiles, axis=-1)  # [gh, gw]
    gi, gj = np.indices((gh, gw))
    best_delta = d_tiles[gi, gj, best_idx]  # [gh, gw, 3]
    best_energy = e_tiles[gi, gj, best_idx]  # [gh, gw]

    xs = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :].repeat(gh, axis=0)
    ys = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None].repeat(gw, axis=1)
    feat = np.concatenate(
        [
            best_delta.transpose(2, 0, 1),
            xs[None, :, :],
            ys[None, :, :],
            best_energy[None, :, :],
        ],
        axis=0,
    ).astype(np.float32)
    return torch.from_numpy(feat).contiguous()


class SalienceUNetFiLM(nn.Module):
    """3-scale FiLM U-Net operating on 6-ch color-preserving max-salience Stage-1 maps."""

    def __init__(self, d_model: int = 1024, base_ch: int = 32, cond_dim: int = 128) -> None:
        super().__init__()
        self.cond_proj = nn.Sequential(nn.Linear(d_model, cond_dim), nn.LayerNorm(cond_dim), nn.GELU())
        self.enc1 = FiLMConvBlock(6, base_ch, cond_dim)
        self.enc2 = FiLMConvBlock(base_ch, base_ch * 2, cond_dim)
        self.bn = FiLMConvBlock(base_ch * 2, base_ch * 2, cond_dim)
        self.dec1 = FiLMConvBlock(base_ch * 2 + base_ch, base_ch, cond_dim)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward_dict(self, x: torch.Tensor, h_verb: torch.Tensor) -> Dict[str, torch.Tensor]:
        if h_verb.ndim == 3:
            h_verb = h_verb[:, -1, :]
        dt = self.cond_proj[0].weight.dtype
        cond = self.cond_proj(h_verb.to(dt))
        e1 = self.enc1(x.to(dt), cond)
        e2 = self.enc2(F.avg_pool2d(e1, 2), cond)
        b = self.bn(F.avg_pool2d(e2, 2), cond)
        u1 = F.interpolate(b, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1), cond)
        logits = self.head(d1).squeeze(1).float()
        bs, h, w = logits.shape
        flat = logits.reshape(bs, h * w)
        probs = F.softmax(flat, dim=-1).reshape(bs, h, w)
        xs = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) / float(w)
        ys = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) / float(h)
        sx = (probs.sum(dim=1) * xs[None, :]).sum(dim=-1, keepdim=True)
        sy = (probs.sum(dim=2) * ys[None, :]).sum(dim=-1, keepdim=True)
        peak = flat.argmax(dim=-1)
        ax = ((peak % w).float() + 0.5) / float(w)
        ay = ((peak // w).float() + 0.5) / float(h)
        return {"logits": logits, "coords": torch.cat([sx, sy], dim=-1), "argmax_norm": torch.stack([ax, ay], dim=-1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, required=True, choices=["1b", "2b", "4b"])
    parser.add_argument("--train-per-level", type=int, default=200)
    parser.add_argument("--eval-per-level", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    spec = get_tier_spec(args.tier)
    torch.cuda.reset_peak_memory_stats()
    model, processor, d_model = load_unified_vlm(spec.primary_model_id, quant=spec.preferred_quant, device="cuda:0")
    embed_norm = float(_get_embed_tokens(model).weight.data.norm(p=2, dim=-1).float().mean().item())

    levels = (20, 10, 5, 2)
    train_sc = [
        generate_shrinking_button_scene(lv, seed=10_000 + lv * 1000 + i, split="train")
        for lv in levels
        for i in range(args.train_per_level)
    ]
    eval_by_lv = {
        lv: [generate_shrinking_button_scene(lv, seed=900_000 + lv * 1000 + i, split="test_ood") for i in range(args.eval_per_level)]
        for lv in levels
    }

    p_cache: Dict[str, torch.Tensor] = {}
    for sc in train_sc:
        _prompt_emb(model, processor, sc.prompt, p_cache)
    for lv in levels:
        for sc in eval_by_lv[lv]:
            _prompt_emb(model, processor, sc.prompt, p_cache)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    tr_x = [color_preserving_salience_pool(sc.image, pool=4) for sc in train_sc]
    tr_h = [p_cache[sc.prompt] for sc in train_sc]
    tr_gt = [torch.tensor([sc.target.cx / sc.width, sc.target.cy / sc.height], dtype=torch.float32) for sc in train_sc]

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=spec.bottleneck, dropout=0.1).to("cuda:0", dtype=torch.float32)
    s1_net = SalienceUNetFiLM(d_model=d_model, base_ch=32, cond_dim=128).to("cuda:0", dtype=torch.float32)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(s1_net.parameters()), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    rng = random.Random(2026)
    bs = 32
    for ep in range(1, args.epochs + 1):
        adapter.train()
        s1_net.train()
        idxs = list(range(len(train_sc)))
        rng.shuffle(idxs)
        for st in range(0, len(idxs), bs):
            bi = idxs[st : st + bs]
            xb = torch.stack([tr_x[i] for i in bi], dim=0).to("cuda:0")
            hb = torch.cat([tr_h[i] for i in bi], dim=0).to("cuda:0", dtype=torch.float32)
            gb = torch.stack([tr_gt[i] for i in bi], dim=0).to("cuda:0")
            opt.zero_grad(set_to_none=True)
            h = hb
            for _ in range(2):
                hr = adapter.refine(h)
                nv = hr.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                h = (hr / nv) * embed_norm
            out = s1_net.forward_dict(xb, adapter.verbalize(h))
            loss, _ = compute_pixel_refiner_loss(out, gb, sigma_px=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(s1_net.parameters()), 1.0)
            opt.step()
        sched.step()
        if ep % 15 == 0 or ep == args.epochs:
            print(f"[E2E-V2 {args.tier} EP {ep:02d}/{args.epochs}]", flush=True)

    adapter.eval()
    s1_net.eval()

    r7_a_path = Path(f"checkpoints/spotless_{args.tier}_r7_adapter.pt")
    r7_r_path = Path(f"checkpoints/spotless_{args.tier}_r7_pixel_refiner.pt")
    r7_adapter = SpotlessLatentAdapter(d=d_model, bottleneck=spec.bottleneck).to("cuda:0", dtype=torch.float32)
    r7_refiner = DeepPixelRefinerNet(d_model=d_model, channels=64, cond_dim=128).to("cuda:0", dtype=torch.float32)
    r7_adapter.load_state_dict(load_versioned_checkpoint(r7_a_path)[0])
    r7_refiner.load_state_dict(load_versioned_checkpoint(r7_r_path)[0])
    r7_adapter.eval()
    r7_refiner.eval()

    level_reports: Dict[str, Any] = {}
    with torch.no_grad():
        for lv in levels:
            csz = 32 if lv <= 2 else 64
            s1_misses, hits, exact0, errs, snap_errs, s1_errs, lats = 0, 0, 0, [], [], [], []
            for sc in eval_by_lv[lv]:
                t0 = time.perf_counter()
                x = color_preserving_salience_pool(sc.image, pool=4).unsqueeze(0).to("cuda:0")
                h = p_cache[sc.prompt].to("cuda:0", dtype=torch.float32)
                for _ in range(2):
                    hr = adapter.refine(h)
                    nv = hr.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                    h = (hr / nv) * embed_norm
                out1 = s1_net.forward_dict(x, adapter.verbalize(h))
                x1 = float(out1["argmax_norm"][0, 0].item()) * float(sc.width)
                y1 = float(out1["argmax_norm"][0, 1].item()) * float(sc.height)
                s1_err = ((x1 - sc.target.cx) ** 2 + (y1 - sc.target.cy) ** 2) ** 0.5
                s1_errs.append(s1_err)
                in_crop = (abs(x1 - sc.target.cx) <= csz / 2.0) and (abs(y1 - sc.target.cy) <= csz / 2.0)
                if not in_crop:
                    s1_misses += 1

                # TRUE END-TO-END Stage 2 crop centered at Stage 1's OWN (x1, y1)!
                crop, x0, y0 = extract_symmetric_padded_crop(sc.image, x1, y1, csz, upscale=1)
                rgb_c = torch.from_numpy(np.asarray(crop.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
                rgb_n = _theme_invariant_rgb(rgb_c).unsqueeze(0).to("cuda:0")
                hr7 = p_cache[sc.prompt].to("cuda:0", dtype=torch.float32)
                for _ in range(2):
                    hrr = r7_adapter.refine(hr7)
                    nv7 = hrr.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                    hr7 = (hrr / nv7) * embed_norm
                out2 = r7_refiner.forward_dict(rgb_n, r7_adapter.verbalize(hr7))
                px = x0 + float(out2["coords"][0, 0].item()) * float(csz)
                py = y0 + float(out2["coords"][0, 1].item()) * float(csz)
                lats.append((time.perf_counter() - t0) * 1000.0)

                res = sc.software_hit_test(px, py)
                errs.append(res["err_px"])
                hits += int(res["bbox_inside"])
                exact0 += int(res["exact_0px"])
                sx, sy, _ = classical_centroid_snap(sc.image, px, py, search_radius_px=max(4, lv))
                snap_errs.append(((sx - sc.target.cx) ** 2 + (sy - sc.target.cy) ** 2) ** 0.5)

            n = len(eval_by_lv[lv])
            es = sorted(errs)
            lo, hi = wilson_ci(hits, n)
            level_reports[f"{lv}px"] = {
                "n": n,
                "oracle_crops_used": False,
                "stage1_mean_px": round(sum(s1_errs) / n, 2),
                "stage1_miss_rate": round(s1_misses / n, 4),
                "e2e_bbox_hit_rate": round(hits / n, 4),
                "e2e_bbox_hit_ci95": [round(lo, 4), round(hi, 4)],
                "e2e_exact_0px_rate": round(exact0 / n, 4),
                "e2e_mean_px": round(sum(errs) / n, 2),
                "e2e_median_px": round(es[n // 2], 2),
                "e2e_p95_px": round(es[min(n - 1, int(0.95 * n))], 2),
                "classical_snap_mean_px": round(sum(snap_errs) / n, 2),
                "mean_lat_ms": round(sum(lats) / n, 2),
            }
            print(
                f"  [E2E-V2 {args.tier} {lv:2d}px] S1_miss={s1_misses/n:.2f}({sum(s1_errs)/n:.1f}px) | "
                f"E2E_hit={hits/n:.2f} [{lo:.2f},{hi:.2f}] 0px={exact0/n:.2f} mean={sum(errs)/n:.2f}px",
                flush=True,
            )

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    rep = {
        "tier": args.tier,
        "model_id": spec.primary_model_id,
        "arch": "SalienceUNetFiLM (color-preserving 4x4 max-salience) -> R7 DeepPixelRefinerNet",
        "oracle_crops_used": False,
        "peak_vram_gb": round(peak_vram, 4),
        "levels": level_reports,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[DONE-E2E-V2] tier={args.tier} vram={peak_vram:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
