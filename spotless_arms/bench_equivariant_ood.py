"""Benchmark EquivariantDualBranchGrounder (NO CoordConv, dual max+avg pyramid, cross-attn)
against CoordConvUNetFiLM on unseen desktop app archetypes + translation-shift OOD!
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
import torch.nn.functional as F
from PIL import Image

from spotless_arms.models.equivariant_grounder import EquivariantDualBranchGrounder
from spotless_arms.models.latent_core import SpotlessLatentAdapter
from spotless_arms.models.pixel_refiner import compute_pixel_refiner_loss
from spotless_arms.models.tiers import get_tier_spec
from spotless_arms.realistic_desktop_bench import RealisticDesktopScene, build_realistic_split, wilson_ci
from spotless_arms.train_e2e_v2_unet import _prompt_emb
from spotless_arms.train_tier_vla import _get_embed_tokens, load_unified_vlm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def build_dual_branch_inputs(img: Image.Image, pool: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (salience_map [4, gh, gw], avg_rgb [3, gh, gw]) from lossless RGB frame."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    ph, pw = (h // pool) * pool, (w // pool) * pool
    arr = arr[:ph, :pw, :]
    med = np.median(arr.reshape(-1, 3), axis=0, keepdims=True)
    delta = arr - med[None, :, :]
    energy = np.linalg.norm(delta, axis=-1)

    gh, gw = ph // pool, pw // pool
    d_tiles = delta.reshape(gh, pool, gw, pool, 3).transpose(0, 2, 1, 3, 4).reshape(gh, gw, pool * pool, 3)
    e_tiles = energy.reshape(gh, pool, gw, pool).transpose(0, 2, 1, 3).reshape(gh, gw, pool * pool)
    best_idx = np.argmax(e_tiles, axis=-1)
    gi, gj = np.indices((gh, gw))
    best_delta = d_tiles[gi, gj, best_idx]
    best_energy = e_tiles[gi, gj, best_idx]
    avg_delta = d_tiles.mean(axis=2)

    sal = np.concatenate([best_delta.transpose(2, 0, 1), best_energy[None, :, :]], axis=0).astype(np.float32)
    avg = avg_delta.transpose(2, 0, 1).astype(np.float32)
    return torch.from_numpy(sal).contiguous(), torch.from_numpy(avg).contiguous()


def _eval_split(
    scenes: List[RealisticDesktopScene],
    adapter: SpotlessLatentAdapter,
    net: EquivariantDualBranchGrounder,
    embed_norm: float,
    p_cache: Dict[str, torch.Tensor],
    shift_px: Tuple[int, int] = (0, 0),
) -> Dict[str, Any]:
    adapter.eval()
    net.eval()
    hits, errs, exact0 = 0, [], 0
    sx, sy = shift_px
    with torch.no_grad():
        for sc in scenes:
            img = sc.image
            if sx != 0 or sy != 0:
                canvas = Image.new("RGB", (sc.width, sc.height), (20, 22, 28))
                canvas.paste(img, (sx, sy))
                img = canvas
            sal, avg = build_dual_branch_inputs(img, pool=4)
            h = p_cache[sc.prompt].to("cuda:0", dtype=torch.float32)
            for _ in range(2):
                hr = adapter.refine(h)
                nv = hr.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                h = (hr / nv) * embed_norm
            out = net.forward_dict(sal.unsqueeze(0).to("cuda:0"), avg.unsqueeze(0).to("cuda:0"), adapter.verbalize(h))
            px = float(out["argmax_norm"][0, 0].item()) * float(sc.width) - sx
            py = float(out["argmax_norm"][0, 1].item()) * float(sc.height) - sy
            res = sc.software_hit_test(px, py)
            hits += int(res["bbox_inside"])
            exact0 += int(res["exact_0px"])
            errs.append(res["err_px"])
    n = max(1, len(scenes))
    es = sorted(errs)
    lo, hi = wilson_ci(hits, n)
    return {
        "n": n,
        "bbox_hit_rate": round(hits / n, 4),
        "bbox_hit_ci95": [round(lo, 4), round(hi, 4)],
        "exact_0px_rate": round(exact0 / n, 4),
        "mean_px": round(sum(errs) / n, 2),
        "median_px": round(es[n // 2], 2),
        "p95_px": round(es[min(n - 1, int(0.95 * n))], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, default="2b", choices=["1b", "2b", "4b"])
    parser.add_argument("--train-count", type=int, default=600)
    parser.add_argument("--eval-count", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out-json", type=str, default="reports/equivariant_ood_2b.json")
    args = parser.parse_args()

    spec = get_tier_spec(args.tier)
    torch.cuda.reset_peak_memory_stats()
    model, processor, d_model = load_unified_vlm(spec.primary_model_id, quant=spec.preferred_quant, device="cuda:0")
    embed_norm = float(_get_embed_tokens(model).weight.data.norm(p=2, dim=-1).float().mean().item())

    train_sc = build_realistic_split("train", args.train_count, base_seed=20261228)
    val_seen = build_realistic_split("val_seen_arch", args.eval_count, base_seed=20261228)
    test_unseen = build_realistic_split("test_unseen_arch", args.eval_count, base_seed=20261228)

    p_cache: Dict[str, torch.Tensor] = {}
    for sc in train_sc + val_seen + test_unseen:
        _prompt_emb(model, processor, sc.prompt, p_cache)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    tr_pairs = [build_dual_branch_inputs(sc.image, pool=4) for sc in train_sc]
    tr_h = [p_cache[sc.prompt] for sc in train_sc]
    tr_gt = [torch.tensor([sc.target.cx / sc.width, sc.target.cy / sc.height], dtype=torch.float32) for sc in train_sc]

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=spec.bottleneck, dropout=0.1).to("cuda:0", dtype=torch.float32)
    net = EquivariantDualBranchGrounder(d_model=d_model, ch=64, embed_dim=128).to("cuda:0", dtype=torch.float32)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(net.parameters()), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    rng = random.Random(2026)
    bs = 24
    best_px, best_a, best_n = float("inf"), None, None
    for ep in range(1, args.epochs + 1):
        adapter.train()
        net.train()
        idxs = list(range(len(train_sc)))
        rng.shuffle(idxs)
        for st in range(0, len(idxs), bs):
            bi = idxs[st : st + bs]
            sb = torch.stack([tr_pairs[i][0] for i in bi], dim=0).to("cuda:0")
            ab = torch.stack([tr_pairs[i][1] for i in bi], dim=0).to("cuda:0")
            hb = torch.cat([tr_h[i] for i in bi], dim=0).to("cuda:0", dtype=torch.float32)
            gb = torch.stack([tr_gt[i] for i in bi], dim=0).to("cuda:0")
            opt.zero_grad(set_to_none=True)
            h = hb
            for _ in range(2):
                hr = adapter.refine(h)
                nv = hr.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                h = (hr / nv) * embed_norm
            out = net.forward_dict(sb, ab, adapter.verbalize(h))
            loss, _ = compute_pixel_refiner_loss(out, gb, sigma_px=1.2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(net.parameters()), 1.0)
            opt.step()
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            rv = _eval_split(val_seen, adapter, net, embed_norm, p_cache)
            if rv["mean_px"] < best_px:
                best_px = rv["mean_px"]
                best_a = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_n = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"[EQUIV {args.tier} EP {ep:02d}] seen={rv['bbox_hit_rate']:.3f} ({rv['mean_px']:.1f}px)", flush=True)

    adapter.load_state_dict(best_a)
    net.load_state_dict(best_n)
    seen = _eval_split(val_seen, adapter, net, embed_norm, p_cache)
    seen_shifted = _eval_split(val_seen, adapter, net, embed_norm, p_cache, shift_px=(48, 32))
    unseen = _eval_split(test_unseen, adapter, net, embed_norm, p_cache)

    rep = {
        "tier": args.tier,
        "arch": "EquivariantDualBranchGrounder (NO CoordConv, max+avg gated, cross-attn dot-product)",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 4),
        "val_seen_arch": seen,
        "val_seen_shifted_48_32": seen_shifted,
        "test_unseen_arch": unseen,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[DONE-EQUIV] tier={args.tier} seen={seen['bbox_hit_rate']:.3f} shifted={seen_shifted['bbox_hit_rate']:.3f} unseen={unseen['bbox_hit_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()
