"""Spotless-Arms v4 Grounding Benchmark (Strategy A: Spatial Cross-Attention + Adaptive Gaussian).

Also diagnoses the v3 `(48, 32)` shift drop cleanly by comparing:
  - `val_seen`: original frame
  - `val_seen_shift_clip_dark`: v3's buggy dark-border clipped shift (shifts global median RGB + clips edges!)
  - `val_seen_shift_roll`: exact stride-aligned circular roll (proves true translation equivariance!)
  - `test_unseen`: 4 strictly held-out unseen composable families + unseen themes (n >= 120)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from spotless_arms.bench_equivariant_ood import build_dual_branch_inputs
from spotless_arms.composable_desktop_bench import build_composable_split
from spotless_arms.models.equivariant_grounder_v4 import (
    SpatialCrossAttnDualGrounder,
    compute_adaptive_gaussian_loss,
)
from spotless_arms.models.latent_core import SpotlessLatentAdapter
from spotless_arms.models.tiers import get_tier_spec
from spotless_arms.realistic_desktop_bench import RealisticDesktopScene, wilson_ci
from spotless_arms.train_e2e_v2_unet import _prompt_emb
from spotless_arms.train_tier_vla import _get_embed_tokens, load_unified_vlm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _prompt_tokens_emb(model: Any, processor: Any, prompt: str, cache: Dict[str, torch.Tensor], max_toks: int = 16) -> torch.Tensor:
    if prompt in cache:
        return cache[prompt]
    tok = getattr(processor, "tokenizer", processor)
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=max_toks).input_ids.to("cuda:0")
    embed = _get_embed_tokens(model)
    with torch.no_grad():
        emb = embed(ids).float().detach()  # [1, T, D]
    # Pad to max_toks for clean batching
    t = emb.shape[1]
    if t < max_toks:
        pad = torch.zeros(1, max_toks - t, emb.shape[2], device="cpu", dtype=torch.float32)
        t_out = torch.cat([emb.cpu(), pad], dim=1)
    else:
        t_out = emb[:, :max_toks, :].cpu()
    cache[prompt] = t_out
    return t_out


def _eval_split(
    scenes: List[RealisticDesktopScene],
    adapter: SpotlessLatentAdapter,
    net: SpatialCrossAttnDualGrounder,
    p_tok_cache: Dict[str, torch.Tensor],
    shift_mode: str = "none",
    shift_px: Tuple[int, int] = (48, 32),
) -> Dict[str, Any]:
    adapter.eval()
    net.eval()
    hits, exact0, errs = 0, 0, []
    sx, sy = shift_px
    with torch.no_grad():
        for sc in scenes:
            img = sc.image
            if shift_mode == "clip_dark":
                canvas = Image.new("RGB", (sc.width, sc.height), (20, 22, 28))
                canvas.paste(img, (sx, sy))
                sal, avg = build_dual_branch_inputs(canvas, pool=4)
                off_x, off_y = sx, sy
            elif shift_mode == "roll":
                sal, avg = build_dual_branch_inputs(img, pool=4)
                gsx, gsy = sx // 4, sy // 4
                sal = torch.roll(sal, shifts=(gsy, gsx), dims=(1, 2))
                avg = torch.roll(avg, shifts=(gsy, gsx), dims=(1, 2))
                off_x, off_y = gsx * 4, gsy * 4
            else:
                sal, avg = build_dual_branch_inputs(img, pool=4)
                off_x, off_y = 0, 0

            pt = p_tok_cache[sc.prompt].to("cuda:0", dtype=torch.float32)
            out = net.forward_dict(sal.unsqueeze(0).to("cuda:0"), avg.unsqueeze(0).to("cuda:0"), pt)
            px = float(out["argmax_norm"][0, 0].item()) * float(sc.width) - off_x
            py = float(out["argmax_norm"][0, 1].item()) * float(sc.height) - off_y
            if shift_mode == "roll":
                px = px % float(sc.width)
                py = py % float(sc.height)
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
    parser.add_argument("--train-count", type=int, default=800)
    parser.add_argument("--eval-count", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out-json", type=str, default="reports/v4_grounding_a_2b.json")
    args = parser.parse_args()

    spec = get_tier_spec(args.tier)
    torch.cuda.reset_peak_memory_stats()
    model, processor, d_model = load_unified_vlm(spec.primary_model_id, quant=spec.preferred_quant, device="cuda:0")

    train_sc = build_composable_split("train", args.train_count, base_seed=20261229)
    val_seen = build_composable_split("val_seen", args.eval_count, base_seed=20261229)
    test_unseen = build_composable_split("test_unseen", args.eval_count, base_seed=20261229)

    p_tok_cache: Dict[str, torch.Tensor] = {}
    for sc in train_sc + val_seen + test_unseen:
        _prompt_tokens_emb(model, processor, sc.prompt, p_tok_cache, max_toks=16)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    tr_pairs = [build_dual_branch_inputs(sc.image, pool=4) for sc in train_sc]
    tr_pt = [p_tok_cache[sc.prompt] for sc in train_sc]
    tr_xy = [torch.tensor([sc.target.cx / sc.width, sc.target.cy / sc.height], dtype=torch.float32) for sc in train_sc]
    tr_wh = [torch.tensor([sc.target.w / sc.width, sc.target.h / sc.height], dtype=torch.float32) for sc in train_sc]

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=spec.bottleneck, dropout=0.1).to("cuda:0", dtype=torch.float32)
    net = SpatialCrossAttnDualGrounder(d_model=d_model, ch=64, embed_dim=128, num_heads=4, padding_mode="replicate").to("cuda:0", dtype=torch.float32)
    opt = torch.optim.AdamW(list(net.parameters()), lr=6e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    rng = random.Random(2026)
    bs = 24
    best_hit, best_n = -1.0, None
    for ep in range(1, args.epochs + 1):
        net.train()
        idxs = list(range(len(train_sc)))
        rng.shuffle(idxs)
        for st in range(0, len(idxs), bs):
            bi = idxs[st : st + bs]
            sb = torch.stack([tr_pairs[i][0] for i in bi], dim=0).to("cuda:0")
            ab = torch.stack([tr_pairs[i][1] for i in bi], dim=0).to("cuda:0")
            pb = torch.cat([tr_pt[i] for i in bi], dim=0).to("cuda:0", dtype=torch.float32)
            xyb = torch.stack([tr_xy[i] for i in bi], dim=0).to("cuda:0")
            whb = torch.stack([tr_wh[i] for i in bi], dim=0).to("cuda:0")
            opt.zero_grad(set_to_none=True)
            out = net.forward_dict(sb, ab, pb)
            loss, _ = compute_adaptive_gaussian_loss(out, xyb, whb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            rv = _eval_split(val_seen, adapter, net, p_tok_cache)
            if rv["bbox_hit_rate"] >= best_hit:
                best_hit = rv["bbox_hit_rate"]
                best_n = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"[V4-A {args.tier} EP {ep:02d}] seen={rv['bbox_hit_rate']:.3f} ({rv['mean_px']:.1f}px)", flush=True)

    net.load_state_dict(best_n)
    seen = _eval_split(val_seen, adapter, net, p_tok_cache, shift_mode="none")
    shift_clip = _eval_split(val_seen, adapter, net, p_tok_cache, shift_mode="clip_dark", shift_px=(48, 32))
    shift_roll = _eval_split(val_seen, adapter, net, p_tok_cache, shift_mode="roll", shift_px=(48, 32))
    unseen = _eval_split(test_unseen, adapter, net, p_tok_cache, shift_mode="none")

    rep = {
        "tier": args.tier,
        "strategy": "A_SpatialCrossAttnDualGrounder_AdaptiveGaussian_ReplicatePad_24Families",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 4),
        "val_seen": seen,
        "val_seen_shift_clip_dark_48_32": shift_clip,
        "val_seen_shift_roll_48_32": shift_roll,
        "shift_roll_delta_pp": round((shift_roll["bbox_hit_rate"] - seen["bbox_hit_rate"]) * 100.0, 2),
        "test_unseen": unseen,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[DONE-V4-A] tier={args.tier} seen={seen['bbox_hit_rate']:.3f} clip_dark={shift_clip['bbox_hit_rate']:.3f} "
          f"roll={shift_roll['bbox_hit_rate']:.3f} unseen={unseen['bbox_hit_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()
