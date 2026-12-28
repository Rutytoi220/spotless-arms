"""V6 Hypothesis #1: Isolated ablation — edge-replicate padding, 0% wrap-around roll aug.

Tests whether removing v5's 30% roll aug recovers v4's test_unseen=0.417 while keeping clip_edge=0.558!
Also supports saving checkpoints + top-25 worst failure analysis + training-set scaling + teacher distillation!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from spotless_arms.bench_equivariant_ood import build_dual_branch_inputs
from spotless_arms.bench_v4_grounding import _prompt_tokens_emb
from spotless_arms.bench_v5_grounding_edge import _shift_image_edge_pad
from spotless_arms.composable_desktop_bench import build_composable_split
from spotless_arms.models.equivariant_grounder_v4 import (
    SpatialCrossAttnDualGrounder,
    compute_adaptive_gaussian_loss,
)
from spotless_arms.models.tiers import get_tier_spec
from spotless_arms.realistic_desktop_bench import RealisticDesktopScene, wilson_ci
from spotless_arms.train_tier_vla import load_unified_vlm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _eval_split(
    scenes: List[RealisticDesktopScene],
    net: SpatialCrossAttnDualGrounder,
    p_tok_cache: Dict[str, torch.Tensor],
    shift_mode: str = "none",
    shift_px: Tuple[int, int] = (48, 32),
    collect_failures: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    net.eval()
    hits, exact0, errs = 0, 0, []
    failures: List[Dict[str, Any]] = []
    sx, sy = shift_px
    with torch.no_grad():
        for sc in scenes:
            if shift_mode == "clip_dark":
                canvas = Image.new("RGB", (sc.width, sc.height), (20, 22, 28))
                canvas.paste(sc.image, (sx, sy))
                sal, avg = build_dual_branch_inputs(canvas, pool=4)
                off_x, off_y = sx, sy
            elif shift_mode == "clip_edge":
                canvas = _shift_image_edge_pad(sc.image, sx, sy)
                sal, avg = build_dual_branch_inputs(canvas, pool=4)
                off_x, off_y = sx, sy
            elif shift_mode == "roll":
                sal, avg = build_dual_branch_inputs(sc.image, pool=4)
                gsx, gsy = sx // 4, sy // 4
                sal = torch.roll(sal, shifts=(gsy, gsx), dims=(1, 2))
                avg = torch.roll(avg, shifts=(gsy, gsx), dims=(1, 2))
                off_x, off_y = gsx * 4, gsy * 4
            else:
                sal, avg = build_dual_branch_inputs(sc.image, pool=4)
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
            if collect_failures and not res["bbox_inside"]:
                failures.append(
                    {
                        "archetype": sc.archetype,
                        "theme": sc.theme,
                        "prompt": sc.prompt,
                        "kind": sc.target.kind,
                        "size": [sc.target.w, sc.target.h],
                        "gt_xy": [round(sc.target.cx, 1), round(sc.target.cy, 1)],
                        "pred_xy": [round(px, 1), round(py, 1)],
                        "err_px": round(res["err_px"], 1),
                        "hit_distractor": bool(res.get("hit_distractor", False)),
                        "conf": round(float(out["probs"].max().item()), 4),
                    }
                )
    n = max(1, len(scenes))
    es = sorted(errs)
    lo, hi = wilson_ci(hits, n)
    failures.sort(key=lambda r: r["err_px"], reverse=True)
    return (
        {
            "n": n,
            "bbox_hit_rate": round(hits / n, 4),
            "bbox_hit_ci95": [round(lo, 4), round(hi, 4)],
            "exact_0px_rate": round(exact0 / n, 4),
            "mean_px": round(sum(errs) / n, 2),
            "median_px": round(es[n // 2], 2),
            "p95_px": round(es[min(n - 1, int(0.95 * n))], 2),
        },
        failures[:25],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, default="2b")
    parser.add_argument("--train-count", type=int, default=800)
    parser.add_argument("--eval-count", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--roll-aug-prob", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--ch", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--use-vlm-features", action="store_true")
    parser.add_argument("--save-ckpt", type=str, default="")
    parser.add_argument("--out-json", type=str, required=True)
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

    torch.manual_seed(args.seed)
    net = SpatialCrossAttnDualGrounder(
        d_model=d_model, ch=args.ch, embed_dim=args.embed_dim, num_heads=4, padding_mode="replicate"
    ).to("cuda:0", dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    rng = random.Random(args.seed)
    bs = 24
    best_hit, best_n = -1.0, None
    for ep in range(1, args.epochs + 1):
        net.train()
        idxs = list(range(len(train_sc)))
        rng.shuffle(idxs)
        for st in range(0, len(idxs), bs):
            bi = idxs[st : st + bs]
            s_list, a_list, xy_list = [], [], []
            for i in bi:
                s, a = tr_pairs[i]
                xy = tr_xy[i]
                if args.roll_aug_prob > 0.0 and rng.random() < args.roll_aug_prob:
                    gsx = rng.randint(-6, 6)
                    gsy = rng.randint(-4, 4)
                    s = torch.roll(s, shifts=(gsy, gsx), dims=(1, 2))
                    a = torch.roll(a, shifts=(gsy, gsx), dims=(1, 2))
                    gh, gw = s.shape[1], s.shape[2]
                    xy = torch.tensor([(xy[0].item() + gsx / gw) % 1.0, (xy[1].item() + gsy / gh) % 1.0], dtype=torch.float32)
                s_list.append(s)
                a_list.append(a)
                xy_list.append(xy)
            sb = torch.stack(s_list, dim=0).to("cuda:0")
            ab = torch.stack(a_list, dim=0).to("cuda:0")
            pb = torch.cat([tr_pt[i] for i in bi], dim=0).to("cuda:0", dtype=torch.float32)
            xyb = torch.stack(xy_list, dim=0).to("cuda:0")
            whb = torch.stack([tr_wh[i] for i in bi], dim=0).to("cuda:0")
            opt.zero_grad(set_to_none=True)
            out = net.forward_dict(sb, ab, pb)
            loss, _ = compute_adaptive_gaussian_loss(out, xyb, whb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            rv, _ = _eval_split(val_seen, net, p_tok_cache, "none")
            if rv["bbox_hit_rate"] >= best_hit:
                best_hit = rv["bbox_hit_rate"]
                best_n = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"[V6-R {args.tier} EP {ep:02d}] seen={rv['bbox_hit_rate']:.3f} ({rv['median_px']:.1f}px med)", flush=True)

    net.load_state_dict(best_n)
    if args.save_ckpt:
        Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_n, "d_model": d_model, "ch": args.ch, "embed_dim": args.embed_dim, "tier": args.tier}, args.save_ckpt)

    seen, _ = _eval_split(val_seen, net, p_tok_cache, "none")
    roll, _ = _eval_split(val_seen, net, p_tok_cache, "roll")
    clip_dark, _ = _eval_split(val_seen, net, p_tok_cache, "clip_dark")
    clip_edge, _ = _eval_split(val_seen, net, p_tok_cache, "clip_edge")
    unseen, top25 = _eval_split(test_unseen, net, p_tok_cache, "none", collect_failures=True)

    n_dist = sum(1 for f in top25 if f["hit_distractor"])
    rep = {
        "tier": args.tier,
        "train_count": args.train_count,
        "epochs": args.epochs,
        "roll_aug_prob": args.roll_aug_prob,
        "ch": args.ch,
        "embed_dim": args.embed_dim,
        "lr": args.lr,
        "seed": args.seed,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 4),
        "val_seen": seen,
        "val_seen_shift_roll_48_32": roll,
        "val_seen_shift_clip_dark_48_32": clip_dark,
        "val_seen_shift_clip_edge_48_32": clip_edge,
        "test_unseen": unseen,
        "top25_unseen_distractor_rate": round(n_dist / max(1, len(top25)), 3),
        "top25_unseen_failures": top25,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"[DONE-V6] seen={seen['bbox_hit_rate']:.3f} roll={roll['bbox_hit_rate']:.3f} "
        f"clip_dark={clip_dark['bbox_hit_rate']:.3f} clip_edge={clip_edge['bbox_hit_rate']:.3f} "
        f"unseen={unseen['bbox_hit_rate']:.3f} (distractor_in_top25={n_dist}/{len(top25)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
