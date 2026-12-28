"""V6 Hypothesis #2: Train & evaluate SpatialCrossAttnPosBiasGrounder (kills wrong-quadrant distractors!)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import torch

from spotless_arms.bench_equivariant_ood import build_dual_branch_inputs
from spotless_arms.bench_v4_grounding import _prompt_tokens_emb
from spotless_arms.composable_desktop_bench import build_composable_split
from spotless_arms.models.equivariant_grounder_v4 import compute_adaptive_gaussian_loss
from spotless_arms.models.equivariant_grounder_v6 import SpatialCrossAttnPosBiasGrounder
from spotless_arms.models.tiers import get_tier_spec
from spotless_arms.train_tier_vla import load_unified_vlm
from spotless_arms.v6_grounder_exp import _eval_split

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, default="2b")
    parser.add_argument("--train-count", type=int, default=800)
    parser.add_argument("--eval-count", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--ch", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-ckpt", type=str, default="checkpoints/v6_r2_posbias_2b.pt")
    parser.add_argument("--out-json", type=str, default="reports/v6_r2_posbias_2b.json")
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
    net = SpatialCrossAttnPosBiasGrounder(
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
            rv, _ = _eval_split(val_seen, net, p_tok_cache, "none")
            if rv["bbox_hit_rate"] >= best_hit:
                best_hit = rv["bbox_hit_rate"]
                best_n = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"[V6-R2-POS {args.tier} EP {ep:02d}] seen={rv['bbox_hit_rate']:.3f} ({rv['median_px']:.1f}px med)", flush=True)

    net.load_state_dict(best_n)
    if args.save_ckpt:
        Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_n, "d_model": d_model, "ch": args.ch, "embed_dim": args.embed_dim, "tier": args.tier}, args.save_ckpt)

    seen, _ = _eval_split(val_seen, net, p_tok_cache, "none")
    clip_edge, _ = _eval_split(val_seen, net, p_tok_cache, "clip_edge")
    clip_dark, _ = _eval_split(val_seen, net, p_tok_cache, "clip_dark")
    unseen, top25 = _eval_split(test_unseen, net, p_tok_cache, "none", collect_failures=True)
    n_dist = sum(1 for f in top25 if f["hit_distractor"])

    rep = {
        "tier": args.tier,
        "arch": "SpatialCrossAttnPosBiasGrounder",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 4),
        "val_seen": seen,
        "val_seen_shift_clip_dark_48_32": clip_dark,
        "val_seen_shift_clip_edge_48_32": clip_edge,
        "test_unseen": unseen,
        "top25_unseen_distractor_rate": round(n_dist / max(1, len(top25)), 3),
        "top25_unseen_failures": top25,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"[DONE-V6-R2-POS] seen={seen['bbox_hit_rate']:.3f} clip_edge={clip_edge['bbox_hit_rate']:.3f} "
        f"clip_dark={clip_dark['bbox_hit_rate']:.3f} unseen={unseen['bbox_hit_rate']:.3f} "
        f"(distractor_in_top25={n_dist}/{len(top25)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
