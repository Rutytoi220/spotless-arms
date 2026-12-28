"""Tier 7-9B VLM fallback runner using already-cached openbmb/MiniCPM-V-2_6 (d=3584).

Runs in spotless-arms/.venv (transformers<5.0.0) under 7.2 GB VRAM with our
new CoordConvUNetFiLM realistic desktop benchmark (n=120 seen + n=120 unseen, ZERO oracle crops).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from spotless_arms.models.latent_core import SpotlessLatentAdapter, load_minicpm_4bit
from spotless_arms.models.tiers import (
    SpotlessCheckpointMetadata,
    compute_state_dict_sha256,
    save_versioned_checkpoint,
)
from spotless_arms.realistic_desktop_bench import build_realistic_split
from spotless_arms.train_e2e_v2_unet import CoordConvUNetFiLM, _eval_scenes, _img_t
from spotless_arms.models.pixel_refiner import compute_pixel_refiner_loss

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=480)
    parser.add_argument("--eval-count", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out-json", type=str, default="reports/real_9b_minicpm_unet.json")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    torch.cuda.reset_peak_memory_stats()
    vlm, processor = load_minicpm_4bit("openbmb/MiniCPM-V-2_6", device="cuda:0")
    tok = processor.tokenizer
    embed_w = vlm.llm.model.embed_tokens.weight.data
    embed_norm = float(embed_w.norm(p=2, dim=-1).float().mean().item())
    d_model = int(embed_w.shape[-1])
    load_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    train_sc = build_realistic_split("train", args.train_count, base_seed=20261228)
    val_seen = build_realistic_split("val_seen_arch", args.eval_count, base_seed=20261228)
    test_unseen = build_realistic_split("test_unseen_arch", args.eval_count, base_seed=20261228)

    p_cache: Dict[str, torch.Tensor] = {}
    for sc in train_sc + val_seen + test_unseen:
        if sc.prompt in p_cache:
            continue
        ids = tok(sc.prompt, return_tensors="pt").input_ids.to("cuda:0")
        with torch.no_grad():
            out = vlm.llm.model(inputs_embeds=vlm.llm.model.embed_tokens(ids), use_cache=False)
            p_cache[sc.prompt] = out.last_hidden_state[:, -1:, :].detach().cpu().to(torch.bfloat16)
            del out, ids

    del vlm, processor
    gc.collect()
    torch.cuda.empty_cache()

    res_size = (256, 168)
    tr_x = [_img_t(sc.image, res_size) for sc in train_sc]
    tr_h = [p_cache[sc.prompt] for sc in train_sc]
    tr_gt = [torch.tensor([sc.target.cx / sc.width, sc.target.cy / sc.height], dtype=torch.float32) for sc in train_sc]

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=448, dropout=0.1).to("cuda:0", dtype=torch.float32)
    unet = CoordConvUNetFiLM(d_model=d_model, base_ch=32, cond_dim=128).to("cuda:0", dtype=torch.float32)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(unet.parameters()), lr=2e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    rng = random.Random(2026)
    best_px, best_a, best_u = float("inf"), None, None
    bs = 16
    for ep in range(1, args.epochs + 1):
        adapter.train()
        unet.train()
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
            out = unet.forward_dict(xb, adapter.verbalize(h))
            loss, _ = compute_pixel_refiner_loss(out, gb, sigma_px=1.4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(unet.parameters()), 1.0)
            opt.step()
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            rv = _eval_scenes(val_seen, adapter, unet, embed_norm, p_cache, res_size)
            if rv["mean_px"] < best_px:
                best_px = rv["mean_px"]
                best_a = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_u = {k: v.detach().cpu().clone() for k, v in unet.state_dict().items()}
            print(f"[MINICPM EP {ep:02d}] seen_hit={rv['bbox_hit_rate']:.3f} seen_px={rv['mean_px']:.2f} (best={best_px:.2f})", flush=True)

    adapter.load_state_dict(best_a)
    unet.load_state_dict(best_u)
    seen_rep = _eval_scenes(val_seen, adapter, unet, embed_norm, p_cache, res_size)
    unseen_rep = _eval_scenes(test_unseen, adapter, unet, embed_norm, p_cache, res_size)

    ckpt_dir = Path(args.ckpt_dir)
    meta = SpotlessCheckpointMetadata(
        tier="9b",
        base_model_id="openbmb/MiniCPM-V-2_6",
        d_model=d_model,
        bottleneck=448,
        mode="motor",
        head_type="coordconv_unet_film",
        metrics={"seen_mean_px": seen_rep["mean_px"], "unseen_mean_px": unseen_rep["mean_px"]},
        training_sha=compute_state_dict_sha256(unet.state_dict()),
    )
    save_versioned_checkpoint(adapter, ckpt_dir / "spotless_9b_minicpm_unet_adapter.pt", meta)
    save_versioned_checkpoint(unet, ckpt_dir / "spotless_9b_minicpm_unet_head.pt", meta)

    peak_vram = max(load_vram_gb, torch.cuda.max_memory_allocated() / (1024**3))
    report = {
        "tier": "9b_fallback",
        "model_id": "openbmb/MiniCPM-V-2_6",
        "d_model": d_model,
        "load_vram_gb": round(load_vram_gb, 4),
        "peak_vram_gb": round(peak_vram, 4),
        "oracle_crops_used": False,
        "val_seen_arch": seen_rep,
        "test_unseen_arch": unseen_rep,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE-MINICPM-9B] vram={peak_vram:.2f}GB | seen={seen_rep['bbox_hit_rate']:.3f}({seen_rep['mean_px']:.1f}px) | UNSEEN={unseen_rep['bbox_hit_rate']:.3f}({unseen_rep['mean_px']:.1f}px)", flush=True)


if __name__ == "__main__":
    main()
