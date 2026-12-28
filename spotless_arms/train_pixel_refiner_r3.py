"""Round 3 trainer: FiLM-conditioned stride-1 PixelRefinerNet on Shrinking-Button Ladder.

Pairs each tier's frozen VLM + SpotlessLatentAdapter (semantic target conditioning) with
a crisp, lossless, stride-1 PixelRefinerNet reading exact 1:1 native physical pixels.
Evaluates strictly on held-out seed_base=900_000 (20px -> 10px -> 5px -> 2px -> bonus 1px!).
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
from PIL import Image

from spotless_arms.models.latent_core import SpotlessLatentAdapter
from spotless_arms.models.pixel_refiner import PixelRefinerNet, compute_pixel_refiner_loss
from spotless_arms.models.tiers import (
    SpotlessCheckpointMetadata,
    compute_state_dict_sha256,
    get_tier_spec,
    save_versioned_checkpoint,
)
from spotless_arms.shrinking_button_bench import (
    ShrinkingButtonScene,
    generate_shrinking_button_scene,
    run_shrinking_button_ladder,
)
from spotless_arms.train_shrinking_round2 import extract_symmetric_padded_crop
from spotless_arms.train_tier_vla import _get_embed_tokens, load_unified_vlm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _img_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _extract_h0(model: torch.nn.Module, processor: Any, img: Image.Image, prompt: str) -> torch.Tensor:
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt", padding=True)
    inputs = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        h0 = out.hidden_states[-1][:, -1:, :].detach().cpu().to(torch.bfloat16)
        del out, inputs
    return h0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, required=True, choices=["1b", "2b", "4b", "9b"])
    parser.add_argument("--quant", type=str, default="")
    parser.add_argument("--train-per-level", type=int, default=64)
    parser.add_argument("--val-per-level", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--failures-dir", type=str, default="reports/pixel_refiner_failures")
    args = parser.parse_args()

    spec = get_tier_spec(args.tier)
    quant = args.quant or spec.preferred_quant
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, processor, d_model = load_unified_vlm(spec.primary_model_id, quant=quant, device="cuda:0")
    embed_norm = float(_get_embed_tokens(model).weight.data.norm(p=2, dim=-1).float().mean().item())

    rng = random.Random(202612)
    levels = (20, 10, 5, 2)
    csz = int(args.crop_size)
    max_jit = float(csz) * 0.30

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    for lv in levels:
        for i in range(args.train_per_level):
            sc = generate_shrinking_button_scene(lv, seed=20_000 + lv * 1000 + i, split="train")
            cx = sc.target.cx + rng.uniform(-max_jit, max_jit)
            cy = sc.target.cy + rng.uniform(-max_jit, max_jit)
            # Lossless 1:1 native pixel crop (no downscaling, no JPEG!)
            crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=1)
            u = max(0.0, min(1.0, (sc.target.cx - x0) / float(csz)))
            v = max(0.0, min(1.0, (sc.target.cy - y0) / float(csz)))
            h0 = _extract_h0(model, processor, crop, sc.prompt)
            train_rows.append(
                {
                    "rgb": _img_to_tensor(crop),
                    "h0": h0,
                    "gt_xy": torch.tensor([u, v], dtype=torch.float32),
                    "scene": sc,
                    "x0": x0,
                    "y0": y0,
                }
            )
        for i in range(args.val_per_level):
            sc = generate_shrinking_button_scene(lv, seed=600_000 + lv * 1000 + i, split="val_ood")
            vrng = random.Random(800_000 + lv * 1000 + i)
            cx = sc.target.cx + vrng.uniform(-max_jit * 0.8, max_jit * 0.8)
            cy = sc.target.cy + vrng.uniform(-max_jit * 0.8, max_jit * 0.8)
            crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=1)
            h0 = _extract_h0(model, processor, crop, sc.prompt)
            val_rows.append({"rgb": _img_to_tensor(crop), "h0": h0, "scene": sc, "x0": x0, "y0": y0})

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=spec.bottleneck, dropout=0.1).to("cuda:0", dtype=torch.float32)
    refiner = PixelRefinerNet(d_model=d_model, channels=48, cond_dim=128).to("cuda:0", dtype=torch.float32)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(refiner.parameters()), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    def _fwd(rgb_b: torch.Tensor, h0_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = h0_b.to("cuda:0", dtype=torch.float32)
        for _ in range(2):
            hr = adapter.refine(h)
            nv = hr.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
            h = (hr / nv) * embed_norm
        hv = adapter.verbalize(h)
        return refiner.forward_dict(rgb_b.to("cuda:0", dtype=torch.float32), hv)

    best_val_px = float("inf")
    best_a, best_r = None, None
    bs = 16

    for ep in range(1, args.epochs + 1):
        adapter.train()
        refiner.train()
        rng.shuffle(train_rows)
        for st in range(0, len(train_rows), bs):
            b = train_rows[st : st + bs]
            rgb_b = torch.stack([x["rgb"] for x in b], dim=0)
            h0_b = torch.cat([x["h0"] for x in b], dim=0)
            gt_b = torch.stack([x["gt_xy"] for x in b], dim=0).to("cuda:0")
            opt.zero_grad(set_to_none=True)
            out = _fwd(rgb_b, h0_b)
            loss, _ = compute_pixel_refiner_loss(out, gt_b, sigma_px=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(refiner.parameters()), 1.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            adapter.eval()
            refiner.eval()
            errs = []
            hits = 0
            with torch.no_grad():
                for row in val_rows:
                    out = _fwd(row["rgb"].unsqueeze(0), row["h0"])
                    px = row["x0"] + float(out["coords"][0, 0].item()) * float(csz)
                    py = row["y0"] + float(out["coords"][0, 1].item()) * float(csz)
                    res = row["scene"].software_hit_test(px, py)
                    errs.append(res["err_px"])
                    hits += int(res["bbox_inside"])
            m_err = sum(errs) / max(1, len(errs))
            if m_err < best_val_px:
                best_val_px = m_err
                best_a = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_r = {k: v.detach().cpu().clone() for k, v in refiner.state_dict().items()}
            print(f"[EP {ep:02d}] val_mean_px={m_err:.3f} hit={hits}/{len(val_rows)} (best={best_val_px:.3f})", flush=True)

    adapter.load_state_dict(best_a)
    refiner.load_state_dict(best_r)
    adapter.eval()
    refiner.eval()

    def _predict_scene(sc: ShrinkingButtonScene) -> Tuple[float, float, Dict[str, Any]]:
        prng = random.Random(sc.seed + 99991)
        cx = sc.target.cx + prng.uniform(-max_jit * 0.8, max_jit * 0.8)
        cy = sc.target.cy + prng.uniform(-max_jit * 0.8, max_jit * 0.8)
        t0 = time.perf_counter()
        crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=1)
        h0 = _extract_h0(model, processor, crop, sc.prompt)
        with torch.no_grad():
            out = _fwd(_img_to_tensor(crop).unsqueeze(0), h0)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        px = x0 + float(out["coords"][0, 0].item()) * float(csz)
        py = y0 + float(out["coords"][0, 1].item()) * float(csz)
        return px, py, {"used_stage3": True, "edge_clamped": False, "lat_s123_ms": lat_ms}

    ladder_rep = run_shrinking_button_ladder(
        _predict_scene,
        samples_per_level=args.val_per_level,
        base_seed=900_000,
        save_failures_dir=Path(args.failures_dir) / args.tier,
        include_bonus_if_ready=True,
    )

    ckpt_dir = Path(args.ckpt_dir)
    sha = compute_state_dict_sha256(refiner.state_dict())
    meta = SpotlessCheckpointMetadata(
        tier=args.tier,
        base_model_id=spec.primary_model_id,
        d_model=d_model,
        bottleneck=spec.bottleneck,
        mode="motor",
        head_type="pixel_refiner_film",
        metrics={"val_mean_px": best_val_px},
        training_sha=sha,
    )
    save_versioned_checkpoint(adapter, ckpt_dir / f"spotless_{args.tier}_r3_adapter.pt", meta)
    save_versioned_checkpoint(refiner, ckpt_dir / f"spotless_{args.tier}_r3_pixel_refiner.pt", meta)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    report = {
        "tier": args.tier,
        "model_id": spec.primary_model_id,
        "quant": quant,
        "d_model": d_model,
        "crop_size": csz,
        "train_rows": len(train_rows),
        "best_val_mean_px": round(best_val_px, 4),
        "peak_vram_gb": round(peak_vram, 4),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "ladder": ladder_rep,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_str = " | ".join(
        f"{k}:hit={v['raw_neural']['bbox_inside_rate']:.2f},0px={v['raw_neural']['exact_0px_rate']:.2f},err={v['raw_neural']['mean_px']:.2f}px"
        for k, v in ladder_rep["levels"].items()
    )
    print(f"[DONE-R3-PIXEL] tier={args.tier} vram={peak_vram:.2f}GB | {summary_str}", flush=True)

    del model, processor, adapter, refiner
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
