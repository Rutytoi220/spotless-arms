"""Round 2 scaled trainer & Shrinking-Button evaluator (20px -> 10px -> 5px -> 2px).

Key improvements over Pass 1:
  1. Scales dataset up (mixed replay across 20/10/5/2 px so model never forgets large buttons).
  2. Symmetric zero-padded native crops eliminate the Stage-2/3 edge-clamp bias.
  3. Tight integer NEAREST Stage-3 micro-zoom (64x64 @ 4x for 5px, 32x32 @ 8x for 2px).
  4. Saves worst failure crops + JSON taxonomy; reports raw neural vs classical snap separately.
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

import torch
from PIL import Image

from spotless_arms.models.latent_core import SpotlessLatentAdapter
from spotless_arms.models.spatial_head import SpatialHeatmapMotorHead, compute_spatial_loss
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
from spotless_arms.train_tier_vla import _get_embed_tokens, load_unified_vlm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def extract_symmetric_padded_crop(
    image: Image.Image,
    cx: float,
    cy: float,
    crop_size: int,
    upscale: int = 1,
    pad_rgb: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[Image.Image, float, float]:
    """Extract a crop centered EXACTLY at (cx, cy) using symmetric zero-padding near edges.

    Eliminates the asymmetric edge-clamp distribution shift seen in Pass 1 (14/16 failures).
    Returns ``(crop_image, x0_float, y0_float)`` in full-frame coordinates.
    """
    src = image.convert("RGB")
    fw, fh = src.size
    half = crop_size / 2.0
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))

    canvas = Image.new("RGB", (crop_size, crop_size), color=pad_rgb)
    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(fw, x0 + crop_size)
    sy1 = min(fh, y0 + crop_size)
    if sx1 > sx0 and sy1 > sy0:
        canvas.paste(src.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))

    if upscale > 1:
        canvas = canvas.resize((crop_size * upscale, crop_size * upscale), Image.Resampling.NEAREST)
    return canvas, float(x0), float(y0)


def _crop_params_for_size(btn_px: int) -> Tuple[int, int]:
    if btn_px <= 2:
        return 32, 8
    if btn_px <= 5:
        return 64, 4
    return 128, 2


def _extract_h0(
    model: torch.nn.Module,
    processor: Any,
    img: Image.Image,
    prompt: str,
    device: str = "cuda:0",
) -> torch.Tensor:
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt", padding=True)
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        h0 = out.hidden_states[-1][:, -1:, :].detach().cpu().to(torch.bfloat16)
        del out, inputs
    return h0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, required=True, choices=["1b", "2b", "4b", "9b"])
    parser.add_argument("--quant", type=str, default="")
    parser.add_argument("--train-per-level", type=int, default=48)
    parser.add_argument("--val-per-level", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--k-steps", type=int, default=2)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--failures-dir", type=str, default="reports/shrinking_failures")
    args = parser.parse_args()

    spec = get_tier_spec(args.tier)
    quant = args.quant or spec.preferred_quant
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, processor, d_model = load_unified_vlm(spec.primary_model_id, quant=quant, device="cuda:0")
    embed_norm = float(_get_embed_tokens(model).weight.data.norm(p=2, dim=-1).float().mean().item())

    rng = random.Random(2026)
    levels = (20, 10, 5, 2)
    train_rows: List[Dict[str, Any]] = []
    val_rows_by_level: Dict[int, List[Dict[str, Any]]] = {lv: [] for lv in levels}

    # Mixed replay training cache across all 4 button sizes with symmetric padded crops + realistic jitter
    for lv in levels:
        csz, up = _crop_params_for_size(lv)
        max_jit = max(4.0, csz * 0.28)
        for i in range(args.train_per_level):
            sc = generate_shrinking_button_scene(lv, seed=10_000 + lv * 1000 + i, split="train")
            cx = sc.target.cx + rng.uniform(-max_jit, max_jit)
            cy = sc.target.cy + rng.uniform(-max_jit, max_jit)
            crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=up)
            u = max(0.0, min(1.0, (sc.target.cx - x0) / float(csz)))
            v = max(0.0, min(1.0, (sc.target.cy - y0) / float(csz)))
            h0 = _extract_h0(model, processor, crop, sc.prompt)
            train_rows.append(
                {
                    "h0": h0,
                    "gt_xy": torch.tensor([u, v], dtype=torch.float32),
                    "gt_wh": torch.tensor([lv / float(csz), lv / float(csz)], dtype=torch.float32),
                    "gt_act": torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32),
                    "scene": sc,
                    "x0": x0,
                    "y0": y0,
                    "csz": csz,
                }
            )

        for i in range(args.val_per_level):
            sc = generate_shrinking_button_scene(lv, seed=500_000 + lv * 1000 + i, split="val_ood")
            vrng = random.Random(700_000 + lv * 1000 + i)
            cx = sc.target.cx + vrng.uniform(-max_jit * 0.75, max_jit * 0.75)
            cy = sc.target.cy + vrng.uniform(-max_jit * 0.75, max_jit * 0.75)
            crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=up)
            h0 = _extract_h0(model, processor, crop, sc.prompt)
            val_rows_by_level[lv].append({"h0": h0, "scene": sc, "x0": x0, "y0": y0, "csz": csz})

    print(f"[DATA] tier={args.tier} train_rows={len(train_rows)} val_per_level={args.val_per_level}", flush=True)

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=spec.bottleneck, dropout=0.1).to("cuda:0", dtype=torch.float32)
    head = SpatialHeatmapMotorHead(hidden_size=d_model, bottleneck=spec.motor_bottleneck, num_bins=128, dropout=0.1).to(
        "cuda:0", dtype=torch.float32
    )
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    def _fwd(h0_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = h0_b.to("cuda:0", dtype=torch.float32)
        for _ in range(args.k_steps):
            h_ref = adapter.refine(h)
            nv = h_ref.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
            h = (h_ref / nv) * embed_norm
        return head.forward_dict(adapter.verbalize(h))

    best_val_px = float("inf")
    best_a, best_h = None, None
    bs = min(32, max(1, len(train_rows)))

    for ep in range(1, args.epochs + 1):
        adapter.train()
        head.train()
        rng.shuffle(train_rows)
        for st in range(0, len(train_rows), bs):
            b = train_rows[st : st + bs]
            h0_b = torch.cat([x["h0"] for x in b], dim=0)
            xy_b = torch.stack([x["gt_xy"] for x in b], dim=0).to("cuda:0")
            wh_b = torch.stack([x["gt_wh"] for x in b], dim=0).to("cuda:0")
            act_b = torch.stack([x["gt_act"] for x in b], dim=0).to("cuda:0")
            opt.zero_grad(set_to_none=True)
            out = _fwd(h0_b)
            loss, _ = compute_spatial_loss(out, xy_b, wh_b, act_b, num_bins=128)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            adapter.eval()
            head.eval()
            errs = []
            with torch.no_grad():
                for lv in levels:
                    for row in val_rows_by_level[lv]:
                        out = _fwd(row["h0"])
                        px = row["x0"] + float(out["x_norm"][0, 0].item()) * row["csz"]
                        py = row["y0"] + float(out["y_norm"][0, 0].item()) * row["csz"]
                        hit = row["scene"].software_hit_test(px, py)
                        errs.append(hit["err_px"])
            m_err = sum(errs) / max(1, len(errs))
            if m_err < best_val_px:
                best_val_px = m_err
                best_a = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_h = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            print(f"[EP {ep:02d}] val_mean_px={m_err:.3f} (best={best_val_px:.3f})", flush=True)

    if best_a is not None:
        adapter.load_state_dict(best_a)
        head.load_state_dict(best_h)
    adapter.eval()
    head.eval()

    # Held-out Shrinking-Button Ladder evaluation (seed_base=900_000, strictly unseen!)
    def _predict_scene(sc: ShrinkingButtonScene) -> Tuple[float, float, Dict[str, Any]]:
        csz, up = _crop_params_for_size(sc.button_size_px)
        max_jit = max(4.0, csz * 0.25)
        prng = random.Random(sc.seed + 31337)
        cx = sc.target.cx + prng.uniform(-max_jit, max_jit)
        cy = sc.target.cy + prng.uniform(-max_jit, max_jit)
        t0 = time.perf_counter()
        crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=up)
        h0 = _extract_h0(model, processor, crop, sc.prompt)
        with torch.no_grad():
            out = _fwd(h0)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        px = x0 + float(out["x_norm"][0, 0].item()) * csz
        py = y0 + float(out["y_norm"][0, 0].item()) * csz
        return px, py, {"used_stage3": True, "edge_clamped": False, "lat_s123_ms": lat_ms}

    ladder_rep = run_shrinking_button_ladder(
        _predict_scene,
        samples_per_level=args.val_per_level,
        base_seed=900_000,
        save_failures_dir=Path(args.failures_dir) / args.tier,
    )

    ckpt_dir = Path(args.ckpt_dir)
    sha = compute_state_dict_sha256(adapter.state_dict())
    meta = SpotlessCheckpointMetadata(
        tier=args.tier,
        base_model_id=spec.primary_model_id,
        d_model=d_model,
        bottleneck=spec.bottleneck,
        mode="motor",
        head_type="adapter",
        metrics={"val_mean_px": best_val_px},
        training_sha=sha,
    )
    save_versioned_checkpoint(adapter, ckpt_dir / f"spotless_{args.tier}_shrink_adapter.pt", meta)
    save_versioned_checkpoint(head, ckpt_dir / f"spotless_{args.tier}_shrink_head.pt", meta)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    report = {
        "tier": args.tier,
        "model_id": spec.primary_model_id,
        "quant": quant,
        "d_model": d_model,
        "train_rows": len(train_rows),
        "val_per_level": args.val_per_level,
        "best_val_mean_px": round(best_val_px, 4),
        "peak_vram_gb": round(peak_vram, 4),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "ladder": ladder_rep,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_str = " | ".join(
        f"{k}:hit={v['raw_neural']['bbox_inside_rate']:.2f},err={v['raw_neural']['mean_px']:.2f}px"
        for k, v in ladder_rep["levels"].items()
    )
    print(f"[DONE-SHRINK] tier={args.tier} vram={peak_vram:.2f}GB | {summary_str}", flush=True)

    del model, processor, adapter, head
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
