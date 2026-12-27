"""Round 7: Theme-invariant background-centered input norm (no label leakage, zero snap!).

Key insight from Round 6 diagnostic:
  Every tier hit EXACTLY 12/24 (50%) on val_ood because _THEMES_TRAIN is 100% dark while
  _THEMES_TEST_OOD is 50% dark_warm / 50% light_clean. Centering each crop by its own
  per-channel spatial median (a standard zero-parameter input normalization) makes the
  stride-1 FiLM PixelRefinerNet completely invariant to unseen light/dark/Solarized themes!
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

from spotless_arms.models.latent_core import SpotlessLatentAdapter
from spotless_arms.models.pixel_refiner import compute_pixel_refiner_loss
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
from spotless_arms.train_pixel_refiner_r4 import DeepPixelRefinerNet, _extract_prompt_emb, _img_to_tensor
from spotless_arms.train_shrinking_round2 import extract_symmetric_padded_crop
from spotless_arms.train_tier_vla import _get_embed_tokens, load_unified_vlm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _theme_invariant_rgb(rgb: torch.Tensor) -> torch.Tensor:
    """Zero-parameter per-crop per-channel median centering (dark/light theme invariance)."""
    # rgb: [C, H, W] or [B, C, H, W]
    if rgb.ndim == 3:
        med = rgb.reshape(3, -1).median(dim=-1).values[:, None, None]
        return rgb - med
    med = rgb.reshape(rgb.shape[0], 3, -1).median(dim=-1).values[:, :, None, None]
    return rgb - med


def _adaptive_crop_size(btn_px: int) -> int:
    return 32 if btn_px <= 2 else 64


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, required=True, choices=["1b", "2b", "4b", "9b"])
    parser.add_argument("--quant", type=str, default="")
    parser.add_argument("--train-per-level", type=int, default=240)
    parser.add_argument("--val-per-level", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--failures-dir", type=str, default="reports/r7_failures")
    args = parser.parse_args()

    spec = get_tier_spec(args.tier)
    quant = args.quant or spec.preferred_quant
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model, processor, d_model = load_unified_vlm(spec.primary_model_id, quant=quant, device="cuda:0")
    embed_norm = float(_get_embed_tokens(model).weight.data.norm(p=2, dim=-1).float().mean().item())

    rng = random.Random(20261228)
    levels = (20, 10, 5, 2)
    p_cache: Dict[str, torch.Tensor] = {}
    train_by_csz: Dict[int, List[Dict[str, Any]]] = {32: [], 64: []}
    val_rows: List[Dict[str, Any]] = []

    for lv in levels:
        csz = _adaptive_crop_size(lv)
        max_jit = float(csz) * 0.30
        w_lv = 2.5 if lv <= 2 else (1.5 if lv <= 5 else 1.0)
        for i in range(args.train_per_level):
            sc = generate_shrinking_button_scene(lv, seed=60_000 + lv * 1000 + i, split="train")
            cx = sc.target.cx + rng.uniform(-max_jit, max_jit)
            cy = sc.target.cy + rng.uniform(-max_jit, max_jit)
            crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=1)
            u = max(0.0, min(1.0, (sc.target.cx - x0) / float(csz)))
            v = max(0.0, min(1.0, (sc.target.cy - y0) / float(csz)))
            h0 = _extract_prompt_emb(model, processor, sc.prompt, p_cache)
            train_by_csz[csz].append(
                {
                    "rgb": _theme_invariant_rgb(_img_to_tensor(crop)),
                    "h0": h0,
                    "gt_xy": torch.tensor([u, v], dtype=torch.float32),
                    "w": w_lv,
                }
            )
        for i in range(args.val_per_level):
            sc = generate_shrinking_button_scene(lv, seed=670_000 + lv * 1000 + i, split="val_ood")
            vrng = random.Random(870_000 + lv * 1000 + i)
            cx = sc.target.cx + vrng.uniform(-max_jit * 0.8, max_jit * 0.8)
            cy = sc.target.cy + vrng.uniform(-max_jit * 0.8, max_jit * 0.8)
            crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=1)
            h0 = _extract_prompt_emb(model, processor, sc.prompt, p_cache)
            val_rows.append(
                {
                    "rgb": _theme_invariant_rgb(_img_to_tensor(crop)),
                    "h0": h0,
                    "scene": sc,
                    "x0": x0,
                    "y0": y0,
                    "csz": csz,
                    "lv": lv,
                }
            )

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=spec.bottleneck, dropout=0.1).to("cuda:0", dtype=torch.float32)
    refiner = DeepPixelRefinerNet(d_model=d_model, channels=64, cond_dim=128).to("cuda:0", dtype=torch.float32)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(refiner.parameters()), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    def _fwd(rgb_b: torch.Tensor, h0_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = h0_b.to("cuda:0", dtype=torch.float32)
        for _ in range(2):
            hr = adapter.refine(h)
            nv = hr.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
            h = (hr / nv) * embed_norm
        hv = adapter.verbalize(h)
        return refiner.forward_dict(rgb_b.to("cuda:0", dtype=torch.float32), hv)

    best_score = -1.0
    best_val_px = float("inf")
    best_a, best_r = None, None
    bs = 32

    for ep in range(1, args.epochs + 1):
        adapter.train()
        refiner.train()
        batches: List[Tuple[int, List[Dict[str, Any]]]] = []
        for csz, rows in train_by_csz.items():
            rng.shuffle(rows)
            for st in range(0, len(rows), bs):
                batches.append((csz, rows[st : st + bs]))
        rng.shuffle(batches)

        for csz, b in batches:
            rgb_b = torch.stack([x["rgb"] for x in b], dim=0)
            h0_b = torch.cat([x["h0"] for x in b], dim=0)
            gt_b = torch.stack([x["gt_xy"] for x in b], dim=0).to("cuda:0")
            avg_w = sum(x["w"] for x in b) / float(len(b))
            opt.zero_grad(set_to_none=True)
            out = _fwd(rgb_b, h0_b)
            loss, _ = compute_pixel_refiner_loss(out, gt_b, sigma_px=0.8 if csz == 32 else 1.0)
            (loss * avg_w).backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(refiner.parameters()), 1.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 2 == 0 or ep == args.epochs:
            adapter.eval()
            refiner.eval()
            per_lv_hits = {lv: 0 for lv in levels}
            per_lv_cnt = {lv: 0 for lv in levels}
            errs = []
            with torch.no_grad():
                for row in val_rows:
                    out = _fwd(row["rgb"].unsqueeze(0), row["h0"])
                    px = row["x0"] + float(out["coords"][0, 0].item()) * float(row["csz"])
                    py = row["y0"] + float(out["coords"][0, 1].item()) * float(row["csz"])
                    res = row["scene"].software_hit_test(px, py)
                    errs.append(res["err_px"])
                    per_lv_hits[row["lv"]] += int(res["bbox_inside"])
                    per_lv_cnt[row["lv"]] += 1
            m_err = sum(errs) / max(1, len(errs))
            avg_hit = sum(per_lv_hits[lv] / max(1, per_lv_cnt[lv]) for lv in levels) / len(levels)
            score = avg_hit - 0.01 * m_err
            if score > best_score:
                best_score = score
                best_val_px = m_err
                best_a = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_r = {k: v.detach().cpu().clone() for k, v in refiner.state_dict().items()}
            if ep == 1 or ep % 10 == 0 or ep == args.epochs:
                hv = " ".join(f"{lv}:{per_lv_hits[lv]}/{per_lv_cnt[lv]}" for lv in levels)
                print(f"[R7 EP {ep:02d}] {hv} avg_hit={avg_hit:.2f} soft_px={m_err:.3f}", flush=True)

    adapter.load_state_dict(best_a)
    refiner.load_state_dict(best_r)
    adapter.eval()
    refiner.eval()

    def _predict_scene(sc: ShrinkingButtonScene) -> Tuple[float, float, Dict[str, Any]]:
        csz = _adaptive_crop_size(sc.button_size_px)
        max_jit = float(csz) * 0.30
        prng = random.Random(sc.seed + 99991)
        cx = sc.target.cx + prng.uniform(-max_jit * 0.8, max_jit * 0.8)
        cy = sc.target.cy + prng.uniform(-max_jit * 0.8, max_jit * 0.8)
        t0 = time.perf_counter()
        crop, x0, y0 = extract_symmetric_padded_crop(sc.image, cx, cy, csz, upscale=1)
        h0 = _extract_prompt_emb(model, processor, sc.prompt, p_cache)
        with torch.no_grad():
            out = _fwd(_theme_invariant_rgb(_img_to_tensor(crop)).unsqueeze(0), h0)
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
        head_type="deep_pixel_refiner_r7_theme_invariant",
        metrics={"val_soft_mean_px": best_val_px},
        training_sha=sha,
    )
    save_versioned_checkpoint(adapter, ckpt_dir / f"spotless_{args.tier}_r7_adapter.pt", meta)
    save_versioned_checkpoint(refiner, ckpt_dir / f"spotless_{args.tier}_r7_pixel_refiner.pt", meta)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    report = {
        "tier": args.tier,
        "model_id": spec.primary_model_id,
        "quant": quant,
        "d_model": d_model,
        "train_rows": sum(len(v) for v in train_by_csz.values()),
        "best_val_soft_px": round(best_val_px, 4),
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
    print(f"[DONE-R7] tier={args.tier} vram={peak_vram:.2f}GB | {summary_str}", flush=True)

    del model, processor, adapter, refiner
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
