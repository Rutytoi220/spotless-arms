"""V6 Phase 1: Visual Affordance Stress Test (clickability vs lookalikes).

3 distinct hard disambiguation categories (n=120 total, strictly held-out seed):
  1. `dup_text`  (40 items): same exact word rendered twice — clickable raised button vs static text label
  2. `dup_icon`  (40 items): same exact glyph rendered twice — clickable boxed icon vs decorative muted icon
  3. `ghost_dis` (40 items): active flat borderless ghost button vs muted disabled lookalike

Evaluates real Stage 1+2 checkpoints (zero oracle crops!) and reports each category separately.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cairo
import numpy as np
import torch
from PIL import Image

from spotless_arms.bench_equivariant_ood import build_dual_branch_inputs
from spotless_arms.bench_v4_grounding import _prompt_tokens_emb
from spotless_arms.models.equivariant_grounder_v6 import SpatialCrossAttnPosBiasGrounder
from spotless_arms.models.pixel_refiner import PixelRefinerNet
from spotless_arms.models.tiers import get_tier_spec
from spotless_arms.realistic_desktop_bench import wilson_ci
from spotless_arms.train_tier_vla import load_unified_vlm
from spotless_arms.v6_stage12_e2e import _crop_lossless

_WORDS = ("Export", "Save", "Delete", "Settings", "Share", "Sync", "Apply", "Cancel")


@dataclass(frozen=True)
class AffordanceItem:
    category: str
    prompt: str
    image: Image.Image
    width: int
    height: int
    gt_x: float
    gt_y: float
    gt_w: float
    gt_h: float
    decoy_x: float
    decoy_y: float
    decoy_w: float
    decoy_h: float


def _render_item(category: str, seed: int, width: int = 640, height: int = 400) -> AffordanceItem:
    rng = random.Random(seed)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surf)
    dark = rng.random() < 0.5
    bg = (0.11, 0.12, 0.16) if dark else (0.93, 0.94, 0.97)
    fg = (0.92, 0.94, 0.98) if dark else (0.11, 0.13, 0.18)
    accent = (0.24, 0.54, 0.96)
    muted = (0.45, 0.48, 0.54) if dark else (0.62, 0.65, 0.70)
    ctx.set_source_rgb(*bg)
    ctx.rectangle(0, 0, width, height)
    ctx.fill()

    word = rng.choice(_WORDS)
    bw, bh = 88.0, 32.0
    # Randomize left/right order so position cannot cheat!
    p1 = (rng.uniform(40, 220), rng.uniform(60, height - 100))
    p2 = (rng.uniform(340, width - 130), rng.uniform(60, height - 100))
    if rng.random() < 0.5:
        gt_pos, dec_pos = p1, p2
    else:
        gt_pos, dec_pos = p2, p1

    gx, gy = gt_pos
    dx, dy = dec_pos

    if category == "dup_text":
        # Raised clickable button
        ctx.set_source_rgba(0, 0, 0, 0.28)
        ctx.rectangle(gx + 2, gy + 3, bw, bh); ctx.fill()
        ctx.set_source_rgb(*accent)
        ctx.rectangle(gx, gy, bw, bh); ctx.fill()
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(13)
        ctx.set_source_rgb(1, 1, 1)
        ctx.move_to(gx + 14, gy + 21); ctx.show_text(word)
        # Static non-clickable title label with identical word
        ctx.set_source_rgb(*fg)
        ctx.move_to(dx + 14, dy + 21); ctx.show_text(word)
        prompt = f"Click the clickable {word} button"
    elif category == "dup_icon":
        bw, bh = 28.0, 28.0
        # Clickable boxed X button
        ctx.set_source_rgb(0.86, 0.26, 0.30)
        ctx.rectangle(gx, gy, bw, bh); ctx.fill()
        ctx.set_source_rgb(1, 1, 1); ctx.set_line_width(2.2)
        ctx.move_to(gx + 7, gy + 7); ctx.line_to(gx + bw - 7, gy + bh - 7)
        ctx.move_to(gx + bw - 7, gy + 7); ctx.line_to(gx + 7, gy + bh - 7); ctx.stroke()
        # Decorative muted glyph with no button chrome
        ctx.set_source_rgba(*muted, 0.55); ctx.set_line_width(1.6)
        ctx.move_to(dx + 7, dy + 7); ctx.line_to(dx + bw - 7, dy + bh - 7)
        ctx.move_to(dx + bw - 7, dy + 7); ctx.line_to(dx + 7, dy + bh - 7); ctx.stroke()
        prompt = "Click the active close icon button"
    else:  # ghost_dis
        # Active ghost button (crisp border + bright text)
        ctx.set_source_rgb(*accent); ctx.set_line_width(1.5)
        ctx.rectangle(gx, gy, bw, bh); ctx.stroke()
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(13)
        ctx.set_source_rgb(*accent)
        ctx.move_to(gx + 14, gy + 21); ctx.show_text(word)
        # Disabled muted lookalike
        ctx.set_source_rgba(*muted, 0.45); ctx.set_line_width(1.0)
        ctx.rectangle(dx, dy, bw, bh); ctx.stroke()
        ctx.set_source_rgba(*muted, 0.50)
        ctx.move_to(dx + 14, dy + 21); ctx.show_text(word)
        prompt = f"Click the enabled {word} button"

    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape(height, width, 4)
    rgb = buf[:, :, [2, 1, 0]].copy()
    return AffordanceItem(
        category=category,
        prompt=prompt,
        image=Image.fromarray(rgb, mode="RGB"),
        width=width,
        height=height,
        gt_x=gx + bw / 2.0,
        gt_y=gy + bh / 2.0,
        gt_w=bw,
        gt_h=bh,
        decoy_x=dx + bw / 2.0,
        decoy_y=dy + bh / 2.0,
        decoy_w=bw,
        decoy_h=bh,
    )


def build_affordance_suite(per_cat: int = 40, base_seed: int = 20269901) -> List[AffordanceItem]:
    items: List[AffordanceItem] = []
    for ci, cat in enumerate(("dup_text", "dup_icon", "ghost_dis")):
        for i in range(per_cat):
            items.append(_render_item(cat, base_seed + ci * 10_000 + i))
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, default="4b")
    parser.add_argument("--stage1-ckpt", type=str, default="checkpoints/v6_r3_posbias_4b.pt")
    parser.add_argument("--refiner-ckpt", type=str, default="checkpoints/v6_stage2_refiner_4b.pt")
    parser.add_argument("--per-cat", type=int, default=40)
    parser.add_argument("--out-json", type=str, default="reports/v6_real_affordance_4b.json")
    args = parser.parse_args()

    ck1 = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=True)
    ck2 = torch.load(args.refiner_ckpt, map_location="cpu", weights_only=True)
    d_model = int(ck1["d_model"])
    crop_size = int(ck2.get("crop_size", 48))

    s1 = SpatialCrossAttnPosBiasGrounder(
        d_model=d_model, ch=int(ck1["ch"]), embed_dim=int(ck1["embed_dim"]), num_heads=4, padding_mode="replicate"
    ).to("cuda:0", dtype=torch.float32).eval()
    s1.load_state_dict(ck1["state_dict"])
    s2 = PixelRefinerNet(d_model=d_model, channels=48, cond_dim=128).to("cuda:0", dtype=torch.float32).eval()
    s2.load_state_dict(ck2["state_dict"])

    spec = get_tier_spec(args.tier)
    model, processor, _ = load_unified_vlm(spec.primary_model_id, quant=spec.preferred_quant, device="cuda:0")
    items = build_affordance_suite(per_cat=args.per_cat)
    p_cache: Dict[str, torch.Tensor] = {}
    for it in items:
        _prompt_tokens_emb(model, processor, it.prompt, p_cache, max_toks=16)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    by_cat: Dict[str, Dict[str, Any]] = {}
    for cat in ("dup_text", "dup_icon", "ghost_dis"):
        sub = [it for it in items if it.category == cat]
        hits, decoys, errs = 0, 0, []
        with torch.no_grad():
            for it in sub:
                sal, avg = build_dual_branch_inputs(it.image, pool=4)
                pt = p_cache[it.prompt].to("cuda:0", dtype=torch.float32)
                o1 = s1.forward_dict(sal.unsqueeze(0).to("cuda:0"), avg.unsqueeze(0).to("cuda:0"), pt)
                p1x = float(o1["argmax_norm"][0, 0].item()) * float(it.width)
                p1y = float(o1["argmax_norm"][0, 1].item()) * float(it.height)
                ct, x0, y0 = _crop_lossless(it.image, p1x, p1y, size=crop_size)
                o2 = s2.forward_dict(ct.unsqueeze(0).to("cuda:0"), pt.mean(dim=1))
                px = x0 + float(o2["argmax_norm"][0, 0].item()) * float(crop_size)
                py = y0 + float(o2["argmax_norm"][0, 1].item()) * float(crop_size)
                hit_gt = abs(px - it.gt_x) <= it.gt_w / 2.0 and abs(py - it.gt_y) <= it.gt_h / 2.0
                hit_dec = abs(px - it.decoy_x) <= it.decoy_w / 2.0 and abs(py - it.decoy_y) <= it.decoy_h / 2.0
                hits += int(hit_gt)
                decoys += int(hit_dec)
                errs.append(math.hypot(px - it.gt_x, py - it.gt_y))
        n = len(sub)
        lo, hi = wilson_ci(hits, n)
        es = sorted(errs)
        by_cat[cat] = {
            "n": n,
            "clickable_hit_rate": round(hits / n, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "decoy_hit_rate": round(decoys / n, 4),
            "mean_px": round(sum(errs) / n, 2),
            "median_px": round(es[n // 2], 2),
        }

    tot_hits = sum(int(round(v["clickable_hit_rate"] * v["n"])) for v in by_cat.values())
    tot_n = sum(v["n"] for v in by_cat.values())
    rep = {
        "tier": args.tier,
        "overall_n": tot_n,
        "overall_hit_rate": round(tot_hits / tot_n, 4),
        "overall_ci95": [round(x, 4) for x in wilson_ci(tot_hits, tot_n)],
        "by_category": by_cat,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
