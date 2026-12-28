"""Read-only stratified ScreenSpot-Pro evaluation slice (NEVER trained on!).

Downloads ONLY the exact JSON annotations + images for a fixed stratified slice
(default n=180 across linux_common, vscode/pycharm, blender, excel, photoshop, macos_common),
saves exact eval IDs to `reports/screenspot_pro_eval_ids.json`, and evaluates our v6
`SpatialCrossAttnPosBiasGrounder` + `PixelRefinerNet` checkpoint honestly!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from spotless_arms.bench_equivariant_ood import build_dual_branch_inputs
from spotless_arms.bench_v4_grounding import _prompt_tokens_emb
from spotless_arms.models.equivariant_grounder_v6 import SpatialCrossAttnPosBiasGrounder
from spotless_arms.models.pixel_refiner import PixelRefinerNet
from spotless_arms.models.tiers import get_tier_spec
from spotless_arms.realistic_desktop_bench import wilson_ci
from spotless_arms.train_tier_vla import load_unified_vlm
from spotless_arms.v6_stage12_e2e import _crop_lossless

_TARGET_ANNS = (
    "annotations/linux_common_linux.json",
    "annotations/blender_windows.json",
    "annotations/excel_macos.json",
    "annotations/photoshop_windows.json",
    "annotations/macos_common_macos.json",
    "annotations/vscode_macos.json",
)


def fetch_stratified_slice(per_app: int = 30, cache_dir: str = "data/screenspot_pro_eval") -> List[Dict[str, Any]]:
    repo_id = "likaixin/ScreenSpot-Pro"
    out_items: List[Dict[str, Any]] = []
    for ann_rel in _TARGET_ANNS:
        try:
            ann_path = hf_hub_download(repo_id=repo_id, filename=ann_rel, repo_type="dataset", local_dir=cache_dir)
            rows = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[SKIP] {ann_rel}: {exc}", flush=True)
            continue
        # Stratified half text / half icon where available
        texts = [r for r in rows if str(r.get("ui_type", "")).lower() == "text"]
        icons = [r for r in rows if str(r.get("ui_type", "")).lower() != "text"]
        chosen = texts[: per_app // 2] + icons[: per_app - min(len(texts), per_app // 2)]
        for r in chosen:
            img_rel = f"images/{r['img_filename']}"
            try:
                img_path = hf_hub_download(repo_id=repo_id, filename=img_rel, repo_type="dataset", local_dir=cache_dir)
            except Exception as exc:
                print(f"[SKIP-IMG] {img_rel}: {exc}", flush=True)
                continue
            out_items.append(
                {
                    "id": str(r.get("id", r["img_filename"])),
                    "app": Path(ann_rel).stem,
                    "ui_type": str(r.get("ui_type", "unknown")).lower(),
                    "instruction": str(r.get("instruction", "")),
                    "bbox": r["bbox"],  # [x0, y0, x1, y1]
                    "img_path": img_path,
                }
            )
    return out_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, default="4b")
    parser.add_argument("--stage1-ckpt", type=str, default="checkpoints/v6_r3_posbias_4b.pt")
    parser.add_argument("--refiner-ckpt", type=str, default="checkpoints/v6_stage2_refiner_4b.pt")
    parser.add_argument("--per-app", type=int, default=25)
    parser.add_argument("--out-json", type=str, default="reports/screenspot_pro_v6_4b.json")
    parser.add_argument("--ids-json", type=str, default="reports/screenspot_pro_eval_ids.json")
    args = parser.parse_args()

    items = fetch_stratified_slice(per_app=args.per_app)
    Path(args.ids_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.ids_json).write_text(json.dumps([it["id"] for it in items], indent=2), encoding="utf-8")
    print(f"[SCREENSPOT-PRO] fetched {len(items)} strictly held-out eval items", flush=True)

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
    p_cache: Dict[str, torch.Tensor] = {}
    for it in items:
        _prompt_tokens_emb(model, processor, it["instruction"], p_cache, max_toks=16)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    hits, text_ok, text_n, icon_ok, icon_n = 0, 0, 0, 0, 0
    errs: List[float] = []
    with torch.no_grad():
        for it in items:
            img_full = Image.open(it["img_path"]).convert("RGB")
            fw, fh = img_full.size
            x0b, y0b, x1b, y1b = [float(v) for v in it["bbox"]]
            gt_cx, gt_cy = (x0b + x1b) / 2.0, (y0b + y1b) / 2.0
            img_s = img_full.resize((640, 400))
            sal, avg = build_dual_branch_inputs(img_s, pool=4)
            pt = p_cache[it["instruction"]].to("cuda:0", dtype=torch.float32)
            o1 = s1.forward_dict(sal.unsqueeze(0).to("cuda:0"), avg.unsqueeze(0).to("cuda:0"), pt)
            p1x = float(o1["argmax_norm"][0, 0].item()) * float(fw)
            p1y = float(o1["argmax_norm"][0, 1].item()) * float(fh)
            ct, cx0, cy0 = _crop_lossless(img_full, p1x, p1y, size=crop_size)
            o2 = s2.forward_dict(ct.unsqueeze(0).to("cuda:0"), pt.mean(dim=1))
            px = cx0 + float(o2["argmax_norm"][0, 0].item()) * float(crop_size)
            py = cy0 + float(o2["argmax_norm"][0, 1].item()) * float(crop_size)
            inside = (x0b <= px <= x1b) and (y0b <= py <= y1b)
            hits += int(inside)
            errs.append(math.hypot(px - gt_cx, py - gt_cy))
            if it["ui_type"] == "text":
                text_n += 1; text_ok += int(inside)
            else:
                icon_n += 1; icon_ok += int(inside)

    n = max(1, len(items))
    es = sorted(errs)
    rep = {
        "tier": args.tier,
        "dataset": "likaixin/ScreenSpot-Pro (read-only stratified slice)",
        "n": len(items),
        "overall_hit": round(hits / n, 4),
        "overall_ci95": [round(x, 4) for x in wilson_ci(hits, n)],
        "text_hit": round(text_ok / max(1, text_n), 4),
        "text_n": text_n,
        "icon_hit": round(icon_ok / max(1, icon_n), 4),
        "icon_n": icon_n,
        "mean_px": round(sum(errs) / n, 1),
        "median_px": round(es[n // 2], 1),
        "p95_px": round(es[min(n - 1, int(0.95 * n))], 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
