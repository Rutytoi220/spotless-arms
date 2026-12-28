"""Evaluate open-weight GUI-grounding teacher (GUI-G2-3B / Qwen3-VL-4B) on frozen ScreenSpot-Pro slice.

Runs strictly in 4-bit NF4 (or bf16) under 7.2 GB VRAM on the exact SAME frozen
`data/screenspot_pro_eval/` items saved by `screenspot_pro_eval.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig

from spotless_arms.realistic_desktop_bench import wilson_ci
from spotless_arms.screenspot_pro_eval import _TARGET_ANNS

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _load_frozen_items(cache_dir: str, limit: int) -> List[Dict[str, Any]]:
    ids_path = Path("reports/screenspot_pro_eval_ids.json")
    want = set(json.loads(ids_path.read_text(encoding="utf-8"))) if ids_path.is_file() else set()
    items: List[Dict[str, Any]] = []
    for ann_rel in _TARGET_ANNS:
        p = Path(cache_dir) / ann_rel
        if not p.is_file():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        for r in rows:
            rid = str(r.get("id", r["img_filename"]))
            if want and rid not in want:
                continue
            img_p = Path(cache_dir) / "images" / r["img_filename"]
            if not img_p.is_file():
                continue
            items.append(
                {
                    "id": rid,
                    "app": p.stem,
                    "ui_type": str(r.get("ui_type", "unknown")).lower(),
                    "instruction": str(r.get("instruction", "")),
                    "bbox": r["bbox"],
                    "img_path": str(img_p),
                }
            )
    return items[:limit] if limit > 0 else items


def _parse_xy(text: str, fw: int, fh: int, in_w: int, in_h: int) -> Optional[Tuple[float, float]]:
    """Parse (x, y) or [x1, y1, x2, y2] from teacher output.
    Qwen2.5-VL / GUI-G2 outputs absolute pixels in the *resized* input image `(in_w, in_h)`.
    """
    m4 = re.search(r"[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]", text)
    if m4:
        x1, y1, x2, y2 = [float(m4.group(i)) for i in range(1, 5)]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if max(x1, y1, x2, y2) <= 1.01:
            return cx * fw, cy * fh
        return (cx / max(1.0, float(in_w))) * fw, (cy / max(1.0, float(in_h))) * fh
    m2 = re.search(r"[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]", text)
    if m2:
        x, y = float(m2.group(1)), float(m2.group(2))
        if max(x, y) <= 1.01:
            return x * fw, y * fh
        return (x / max(1.0, float(in_w))) * fw, (y / max(1.0, float(in_h))) * fh
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="inclusionAI/GUI-G2-3B")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--quant", type=str, default="nf4", choices=["nf4", "bf16"])
    parser.add_argument("--max-img-dim", type=int, default=1280)
    parser.add_argument("--out-json", type=str, default="reports/teacher_guig2_3b_screenspot.json")
    args = parser.parse_args()

    items = _load_frozen_items("data/screenspot_pro_eval", args.limit)
    print(f"[TEACHER] model={args.model_id} quant={args.quant} n={len(items)}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16) if args.quant == "nf4" else None

    if "qwen3-vl" in args.model_id.lower() or "qwen3_vl" in args.model_id.lower():
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls

    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    model = ModelCls.from_pretrained(
        args.model_id,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    ).eval()

    hits, parsed, text_ok, text_n, icon_ok, icon_n = 0, 0, 0, 0, 0, 0
    errs, ms_list = [], []
    for idx, it in enumerate(items):
        img = Image.open(it["img_path"]).convert("RGB")
        fw, fh = img.size
        # Downscale oversized 4K screenshots strictly to fit < 7.2 GB VRAM safely
        if max(fw, fh) > args.max_img_dim:
            sc = args.max_img_dim / float(max(fw, fh))
            img_in = img.resize((max(32, int(fw * sc)), max(32, int(fh * sc))), Image.BICUBIC)
        else:
            img_in = img

        prompt = (
            f"Locate the UI element: \"{it['instruction']}\". "
            "Output ONLY its bounding box [x1, y1, x2, y2]."
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": img_in}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img_in], return_tensors="pt").to("cuda:0")

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        ms_list.append((time.perf_counter() - t0) * 1000.0)
        gen = out[0, inputs["input_ids"].shape[1] :]
        raw = processor.decode(gen, skip_special_tokens=True).strip()
        xy = _parse_xy(raw, fw, fh, img_in.width, img_in.height)

        x0b, y0b, x1b, y1b = [float(v) for v in it["bbox"]]
        gt_cx, gt_cy = (x0b + x1b) / 2.0, (y0b + y1b) / 2.0
        inside = False
        if xy is not None:
            parsed += 1
            px, py = xy
            inside = (x0b <= px <= x1b) and (y0b <= py <= y1b)
            errs.append(math.hypot(px - gt_cx, py - gt_cy))
        hits += int(inside)
        if it["ui_type"] == "text":
            text_n += 1; text_ok += int(inside)
        else:
            icon_n += 1; icon_ok += int(inside)
        if (idx + 1) % 10 == 0 or idx < 3:
            print(f"  [{idx+1:3d}/{len(items)}] hit={hits/(idx+1):.3f} ok={inside} pred={xy} gt={[round(x0b), round(y0b), round(x1b), round(y1b)]} raw={raw[:36]!r}", flush=True)

    n = max(1, len(items))
    es = sorted(errs) if errs else [0.0]
    rep = {
        "model_id": args.model_id,
        "quant": args.quant,
        "max_img_dim": args.max_img_dim,
        "n": len(items),
        "parsed_rate": round(parsed / n, 4),
        "overall_hit": round(hits / n, 4),
        "overall_ci95": [round(x, 4) for x in wilson_ci(hits, n)],
        "text_hit": round(text_ok / max(1, text_n), 4),
        "text_n": text_n,
        "icon_hit": round(icon_ok / max(1, icon_n), 4),
        "icon_n": icon_n,
        "mean_px": round(sum(errs) / max(1, len(errs)), 1),
        "median_px": round(es[len(es) // 2], 1),
        "mean_latency_ms": round(sum(ms_list) / n, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 4),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
