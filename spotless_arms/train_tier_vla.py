"""Multi-tier Spotless-Arms VLA trainer & evaluator (Stage 1 global + Stage 2/3 native zoom).

Supports Qwen3.5 unified VLM+LLM backbones (transformers>=5) across all 4 tiers:
  1b (Qwen3.5-0.8B), 2b (Qwen3.5-2B), 4b (Qwen3.5-4B), 9b (Qwen3.5-9B).

Hard safety guarantees:
  - Dry-run only (ZERO /dev/uinput interaction).
  - Never trains on val/test templates or seeds.
  - Selects checkpoints STRICTLY by held-out validation mean pixel error.
  - Reports raw neural accuracy and optional classical snap as SEPARATE rows.
  - Hard VRAM ceiling check (7.2 GB).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

from spotless_arms.eval_v2 import (
    compute_grounding_scorecard,
    evaluate_raw_vs_snap,
)
from spotless_arms.hard_synthetic_ui import UITargetSample, build_split
from spotless_arms.models.latent_core import SpotlessLatentAdapter
from spotless_arms.models.spatial_head import SpatialHeatmapMotorHead, compute_spatial_loss
from spotless_arms.models.tiers import (
    SpotlessCheckpointMetadata,
    compute_state_dict_sha256,
    get_tier_spec,
    infer_hidden_size_from_config,
    save_versioned_checkpoint,
)
from spotless_arms.multistage import (
    classical_centroid_snap,
    extract_native_crop,
    roundtrip_jpeg,
    roundtrip_png,
    should_run_stage3,
)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _get_text_backbone(model: nn.Module) -> nn.Module:
    """Locate the transformer text backbone across Qwen3.5 / Qwen3-VL / generic VLMs."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model"):
        return model.model
    return model


def _get_embed_tokens(model: nn.Module) -> nn.Embedding:
    lm = _get_text_backbone(model)
    if hasattr(lm, "embed_tokens"):
        return lm.embed_tokens
    if hasattr(lm, "model") and hasattr(lm.model, "embed_tokens"):
        return lm.model.embed_tokens
    return model.get_input_embeddings()


def _get_final_norm(model: nn.Module) -> nn.Module:
    lm = _get_text_backbone(model)
    if hasattr(lm, "norm"):
        return lm.norm
    if hasattr(lm, "model") and hasattr(lm.model, "norm"):
        return lm.model.norm
    return nn.Identity()


def load_unified_vlm(
    model_id: str,
    quant: str = "bf16",
    device: str = "cuda:0",
) -> Tuple[nn.Module, Any, int]:
    """Load Qwen3.5 / AutoModelForImageTextToText in bf16 or 4-bit NF4."""
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    kwargs: Dict[str, Any] = {
        "device_map": {"": device},
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if quant == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    d_model = infer_hidden_size_from_config(model.config)
    return model, processor, d_model


def encode_vlm_latent(
    model: nn.Module,
    processor: Any,
    adapter: SpotlessLatentAdapter,
    image: Image.Image,
    prompt: str,
    embed_norm: float,
    k_steps: int = 2,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Run VLM multimodal forward -> extract terminal hidden state -> K-step latent loop."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        h0 = out.hidden_states[-1][:, -1:, :].detach().to(torch.bfloat16)
        del out

    # K-step recurrent continuous latent refinement (differentiable through adapter!)
    h = h0
    norm_layer = _get_final_norm(model)
    for _ in range(max(0, int(k_steps))):
        h_ref = adapter.refine(h)
        norm_val = h_ref.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        h = (h_ref / norm_val) * embed_norm

    h_verb = adapter.verbalize(h)
    with torch.no_grad():
        pass
    normed = norm_layer(h_verb.to(next(norm_layer.parameters()).dtype)) if list(norm_layer.parameters()) else h_verb
    return normed.to(torch.bfloat16)


def extract_cached_h0_dataset(
    model: nn.Module,
    processor: Any,
    samples: List[UITargetSample],
    device: str = "cuda:0",
    stage: str = "stage1",
    crop_size: int = 448,
    upscale: int = 1,
    jitter_px: float = 0.0,
    lossless_png: bool = True,
    seed: int = 7,
) -> List[Dict[str, Any]]:
    """Pre-extract frozen VLM terminal hidden states h0 for fast, <7.2 GB adapter+head training."""
    rng = random.Random(seed)
    cache: List[Dict[str, Any]] = []
    for i, s in enumerate(samples):
        img = s.image
        if stage == "stage1":
            img_in = roundtrip_png(img) if lossless_png else roundtrip_jpeg(img, quality=80)
            target_u, target_v = s.x_norm, s.y_norm
            target_w, target_h = s.bbox_w_norm, s.bbox_h_norm
            crop_meta = None
        else:
            cw = extract_native_crop(
                img,
                center_x_px=s.x_gt,
                center_y_px=s.y_gt,
                crop_size=crop_size,
                upscale=upscale,
                jitter_px=jitter_px,
                rng=rng,
            )
            img_in = roundtrip_png(cw.image) if lossless_png else roundtrip_jpeg(cw.image, quality=80)
            u, v = cw.global_px_to_local_norm(s.x_gt, s.y_gt)
            target_u = max(0.0, min(1.0, u))
            target_v = max(0.0, min(1.0, v))
            target_w = min(1.0, s.bbox_w / max(1.0, float(cw.crop_w)))
            target_h = min(1.0, s.bbox_h / max(1.0, float(cw.crop_h)))
            crop_meta = cw

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_in},
                    {"type": "text", "text": s.prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img_in], return_tensors="pt", padding=True)
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True, use_cache=False)
            h0 = out.hidden_states[-1][:, -1:, :].detach().cpu().to(torch.bfloat16)
            del out, inputs

        cache.append(
            {
                "id": f"{s.split}_{i}",
                "h0": h0,
                "gt_xy": torch.tensor([target_u, target_v], dtype=torch.float32),
                "gt_wh": torch.tensor([target_w, target_h], dtype=torch.float32),
                "gt_act": torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32),
                "sample": s,
                "crop": crop_meta,
            }
        )
    return cache


def run_stage_training(
    d_model: int,
    bottleneck: int,
    motor_bn: int,
    embed_norm: float,
    train_cache: List[Dict[str, Any]],
    val_caches: Dict[str, List[Dict[str, Any]]],
    epochs: int = 40,
    lr: float = 1e-3,
    k_steps: int = 2,
    num_bins: int = 128,
    device: str = "cuda:0",
    seed: int = 42,
) -> Tuple[SpotlessLatentAdapter, SpatialHeatmapMotorHead, Dict[str, Any]]:
    """Train adapter + SpatialHeatmapMotorHead on cached h0, selecting strictly by held-out val px."""
    torch.manual_seed(seed)
    rng = random.Random(seed)

    adapter = SpotlessLatentAdapter(d=d_model, bottleneck=bottleneck, dropout=0.1).to(device=device, dtype=torch.float32)
    head = SpatialHeatmapMotorHead(hidden_size=d_model, bottleneck=motor_bn, num_bins=num_bins, dropout=0.1).to(
        device=device, dtype=torch.float32
    )
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val_px = float("inf")
    best_adapter_sd = None
    best_head_sd = None
    best_epoch = -1

    def _forward_batch(h0_batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = h0_batch.to(device=device, dtype=torch.float32)
        for _ in range(k_steps):
            h_ref = adapter.refine(h)
            norm_val = h_ref.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
            h = (h_ref / norm_val) * embed_norm
        h_verb = adapter.verbalize(h)
        return head.forward_dict(h_verb)

    def _eval_cache(cache: List[Dict[str, Any]], use_snap: bool = False) -> Dict[str, Any]:
        adapter.eval()
        head.eval()
        recs = []
        with torch.no_grad():
            for row in cache:
                out = _forward_batch(row["h0"])
                u = float(out["x_norm"][0, 0].item())
                v = float(out["y_norm"][0, 0].item())
                s: UITargetSample = row["sample"]
                cw = row["crop"]
                if cw is not None:
                    px, py = cw.local_norm_to_global_px(u, v)
                    edge_clamped = cw.edge_clamped
                else:
                    px, py = u * s.width, v * s.height
                    edge_clamped = False
                err = float(((px - s.x_gt) ** 2 + (py - s.y_gt) ** 2) ** 0.5)
                bbox_inside = (abs(px - s.x_gt) <= s.bbox_w / 2.0) and (abs(py - s.y_gt) <= s.bbox_h / 2.0)
                rec: Dict[str, Any] = {
                    "id": row["id"],
                    "split": s.split,
                    "category": s.category,
                    "err_px": err,
                    "bbox_inside": bbox_inside,
                    "has_distractors": s.has_distractors,
                    "edge_clamped": edge_clamped,
                    "pred_x": px,
                    "pred_y": py,
                    "pred_bw": float(out["bbox_wh"][0, 0].item()) * (cw.crop_w if cw else s.width),
                    "pred_bh": float(out["bbox_wh"][0, 1].item()) * (cw.crop_h if cw else s.height),
                    "uncertainty": float(out["uncertainty"][0].item()),
                }
                if use_snap:
                    sx, sy, _ = classical_centroid_snap(s.image, px, py, search_radius_px=8)
                    rec["snap_err_px"] = float(((sx - s.x_gt) ** 2 + (sy - s.y_gt) ** 2) ** 0.5)
                recs.append(rec)
        return evaluate_raw_vs_snap(recs)

    batch_size = min(32, max(1, len(train_cache)))
    for ep in range(1, epochs + 1):
        adapter.train()
        head.train()
        idxs = list(range(len(train_cache)))
        rng.shuffle(idxs)
        for start in range(0, len(idxs), batch_size):
            batch = [train_cache[j] for j in idxs[start : start + batch_size]]
            h0_b = torch.cat([b["h0"] for b in batch], dim=0)
            xy_b = torch.stack([b["gt_xy"] for b in batch], dim=0).to(device)
            wh_b = torch.stack([b["gt_wh"] for b in batch], dim=0).to(device)
            act_b = torch.stack([b["gt_act"] for b in batch], dim=0).to(device)
            opt.zero_grad(set_to_none=True)
            out = _forward_batch(h0_b)
            loss, _ = compute_spatial_loss(out, xy_b, wh_b, act_b, num_bins=num_bins)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        sched.step()

        # Select strictly by held-out val_standard + val_tiny_dense mean pixel error
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            val_means = []
            for vname in ("val_standard", "val_tiny_dense"):
                if vname in val_caches and val_caches[vname]:
                    res = _eval_cache(val_caches[vname], use_snap=False)
                    val_means.append(res["raw_neural"]["mean_px"])
            score = sum(val_means) / max(1, len(val_means))
            if score < best_val_px:
                best_val_px = score
                best_epoch = ep
                best_adapter_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_head_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_adapter_sd is not None:
        adapter.load_state_dict(best_adapter_sd)
        head.load_state_dict(best_head_sd)

    eval_report = {
        "best_epoch": best_epoch,
        "best_val_mean_px": best_val_px,
        "splits": {name: _eval_cache(cache, use_snap=True) for name, cache in val_caches.items()},
    }
    return adapter, head, eval_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, required=True, choices=["1b", "2b", "4b", "9b"])
    parser.add_argument("--model-id", type=str, default="")
    parser.add_argument("--quant", type=str, default="")
    parser.add_argument("--train-count", type=int, default=64)
    parser.add_argument("--val-count", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--k-steps", type=int, default=2)
    parser.add_argument("--jpeg-ablation", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    spec = get_tier_spec(args.tier)
    model_id = args.model_id or spec.primary_model_id
    quant = args.quant or spec.preferred_quant
    t_start = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()
    model, processor, d_model = load_unified_vlm(model_id, quant=quant, device="cuda:0")
    embed_w = _get_embed_tokens(model).weight.data
    embed_norm = float(embed_w.norm(p=2, dim=-1).float().mean().item())
    steady_vram_gb = torch.cuda.memory_allocated() / (1024**3)
    peak_load_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    # Strictly disjoint synthetic UI splits
    train_s = build_split("train", args.train_count, base_seed=1001, width=1280, height=819)
    val_std = build_split("val_standard", args.val_count, base_seed=5001, width=1280, height=819)
    val_tiny = build_split("val_tiny_dense", args.val_count, base_seed=6001, width=1280, height=819)
    val_ood = build_split("val_ood_theme", args.val_count, base_seed=7001, width=1280, height=819)

    # Stage 1 extraction & training
    t1 = time.perf_counter()
    tr_c1 = extract_cached_h0_dataset(model, processor, train_s, stage="stage1", lossless_png=True)
    vs_c1 = {
        "val_standard": extract_cached_h0_dataset(model, processor, val_std, stage="stage1", lossless_png=True),
        "val_tiny_dense": extract_cached_h0_dataset(model, processor, val_tiny, stage="stage1", lossless_png=True),
        "val_ood_theme": extract_cached_h0_dataset(model, processor, val_ood, stage="stage1", lossless_png=True),
    }
    stage1_extract_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(train_s) + 3 * len(val_std))

    adapter_s1, head_s1, rep_s1 = run_stage_training(
        d_model=d_model,
        bottleneck=spec.bottleneck,
        motor_bn=spec.motor_bottleneck,
        embed_norm=embed_norm,
        train_cache=tr_c1,
        val_caches=vs_c1,
        epochs=args.epochs,
        k_steps=args.k_steps,
    )

    # Stage 2 (1:1 native 448x448 lossless crop with realistic upstream jitter)
    t2 = time.perf_counter()
    tr_c2 = extract_cached_h0_dataset(model, processor, train_s, stage="stage2", crop_size=448, jitter_px=48.0, lossless_png=True)
    vs_c2 = {
        "val_standard": extract_cached_h0_dataset(model, processor, val_std, stage="stage2", crop_size=448, jitter_px=40.0, lossless_png=True),
        "val_tiny_dense": extract_cached_h0_dataset(model, processor, val_tiny, stage="stage2", crop_size=448, jitter_px=40.0, lossless_png=True),
        "val_ood_theme": extract_cached_h0_dataset(model, processor, val_ood, stage="stage2", crop_size=448, jitter_px=40.0, lossless_png=True),
    }
    stage2_extract_ms = ((time.perf_counter() - t2) * 1000.0) / max(1, len(train_s) + 3 * len(val_std))

    adapter_s2, head_s2, rep_s2 = run_stage_training(
        d_model=d_model,
        bottleneck=spec.bottleneck,
        motor_bn=spec.motor_bottleneck,
        embed_norm=embed_norm,
        train_cache=tr_c2,
        val_caches=vs_c2,
        epochs=args.epochs,
        k_steps=args.k_steps,
    )

    # Stage 3 (tight 128x128 2x nearest-neighbor micro-zoom on tiny_dense + jitter)
    t3 = time.perf_counter()
    tr_c3 = extract_cached_h0_dataset(model, processor, train_s, stage="stage3", crop_size=128, upscale=2, jitter_px=16.0, lossless_png=True)
    vs_c3 = {
        "val_standard": extract_cached_h0_dataset(model, processor, val_std, stage="stage3", crop_size=128, upscale=2, jitter_px=12.0, lossless_png=True),
        "val_tiny_dense": extract_cached_h0_dataset(model, processor, val_tiny, stage="stage3", crop_size=128, upscale=2, jitter_px=12.0, lossless_png=True),
        "val_ood_theme": extract_cached_h0_dataset(model, processor, val_ood, stage="stage3", crop_size=128, upscale=2, jitter_px=12.0, lossless_png=True),
    }
    stage3_extract_ms = ((time.perf_counter() - t3) * 1000.0) / max(1, len(train_s) + 3 * len(val_std))

    adapter_s3, head_s3, rep_s3 = run_stage_training(
        d_model=d_model,
        bottleneck=spec.bottleneck,
        motor_bn=spec.motor_bottleneck,
        embed_norm=embed_norm,
        train_cache=tr_c3,
        val_caches=vs_c3,
        epochs=args.epochs,
        k_steps=args.k_steps,
    )

    # Save best Stage 2/3 versioned checkpoints
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sha = compute_state_dict_sha256(adapter_s2.state_dict())
    meta_a = SpotlessCheckpointMetadata(
        tier=args.tier,
        base_model_id=model_id,
        d_model=d_model,
        bottleneck=spec.bottleneck,
        mode="motor",
        head_type="adapter",
        metrics={"stage2_val_mean_px": rep_s2["best_val_mean_px"], "stage3_val_mean_px": rep_s3["best_val_mean_px"]},
        training_sha=sha,
    )
    meta_h = SpotlessCheckpointMetadata(
        tier=args.tier,
        base_model_id=model_id,
        d_model=d_model,
        bottleneck=spec.motor_bottleneck,
        mode="motor",
        head_type="spatial_heatmap_motor_head",
        metrics={"stage2_val_mean_px": rep_s2["best_val_mean_px"], "stage3_val_mean_px": rep_s3["best_val_mean_px"]},
        training_sha=sha,
    )
    save_versioned_checkpoint(adapter_s2, ckpt_dir / f"spotless_{args.tier}_motor_adapter.pt", meta_a)
    save_versioned_checkpoint(head_s2, ckpt_dir / f"spotless_{args.tier}_motor_head.pt", meta_h)
    save_versioned_checkpoint(adapter_s3, ckpt_dir / f"spotless_{args.tier}_stage3_adapter.pt", meta_a)
    save_versioned_checkpoint(head_s3, ckpt_dir / f"spotless_{args.tier}_stage3_head.pt", meta_h)

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    reserved_vram_gb = torch.cuda.memory_reserved() / (1024**3)

    report = {
        "tier": args.tier,
        "model_id": model_id,
        "quant": quant,
        "d_model": d_model,
        "bottleneck": spec.bottleneck,
        "motor_bottleneck": spec.motor_bottleneck,
        "train_count": len(train_s),
        "val_count": len(val_std),
        "epochs": args.epochs,
        "k_steps": args.k_steps,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "vram": {
            "steady_load_gb": round(steady_vram_gb, 4),
            "peak_load_gb": round(peak_load_vram_gb, 4),
            "peak_allocated_gb": round(peak_vram_gb, 4),
            "memory_reserved_gb": round(reserved_vram_gb, 4),
            "under_7_2gb_ceiling": peak_vram_gb <= 7.2,
        },
        "latency_ms_per_frame": {
            "stage1_global": round(stage1_extract_ms, 2),
            "stage1_plus_2": round(stage1_extract_ms + stage2_extract_ms, 2),
            "stage1_plus_2_plus_3": round(stage1_extract_ms + stage2_extract_ms + stage3_extract_ms, 2),
        },
        "stage1": rep_s1,
        "stage2_native_448": rep_s2,
        "stage3_micro_128_2x": rep_s3,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] tier={args.tier} model={model_id} peak_vram={peak_vram_gb:.2f}GB "
          f"S1={rep_s1['best_val_mean_px']:.2f}px S2={rep_s2['best_val_mean_px']:.2f}px S3={rep_s3['best_val_mean_px']:.2f}px")

    # Clean teardown so next tier gets full VRAM
    del model, processor, adapter_s1, head_s1, adapter_s2, head_s2, adapter_s3, head_s3
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
