"""Unit tests for Phase 1 & Phase 2 Spotless-Arms modules (CPU/GPU-safe, zero uinput)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from spotless_arms.eval_v2 import (
    check_stop_condition_a_arms,
    compute_grounding_scorecard,
    evaluate_raw_vs_snap,
)
from spotless_arms.hard_synthetic_ui import build_split
from spotless_arms.models.latent_core import (
    DualModeAdapterBank,
    SpotlessLatentAdapter,
    load_spotless_adapter,
)
from spotless_arms.models.spatial_head import (
    SpatialHeatmapMotorHead,
    compute_spatial_loss,
    wing_loss,
)
from spotless_arms.models.tiers import (
    SCHEMA_VERSION,
    SpotlessCheckpointMetadata,
    default_bottleneck_for_dim,
    get_tier_spec,
    infer_hidden_size_from_config,
    load_versioned_checkpoint,
    save_versioned_checkpoint,
)
from spotless_arms.multistage import (
    classical_centroid_snap,
    extract_native_crop,
    roundtrip_jpeg,
    roundtrip_png,
    should_run_stage3,
)


class TiersAndMultistageTests(unittest.TestCase):
    def test_tier_registry_and_aliases(self) -> None:
        self.assertEqual(get_tier_spec("1b").d_model, 1024)
        self.assertEqual(get_tier_spec("2b").d_model, 2048)
        self.assertEqual(get_tier_spec("4b").d_model, 2560)
        self.assertEqual(get_tier_spec("9b").d_model, 4096)
        self.assertEqual(get_tier_spec("7-9b").key, "9b")
        self.assertEqual(get_tier_spec("legacy").d_model, 3584)
        self.assertEqual(default_bottleneck_for_dim(3584), 448)

        class _Cfg:
            class text_config:
                hidden_size = 2560

        self.assertEqual(infer_hidden_size_from_config(_Cfg()), 2560)

    def test_versioned_and_legacy_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Legacy raw state_dict
            legacy_adapter = SpotlessLatentAdapter(d=3584, bottleneck=448).eval()
            legacy_path = Path(tmp) / "legacy.pt"
            torch.save(legacy_adapter.state_dict(), legacy_path)

            x = torch.randn(1, 1, 3584)
            with torch.no_grad():
                expected = legacy_adapter.verbalize(legacy_adapter.refine(x))

            loaded_legacy, _, meta_legacy = load_spotless_adapter(
                adapter_path=str(legacy_path),
                device="cpu",
                dtype=torch.float32,
                return_metadata=True,
            )
            with torch.no_grad():
                actual = loaded_legacy.verbalize(loaded_legacy.refine(x))
            self.assertEqual(meta_legacy.schema_version, 1)
            self.assertEqual(meta_legacy.d_model, 3584)
            self.assertEqual(meta_legacy.bottleneck, 448)
            self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

            # 2. v2 versioned checkpoint for 2B tier
            a2b = SpotlessLatentAdapter(d=2048, bottleneck=256).eval()
            v2_path = Path(tmp) / "spotless_2b_reason.pt"
            meta = SpotlessCheckpointMetadata(
                tier="2b",
                base_model_id="Qwen/Qwen3.5-2B",
                d_model=2048,
                bottleneck=256,
                mode="reason",
                head_type="adapter",
            )
            save_versioned_checkpoint(a2b, v2_path, meta)

            sd_v2, meta_v2 = load_versioned_checkpoint(v2_path)
            self.assertEqual(meta_v2.schema_version, SCHEMA_VERSION)
            self.assertEqual(meta_v2.tier, "2b")
            self.assertEqual(meta_v2.mode, "reason")
            self.assertEqual(tuple(sd_v2["refiner.0.weight"].shape), (256, 2048))

    def test_dual_mode_adapter_bank_pointer_swap(self) -> None:
        m = SpotlessLatentAdapter(d=1024, bottleneck=128)
        r = SpotlessLatentAdapter(d=1024, bottleneck=128)
        bank = DualModeAdapterBank(motor_adapter=m, reason_adapter=r, active_mode="motor")
        self.assertIs(bank.current(), m)
        self.assertIs(bank.set_mode("reason"), r)
        self.assertEqual(bank.active_mode, "reason")
        self.assertIs(bank.set_mode("motor"), m)

    def test_spatial_heatmap_head_and_wing_loss(self) -> None:
        head = SpatialHeatmapMotorHead(hidden_size=1024, bottleneck=128, num_bins=64)
        h = torch.randn(4, 1, 1024)
        out = head.forward_dict(h)
        self.assertEqual(tuple(out["motor_vec"].shape), (4, 6))
        self.assertEqual(tuple(out["bbox_wh"].shape), (4, 2))
        self.assertTrue((out["coords"] >= 0.0).all() and (out["coords"] <= 1.0).all())

        gt_xy = torch.rand(4, 2)
        gt_wh = torch.rand(4, 2) * 0.1
        gt_act = torch.randint(0, 2, (4, 4)).float()
        loss, parts = compute_spatial_loss(out, gt_xy, gt_wh, gt_act, num_bins=64)
        loss.backward()
        self.assertGreater(parts["total"], 0.0)
        self.assertTrue(wing_loss(gt_xy, gt_xy).item() < 1e-6)

    def test_multistage_crop_and_classical_snap(self) -> None:
        img = Image.new("RGB", (600, 400), color=(20, 20, 20))
        draw = ImageDraw.Draw(img)
        draw.rectangle([100, 120, 116, 136], fill=(240, 240, 240))

        png_img = roundtrip_png(img)
        jpg_img = roundtrip_jpeg(img, quality=80)
        self.assertEqual(png_img.size, img.size)
        self.assertEqual(jpg_img.size, img.size)

        cw = extract_native_crop(img, 10, 10, crop_size=128, upscale=2)
        self.assertTrue(cw.edge_clamped)
        self.assertEqual(cw.image.size, (256, 256))
        gx, gy = cw.local_norm_to_global_px(0.5, 0.5)
        u, v = cw.global_px_to_local_norm(gx, gy)
        self.assertAlmostEqual(u, 0.5, places=5)
        self.assertAlmostEqual(v, 0.5, places=5)

        self.assertTrue(should_run_stage3(16.0, 16.0, uncertainty=0.1))
        self.assertFalse(should_run_stage3(100.0, 40.0, uncertainty=0.2))

        sx, sy, did_snap = classical_centroid_snap(img, 106.0, 126.0, search_radius_px=12)
        self.assertTrue(did_snap)
        self.assertAlmostEqual(sx, 108.0, delta=0.5)
        self.assertAlmostEqual(sy, 128.0, delta=0.5)

    def test_hard_synthetic_ui_splits_and_eval_v2(self) -> None:
        train = build_split("train", 6, base_seed=42, width=640, height=400)
        std = build_split("val_standard", 4, base_seed=42, width=640, height=400)
        tiny = build_split("val_tiny_dense", 6, base_seed=42, width=640, height=400)
        ood = build_split("val_ood_theme", 4, base_seed=42, width=640, height=400)
        self.assertEqual(len(train) + len(std) + len(tiny) + len(ood), 20)
        for s in tiny:
            self.assertLessEqual(s.bbox_w, 24.0)
            self.assertLessEqual(s.bbox_h, 24.0)
            self.assertNotEqual(s.prompt, "")

        recs = [
            {"id": i, "split": "val_standard", "category": "button", "err_px": 0.2, "snap_err_px": 0.1, "bbox_inside": True}
            for i in range(10)
        ]
        res = evaluate_raw_vs_snap(recs)
        self.assertIn("raw_neural", res)
        self.assertIn("classical_snap_separate", res)
        self.assertEqual(res["raw_neural"]["exact_0px_rate"], 1.0)
        self.assertTrue(check_stop_condition_a_arms(res["raw_neural"], res["raw_neural"]))

        bad_card = compute_grounding_scorecard(
            [{"id": 1, "split": "val_tiny_dense", "category": "tray_icon", "err_px": 18.0, "stage1_err_px": 250.0, "bbox_inside": False}]
        )
        self.assertEqual(bad_card["failure_taxonomy_top_worst"]["stage1_miss"], 1)
        self.assertFalse(check_stop_condition_a_arms(res["raw_neural"], bad_card))


if __name__ == "__main__":
    unittest.main()
