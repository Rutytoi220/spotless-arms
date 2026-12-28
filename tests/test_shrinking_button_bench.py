"""Unit tests for the Progressive Shrinking-Button Benchmark (20px -> 10px -> 5px -> 2px -> 1px)."""

from __future__ import annotations

import unittest

from spotless_arms.shrinking_button_bench import (
    build_stage3_micro_crop,
    generate_shrinking_button_scene,
    run_shrinking_button_ladder,
    verify_rendered_button_px,
)


class ShrinkingButtonBenchTests(unittest.TestCase):
    def test_exact_physical_pixel_rendering_all_sizes(self) -> None:
        for sz in (20, 10, 5, 2, 1):
            scene = generate_shrinking_button_scene(button_size_px=sz, seed=900_000 + sz, split="test_ood")
            bg = (244, 246, 250) if scene.theme_name == "light_clean" else (28, 24, 22)
            ver = verify_rendered_button_px(scene.image, scene.target, bg)
            self.assertTrue(ver["exact_size_verified"], f"Failed exact pixel verification at {sz}px: {ver}")
            self.assertGreaterEqual(len(scene.all_buttons), 6)

    def test_tight_stage3_nearest_upscale(self) -> None:
        scene = generate_shrinking_button_scene(button_size_px=2, seed=900_123, split="test_ood")
        cw, crop_sz, upscale = build_stage3_micro_crop(scene.image, scene.target.cx, scene.target.cy, 2)
        self.assertEqual((crop_sz, upscale), (32, 8))
        self.assertEqual(cw.image.size, (256, 256))

        cw5, crop_sz5, upscale5 = build_stage3_micro_crop(scene.image, scene.target.cx, scene.target.cy, 5)
        self.assertEqual((crop_sz5, upscale5), (64, 4))
        self.assertEqual(cw5.image.size, (256, 256))

    def test_oracle_unlocks_bonus_1px_level(self) -> None:
        rep = run_shrinking_button_ladder(
            lambda s: (s.target.cx, s.target.cy, {"used_stage3": True, "stage1_err_px": 0.0}),
            samples_per_level=4,
            include_bonus_if_ready=True,
        )
        self.assertIn("20px", rep["levels"])
        self.assertIn("2px", rep["levels"])
        self.assertIn("1px", rep["levels"])
        self.assertEqual(rep["levels"]["2px"]["raw_neural"]["bbox_inside_rate"], 1.0)
        self.assertEqual(rep["levels"]["2px"]["raw_neural"]["exact_0px_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
