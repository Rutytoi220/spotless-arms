"""Unit tests for Zelyr Spotless multi-tier registry & dual-adapter dry-run planner."""

from __future__ import annotations

import os
import unittest

from spotless_tiers import (
    resolve_spotless_runtime_config,
    resolve_spotless_tier,
    run_dual_mode_planner_dry_run,
    switch_vla_mode,
)


class _MockDualVLA:
    def __init__(self) -> None:
        self.active_mode = "motor"
        self.switches = []

    def set_mode(self, mode: str) -> None:
        self.switches.append((self.active_mode, mode))
        self.active_mode = mode


class SpotlessTiersIntegrationTests(unittest.TestCase):
    def test_all_four_tiers_and_legacy(self) -> None:
        self.assertEqual(resolve_spotless_tier("1b").d_model, 1024)
        self.assertEqual(resolve_spotless_tier("2b").d_model, 2048)
        self.assertEqual(resolve_spotless_tier("4b").d_model, 2560)
        self.assertEqual(resolve_spotless_tier("9b").d_model, 4096)
        self.assertEqual(resolve_spotless_tier("7-9b").key, "9b")
        self.assertEqual(resolve_spotless_tier("legacy").d_model, 3584)
        self.assertEqual(resolve_spotless_tier("legacy").bottleneck, 448)

    def test_env_config_degrades_gracefully_without_weights(self) -> None:
        old_tier = os.environ.get("SPOTLESS_TIER")
        old_motor = os.environ.get("SPOTLESS_MOTOR_CKPT")
        try:
            os.environ["SPOTLESS_TIER"] = "4b"
            os.environ["SPOTLESS_MOTOR_CKPT"] = "/nonexistent/path/motor.pt"
            cfg = resolve_spotless_runtime_config()
            self.assertEqual(cfg["tier"], "4b")
            self.assertEqual(cfg["d_model"], 2560)
            self.assertIsNone(cfg["motor_ckpt"])
        finally:
            if old_tier is None:
                os.environ.pop("SPOTLESS_TIER", None)
            else:
                os.environ["SPOTLESS_TIER"] = old_tier
            if old_motor is None:
                os.environ.pop("SPOTLESS_MOTOR_CKPT", None)
            else:
                os.environ["SPOTLESS_MOTOR_CKPT"] = old_motor

    def test_50_tick_dry_run_planner_and_mode_switching(self) -> None:
        vla = _MockDualVLA()
        self.assertEqual(switch_vla_mode(vla, "reason"), "reason")

        def _step(model, tick, mode):
            if mode == "motor" and tick == 15:
                return {"done_logit": 2.0}  # trigger replan on tick 16
            return {"done_logit": -2.0}

        res = run_dual_mode_planner_dry_run(
            vla=vla,
            instruction="open terminal and check status",
            max_ticks=50,
            replan_every=10,
            step_fn=_step,
        )
        self.assertEqual(res["ticks"], 50)
        self.assertTrue(res["dry_run"])
        self.assertGreater(res["mode_counts"]["reason"], 1)
        self.assertGreater(res["mode_counts"]["motor"], 30)
        self.assertGreater(res["num_transitions"], 2)


if __name__ == "__main__":
    unittest.main()
