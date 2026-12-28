"""Unit tests for continuous streaming eyes, full-duplex async loops, and equivariant grounder."""

from __future__ import annotations

import time
import unittest

import numpy as np
import torch

from spotless_arms.capture.streaming_eyes import DamageRect, StreamingEyes, compute_diff_damage_rects
from spotless_arms.full_duplex import AgentState, FullDuplexRunner, Kalman2D, TargetLock, fast_ncc_track
from spotless_arms.models.equivariant_grounder import EquivariantDualBranchGrounder


class ContinuousSpotlessTests(unittest.TestCase):
    def test_streaming_eyes_ring_and_damage_routing(self) -> None:
        eyes = StreamingEyes(prefer_shm=False, width=160, height=120)
        f0 = np.zeros((120, 160, 3), dtype=np.uint8)
        m0 = eyes.push_frame(f0)
        self.assertEqual(m0.seq, 1)

        f1 = f0.copy()
        f1[40:60, 80:100] = (255, 0, 0)
        m1 = eyes.push_frame(f1)
        self.assertEqual(m1.seq, 2)

        hit, latest = eyes.damage_intersects_region(1, 75, 35, 30, 30)
        self.assertTrue(hit)
        self.assertEqual(latest, 2)
        miss, _ = eyes.damage_intersects_region(1, 0, 0, 20, 20)
        self.assertFalse(miss)

        patch, x0, y0 = eyes.read_patch(80, 40, 20, 20)
        self.assertEqual(patch.shape, (20, 20, 3))
        self.assertEqual((x0, y0), (80, 40))
        self.assertEqual(int(patch[5, 5, 0]), 255)

    def test_kalman_ncc_and_full_duplex_no_deadlock(self) -> None:
        kf = Kalman2D(10.0, 10.0)
        px, py = kf.predict(0.05)
        self.assertAlmostEqual(px, 10.0, delta=1e-4)
        ux, uy, innov = kf.update(14.0, 12.0, 0.05)
        self.assertGreater(innov, 0.0)
        self.assertGreater(ux, 10.0)

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[40:44, 60:64] = (240, 30, 30)
        tpl = np.full((4, 4, 3), (240, 30, 30), dtype=np.uint8)
        cx, cy, conf = fast_ncc_track(frame[30:60, 50:80], tpl, 50, 30)
        self.assertAlmostEqual(cx, 62.0, delta=0.5)
        self.assertAlmostEqual(cy, 42.0, delta=0.5)
        self.assertGreater(conf, 0.99)

        eyes = StreamingEyes(prefer_shm=False, width=100, height=100)
        eyes.push_frame(frame)
        st = AgentState()
        runner = FullDuplexRunner(
            eyes=eyes,
            state=st,
            cortex_fn=lambda e, s: TargetLock(62.0, 42.0, 4.0, 4.0, template_patch=tpl, version=1),
            spinal_hz=60.0,
        )
        rep = runner.run_for(duration_sec=0.25)
        self.assertGreaterEqual(rep["spinal_ticks"], 5)
        self.assertGreaterEqual(rep["cortex_runs"], 1)

    def test_equivariant_grounder_translation_shift(self) -> None:
        torch.manual_seed(0)
        net = EquivariantDualBranchGrounder(d_model=128, ch=16, embed_dim=32).eval()
        sal = torch.zeros(1, 4, 32, 32)
        avg = torch.zeros(1, 3, 32, 32)
        sal[0, :, 8, 10] = 1.0
        avg[0, :, 8, 10] = 0.8
        hv = torch.randn(1, 128)
        with torch.no_grad():
            o1 = net.forward_dict(sal, avg, hv)
            sal2 = torch.roll(sal, shifts=(4, 6), dims=(2, 3))
            avg2 = torch.roll(avg, shifts=(4, 6), dims=(2, 3))
            o2 = net.forward_dict(sal2, avg2, hv)
        # Verify interior logits are strictly translation-equivariant (ignoring zero-pad borders)
        interior_diff = (o1["logits"][0, 6:20, 6:20] - o2["logits"][0, 10:24, 12:26]).abs().max().item()
        self.assertLess(interior_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
