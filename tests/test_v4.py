"""Unit tests for Spotless-Arms v4 upgrades."""

from __future__ import annotations

import unittest

import torch

from spotless_arms.composable_desktop_bench import TRAIN_FAMILIES, UNSEEN_FAMILIES, build_composable_split
from spotless_arms.models.equivariant_grounder_v4 import (
    SpatialCrossAttnDualGrounder,
    compute_adaptive_gaussian_loss,
)


class SpotlessV4Tests(unittest.TestCase):
    def test_composable_splits_disjoint(self) -> None:
        self.assertEqual(len(TRAIN_FAMILIES), 20)
        self.assertEqual(len(UNSEEN_FAMILIES), 4)
        self.assertEqual(len(set(TRAIN_FAMILIES) & set(UNSEEN_FAMILIES)), 0)
        tr = build_composable_split("train", 4)
        un = build_composable_split("test_unseen", 4)
        self.assertEqual(len(tr), 4)
        self.assertEqual(len(un), 4)
        self.assertTrue(all(s.archetype in TRAIN_FAMILIES for s in tr))
        self.assertTrue(all(s.archetype in UNSEEN_FAMILIES for s in un))

    def test_spatial_cross_attn_joint_shift_equivariance(self) -> None:
        torch.manual_seed(0)
        net = SpatialCrossAttnDualGrounder(d_model=64, ch=16, embed_dim=32, num_heads=4, padding_mode="replicate").eval()
        sal = torch.zeros(1, 4, 32, 32)
        avg = torch.zeros(1, 3, 32, 32)
        sal[0, :, 8, 10] = 1.0
        avg[0, :, 8, 10] = 0.8
        ptoks = torch.randn(1, 6, 64)
        pmask = torch.ones(1, 6, dtype=torch.bool)
        with torch.no_grad():
            o1 = net.forward_dict(sal, avg, ptoks, pmask)
            sal2 = torch.roll(sal, shifts=(4, 6), dims=(2, 3))
            avg2 = torch.roll(avg, shifts=(4, 6), dims=(2, 3))
            o2 = net.forward_dict(sal2, avg2, ptoks, pmask)
        p1 = o1["argmax_norm"][0].tolist()
        p2 = o2["argmax_norm"][0].tolist()
        self.assertAlmostEqual((p2[0] - p1[0]) * 32.0, 6.0, delta=0.5)
        self.assertAlmostEqual((p2[1] - p1[1]) * 32.0, 4.0, delta=0.5)
        # Interior heatmap values should be nearly identical (zero border artifact inside!)
        interior_diff = (o1["logits"][0, 6:20, 6:20] - o2["logits"][0, 10:24, 12:26]).abs().max().item()
        self.assertLess(interior_diff, 1e-4)

    def test_adaptive_gaussian_loss_scales_with_bbox(self) -> None:
        logits = torch.zeros(2, 32, 32, requires_grad=True)
        probs = torch.softmax(logits.reshape(2, -1), dim=-1).reshape(2, 32, 32)
        out = {
            "logits": logits,
            "probs": probs,
            "coords": torch.full((2, 2), 0.5),
        }
        gt_xy = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        gt_wh_small = torch.tensor([[2.0 / 640.0, 2.0 / 400.0], [2.0 / 640.0, 2.0 / 400.0]])
        gt_wh_large = torch.tensor([[80.0 / 640.0, 40.0 / 400.0], [80.0 / 640.0, 40.0 / 400.0]])
        l_small, d_small = compute_adaptive_gaussian_loss(out, gt_xy, gt_wh_small)
        l_large, d_large = compute_adaptive_gaussian_loss(out, gt_xy, gt_wh_large)
        self.assertTrue(torch.isfinite(l_small))
        self.assertTrue(torch.isfinite(l_large))
        # Large box has more coverage mass on uniform probs -> lower coverage loss!
        self.assertLess(d_large["loss_cov"], d_small["loss_cov"])


if __name__ == "__main__":
    unittest.main()
