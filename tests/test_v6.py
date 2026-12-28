"""Unit tests for Spotless-Arms v6 SpatialCrossAttnPosBiasGrounder."""

from __future__ import annotations

import unittest

import torch

from spotless_arms.models.equivariant_grounder_v6 import SpatialCrossAttnPosBiasGrounder


class SpotlessV6Tests(unittest.TestCase):
    def test_pos_bias_starts_zero_equivariant_and_is_differentiable(self) -> None:
        torch.manual_seed(0)
        net = SpatialCrossAttnPosBiasGrounder(d_model=64, ch=16, embed_dim=32, num_heads=4, padding_mode="replicate").eval()
        sal = torch.zeros(1, 4, 32, 32)
        avg = torch.zeros(1, 3, 32, 32)
        sal[0, :, 8, 10] = 1.0
        avg[0, :, 8, 10] = 0.8
        ptoks = torch.randn(1, 6, 64)
        with torch.no_grad():
            o1 = net.forward_dict(sal, avg, ptoks)
            self.assertEqual(tuple(o1["pos_bias"].shape), (1, 32, 32))
            self.assertAlmostEqual(float(o1["pos_bias"].abs().max().item()), 0.0, delta=1e-6)
            sal2 = torch.roll(sal, shifts=(4, 6), dims=(2, 3))
            avg2 = torch.roll(avg, shifts=(4, 6), dims=(2, 3))
            o2 = net.forward_dict(sal2, avg2, ptoks)
            interior_diff = (o1["logits"][0, 6:20, 6:20] - o2["logits"][0, 10:24, 12:26]).abs().max().item()
            self.assertLess(interior_diff, 1e-4)

        # Verify pos_head receives gradients during training
        net.train()
        out = net.forward_dict(sal, avg, ptoks)
        loss = out["logits"].sum()
        loss.backward()
        self.assertIsNotNone(net.pos_head[-1].weight.grad)


if __name__ == "__main__":
    unittest.main()
