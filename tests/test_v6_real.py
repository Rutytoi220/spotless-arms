"""Unit tests for v6-real modules: hover_probe, atspi_grounder, affordance_stress_bench."""

from __future__ import annotations

import unittest

import numpy as np

from spotless_arms.affordance_stress_bench import build_affordance_suite
from spotless_arms.atspi_grounder import query_atspi
from spotless_arms.hover_probe import AffordanceCache, compute_dhash, detect_hover_reaction, probe_candidates_dry_run


class V6RealTests(unittest.TestCase):
    def test_hover_probe_cache_and_diff(self) -> None:
        a = np.full((32, 32, 3), 20, dtype=np.uint8)
        b = np.full((32, 32, 3), 90, dtype=np.uint8)
        reacted, diff = detect_hover_reaction(a, b, threshold=3.0)
        self.assertTrue(reacted)
        self.assertGreater(diff, 50.0)
        h1 = compute_dhash(a)
        self.assertEqual(len(h1), 16)

        cache = AffordanceCache(":memory:")
        cands = [
            {"id": "c1", "before_patch": a, "after_patch": b, "tooltip_text": "Save"},
            {"id": "c2", "before_patch": a, "after_patch": a, "tooltip_text": ""},
        ]
        r1 = probe_candidates_dry_run(cands, cache, window_class="demo", max_probes=4)
        self.assertTrue(r1["dry_run"])
        self.assertEqual(r1["probed"], 2)
        self.assertTrue(r1["results"][0]["hover_reacted"])
        self.assertFalse(r1["results"][0]["cache_hit"])

        r2 = probe_candidates_dry_run(cands[:1], cache, window_class="demo", max_probes=4)
        self.assertTrue(r2["results"][0]["cache_hit"])
        cache.close()

    def test_atspi_grounder_returns_valid_schema(self) -> None:
        res = query_atspi("definitely_no_such_widget_xyz")
        self.assertIn("ok", res)
        self.assertIn("matches", res)
        self.assertIsInstance(res["matches"], list)

    def test_affordance_suite_balance(self) -> None:
        items = build_affordance_suite(per_cat=4)
        self.assertEqual(len(items), 12)
        cats = {it.category for it in items}
        self.assertEqual(cats, {"dup_text", "dup_icon", "ghost_dis"})


if __name__ == "__main__":
    unittest.main()
