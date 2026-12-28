"""Unit tests for Spotless-Arms v5 safety gate, action vocabulary, preview, and multi-action bench."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from spotless_arms.multi_action_bench import run_multi_action_chain
from spotless_arms.safety import SafetyConfig, SafetyGate, sanitize_text, save_action_preview


class SafetyAndActionsTests(unittest.TestCase):
    def test_bounds_clamp_and_text_sanitize(self) -> None:
        gate = SafetyGate(SafetyConfig(dry_run=True, screen_w=1920, screen_h=1080))
        r = gate.validate("left_click", x=-50, y=9999, dry_run=True)
        self.assertTrue(r["allowed"])
        self.assertEqual((r["sanitized"]["x"], r["sanitized"]["y"]), (0.0, 1079.0))

        clean, mod = sanitize_text("hello\x00world\x07" + "x" * 300, max_len=256)
        self.assertTrue(mod)
        self.assertEqual(len(clean), 256)
        self.assertNotIn("\x00", clean)

    def test_hotkey_block_and_kill_switch_and_allowlist(self) -> None:
        gate = SafetyGate(SafetyConfig(dry_run=False, allow_window_classes={"testapp"}))
        # Dangerous hotkey blocked
        r_hk = gate.validate("hotkey", keys=["Ctrl", "Alt", "Del"], dry_run=False, active_window_class="testapp")
        self.assertFalse(r_hk["allowed"])
        # Default-deny wrong window class
        r_win = gate.validate("left_click", x=100, y=100, dry_run=False, active_window_class="kitty")
        self.assertFalse(r_win["allowed"])
        # Allowlisted window works
        r_ok = gate.validate("left_click", x=100, y=100, dry_run=False, active_window_class="testapp")
        self.assertTrue(r_ok["allowed"])
        # Kill-switch aborts immediately
        gate.trigger_abort()
        r_ab = gate.validate("left_click", x=100, y=100, dry_run=True)
        self.assertFalse(r_ab["allowed"])

    def test_preview_overlay_and_multi_action_chain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "preview.png")
            img = Image.new("RGB", (320, 200), (20, 24, 32))
            p = save_action_preview(img, out, 80, 90, bbox=(70, 80, 20, 20), x1=200, y1=90, label="drag")
            self.assertTrue(Path(p).is_file())
        rep = run_multi_action_chain()
        self.assertTrue(rep["chain_complete"])
        self.assertEqual(rep["steps_passed"], rep["n_steps"])


if __name__ == "__main__":
    unittest.main()
