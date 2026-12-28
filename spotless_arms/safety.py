"""Hard pre-live safety gate, expanded action vocabulary, and dry-run visual preview overlay.

Enforced BEFORE any live /dev/uinput actuation can ever execute:
  - Default-deny window/workspace allowlist (via `hyprctl activewindow -j`)
  - Monitor bounds clamping + max action rate limit + max drag speed
  - Dangerous hotkey blocklist (e.g. Ctrl+Alt+Del, Super+Shift+Q)
  - type_text length cap & control-character sanitization
  - Instant kill-switch (SIGUSR1 abort flag + top-left (0, 0) corner fail-safe)
  - Dry-run visual preview overlay PNG (crosshair, bbox, planned drag/scroll vector)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

VALID_ACTIONS = frozenset(
    {"move", "left_click", "click", "double_click", "right_click", "drag", "scroll", "type_text", "hotkey"}
)

DEFAULT_BLOCKED_HOTKEYS: Set[str] = {
    "ctrl+alt+del",
    "ctrl+alt+delete",
    "super+shift+q",
    "super+shift+e",
    "ctrl+alt+backspace",
    "alt+f4",
}

DEFAULT_DENY_WINDOW_CLASSES: Set[str] = {
    "kitty", "alacritty", "foot", "wezterm", "konsole", "gnome-terminal",
    "code", "vscodium", "cursor", "jetbrains", "emacs", "neovide",
}


def sanitize_text(text: str, max_len: int = 256) -> Tuple[str, bool]:
    """Strip unsafe control chars and cap length. Returns (clean_text, was_modified)."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(text))
    modified = len(cleaned) != len(str(text))
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len]
        modified = True
    return cleaned, modified


def normalize_hotkey(keys: Sequence[str]) -> str:
    return "+".join(sorted(k.strip().lower() for k in keys if k.strip()))


def _is_blocked_hotkey(keys: Sequence[str], blocked: Set[str], allowlist: Set[str]) -> bool:
    norm = normalize_hotkey(keys)
    raw = "+".join(k.strip().lower() for k in keys if k.strip())
    if norm in allowlist or raw in allowlist:
        return False
    for b in blocked:
        b_norm = "+".join(sorted(b.split("+")))
        if norm == b_norm or raw == b:
            return True
    return False


@dataclass
class SafetyConfig:
    dry_run: bool = True
    screen_w: int = 1920
    screen_h: int = 1080
    max_actions_per_sec: float = 10.0
    max_drag_speed_px_s: float = 2400.0
    max_text_len: int = 256
    allow_window_classes: Set[str] = field(default_factory=set)
    deny_window_classes: Set[str] = field(default_factory=lambda: set(DEFAULT_DENY_WINDOW_CLASSES))
    blocked_hotkeys: Set[str] = field(default_factory=lambda: set(DEFAULT_BLOCKED_HOTKEYS))
    allowed_hotkeys: Set[str] = field(default_factory=set)
    corner_failsafe_px: int = 2


class SafetyGate:
    """Stateful pre-live safety gate for all Spotless-Arms actions."""

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.config = config or SafetyConfig()
        self.aborted = False
        self._action_times: List[float] = []

    def install_kill_switch(self) -> None:
        def _abort(_signum: int, _frame: Any) -> None:
            self.aborted = True

        try:
            signal.signal(signal.SIGUSR1, _abort)
        except ValueError:
            pass

    def trigger_abort(self) -> None:
        self.aborted = True

    def reset_abort(self) -> None:
        self.aborted = False

    def clamp_xy(self, x: float, y: float) -> Tuple[float, float]:
        cx = max(0.0, min(float(self.config.screen_w - 1), float(x)))
        cy = max(0.0, min(float(self.config.screen_h - 1), float(y)))
        return cx, cy

    def _query_active_window_class(self) -> str:
        try:
            out = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=1.5).decode("utf-8")
            data = json.loads(out)
            return str(data.get("class", "")).strip().lower()
        except Exception:
            return ""

    def validate(
        self,
        action: str,
        x: float = 0.0,
        y: float = 0.0,
        x1: Optional[float] = None,
        y1: Optional[float] = None,
        duration_ms: float = 200.0,
        dx: float = 0.0,
        dy: float = 0.0,
        text: Optional[str] = None,
        keys: Optional[Sequence[str]] = None,
        dry_run: bool = True,
        active_window_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        act = str(action).strip().lower()
        if act not in VALID_ACTIONS:
            return {"allowed": False, "reason": f"unknown action '{act}'"}
        if self.aborted:
            return {"allowed": False, "reason": "kill-switch active (SIGUSR1 / manual abort)"}

        # Corner failsafe check (only blocks live pointer execution)
        effective_dry_run = bool(dry_run) or bool(self.config.dry_run)
        if not effective_dry_run and act not in ("hotkey", "type_text") and x <= self.config.corner_failsafe_px and y <= self.config.corner_failsafe_px:
            self.aborted = True
            return {"allowed": False, "reason": "corner failsafe triggered at (0, 0)"}

        cx, cy = self.clamp_xy(x, y)
        sanitized: Dict[str, Any] = {"action": act, "x": cx, "y": cy, "dry_run": effective_dry_run}

        if act == "drag":
            tx, ty = self.clamp_xy(cx if x1 is None else x1, cy if y1 is None else y1)
            dur_s = max(0.05, float(duration_ms) / 1000.0)
            dist = math.hypot(tx - cx, ty - cy)
            speed = dist / dur_s
            if speed > self.config.max_drag_speed_px_s:
                return {"allowed": False, "reason": f"drag speed {speed:.0f} px/s exceeds max {self.config.max_drag_speed_px_s:.0f} px/s"}
            sanitized.update({"x1": tx, "y1": ty, "duration_ms": dur_s * 1000.0, "speed_px_s": round(speed, 1)})
        elif act == "scroll":
            sanitized.update({"dx": float(dx), "dy": float(dy)})
        elif act == "type_text":
            clean, mod = sanitize_text(text or "", max_len=self.config.max_text_len)
            sanitized.update({"text": clean, "sanitized": mod})
        elif act == "hotkey":
            ks = list(keys or [])
            if not ks:
                return {"allowed": False, "reason": "empty hotkey list"}
            if _is_blocked_hotkey(ks, self.config.blocked_hotkeys, self.config.allowed_hotkeys):
                return {"allowed": False, "reason": f"dangerous hotkey blocked: {'+'.join(ks)}"}
            sanitized["keys"] = ks

        # Rate limit check
        now = time.monotonic()
        self._action_times = [t for t in self._action_times if (now - t) < 1.0]
        if len(self._action_times) >= int(max(1.0, self.config.max_actions_per_sec)):
            return {"allowed": False, "reason": f"rate limit exceeded ({self.config.max_actions_per_sec}/s)"}

        # Live window allowlist check (default-deny terminals/IDEs/unknown when live!)
        if not effective_dry_run:
            wcls = (active_window_class if active_window_class is not None else self._query_active_window_class()).lower()
            if self.config.allow_window_classes:
                if wcls not in self.config.allow_window_classes:
                    return {"allowed": False, "reason": f"window class '{wcls or 'unknown'}' not in allowlist"}
            elif not wcls or wcls in self.config.deny_window_classes:
                return {"allowed": False, "reason": f"default-deny live action into window class '{wcls or 'unknown'}'"}

        self._action_times.append(now)
        return {"allowed": True, "sanitized": sanitized}


def save_action_preview(
    image: Any,
    out_path: str,
    x: float,
    y: float,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    stage1_bbox: Optional[Tuple[float, float, float, float]] = None,
    x1: Optional[float] = None,
    y1: Optional[float] = None,
    label: str = "",
) -> str:
    """Save an annotated PNG dry-run preview overlay (crosshair, bbox, drag vector)."""
    from PIL import ImageDraw

    img = image.convert("RGB").copy()
    dr = ImageDraw.Draw(img)
    if stage1_bbox is not None:
        sx, sy, sw, sh = stage1_bbox
        dr.rectangle([sx, sy, sx + sw, sy + sh], outline=(255, 200, 40), width=2)
    if bbox is not None:
        bx, by, bw, bh = bbox
        dr.rectangle([bx, by, bx + bw, by + bh], outline=(40, 230, 120), width=2)
    # Crosshair at predicted (x, y)
    dr.line([(x - 12, y), (x + 12, y)], fill=(255, 60, 60), width=2)
    dr.line([(x, y - 12), (x, y + 12)], fill=(255, 60, 60), width=2)
    if x1 is not None and y1 is not None:
        dr.line([(x, y), (x1, y1)], fill=(60, 180, 255), width=3)
        dr.ellipse([x1 - 5, y1 - 5, x1 + 5, y1 + 5], outline=(60, 180, 255), width=2)
    if label:
        dr.text((max(4, x + 8), max(4, y - 16)), label, fill=(255, 255, 255))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
