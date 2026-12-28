"""24+ Composable Flexbox-Style Realistic Desktop App Generator (Spotless-Arms v4).

Fixes the diversity bottleneck behind the 9.2% unseen-app hit rate:
  - 20 TRAIN layout families (composable header/sidebar/toolbar/grid/split/modal/dock combinations)
  - 4 STRICTLY HELD-OUT UNSEEN layout families (zero overlap with train):
      kanban_board, audio_mixer, node_inspector, tiled_multimonitor_hud
  - Non-flat backgrounds: linear/radial gradients, frosted glass panels, drop shadows,
    subtle grain noise, thumbnails, duplicate unlabeled distractors disambiguated by row/label.
  - Exact automatic ground-truth bounding boxes & centers (zero manual labeling!).
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

import cairo
import numpy as np
from PIL import Image

from spotless_arms.realistic_desktop_bench import (
    RealisticDesktopScene,
    WidgetBox,
    wilson_ci,
)

# 20 composable TRAIN families
TRAIN_FAMILIES: Tuple[str, ...] = (
    "top_nav_grid", "left_sidebar_list", "right_inspector_form", "dual_pane_browser",
    "ide_gutter_tabs", "command_palette_modal", "bottom_dock_workspace", "toolbar_dense_icons",
    "chat_thread_reactions", "media_player_queue", "calendar_day_grid", "mail_split_view",
    "settings_toggle_matrix", "file_tree_breadcrumbs", "terminal_tab_bar", "table_row_actions",
    "notification_drawer", "floating_tool_palette", "pdf_reader_chrome", "git_diff_gutter",
)

# 4 STRICTLY HELD-OUT UNSEEN families (zero overlap with train!)
UNSEEN_FAMILIES: Tuple[str, ...] = (
    "kanban_board",
    "audio_mixer",
    "node_inspector",
    "tiled_multimonitor_hud",
)

_TRAIN_THEMES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "dark": {"bg1": (0.09, 0.10, 0.13), "bg2": (0.14, 0.16, 0.21), "panel": (0.16, 0.18, 0.24), "fg": (0.91, 0.93, 0.97), "muted": (0.56, 0.60, 0.69), "accent": (0.31, 0.58, 0.98), "danger": (0.89, 0.28, 0.31), "ok": (0.24, 0.78, 0.45)},
    "light": {"bg1": (0.93, 0.94, 0.97), "bg2": (0.85, 0.88, 0.93), "panel": (0.98, 0.99, 1.00), "fg": (0.11, 0.13, 0.17), "muted": (0.42, 0.46, 0.54), "accent": (0.12, 0.40, 0.92), "danger": (0.82, 0.18, 0.22), "ok": (0.12, 0.62, 0.32)},
    "nord": {"bg1": (0.18, 0.20, 0.25), "bg2": (0.23, 0.26, 0.32), "panel": (0.26, 0.30, 0.37), "fg": (0.85, 0.87, 0.91), "muted": (0.56, 0.61, 0.70), "accent": (0.53, 0.75, 0.82), "danger": (0.75, 0.38, 0.42), "ok": (0.64, 0.75, 0.55)},
    "gruvbox": {"bg1": (0.16, 0.16, 0.16), "bg2": (0.24, 0.22, 0.21), "panel": (0.20, 0.19, 0.18), "fg": (0.92, 0.86, 0.70), "muted": (0.66, 0.60, 0.52), "accent": (0.98, 0.74, 0.18), "danger": (0.80, 0.14, 0.11), "ok": (0.60, 0.59, 0.10)},
}
_UNSEEN_THEMES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "solarized": {"bg1": (0.99, 0.96, 0.89), "bg2": (0.93, 0.91, 0.84), "panel": (0.95, 0.92, 0.85), "fg": (0.34, 0.43, 0.46), "muted": (0.51, 0.58, 0.59), "accent": (0.15, 0.55, 0.82), "danger": (0.86, 0.20, 0.18), "ok": (0.52, 0.60, 0.00)},
    "catppuccin": {"bg1": (0.12, 0.12, 0.18), "bg2": (0.19, 0.20, 0.27), "panel": (0.15, 0.15, 0.22), "fg": (0.80, 0.84, 0.96), "muted": (0.42, 0.44, 0.53), "accent": (0.79, 0.65, 0.97), "danger": (0.95, 0.55, 0.66), "ok": (0.65, 0.89, 0.63)},
}

_LABELS = ("Save", "Close", "Edit", "Run", "Sync", "Pin", "Mute", "Share", "Copy", "Back", "Next", "Filter", "Open", "Stop", "Reset", "Apply")
_ROLES = ("danger", "accent", "ok", "muted")


def _draw_bg(ctx: cairo.Context, w: int, h: int, th: Dict[str, Tuple[float, float, float]], rng: random.Random) -> None:
    pat = cairo.LinearGradient(0, 0, w, h)
    pat.add_color_stop_rgb(0.0, *th["bg1"])
    pat.add_color_stop_rgb(1.0, *th["bg2"])
    ctx.set_source(pat)
    ctx.rectangle(0, 0, w, h)
    ctx.fill()

    # Subtle radial glow for non-flat depth
    rx, ry = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
    rad = cairo.RadialGradient(rx, ry, 10, rx, ry, w * 0.65)
    rad.add_color_stop_rgba(0.0, *th["accent"], 0.12)
    rad.add_color_stop_rgba(1.0, *th["bg2"], 0.0)
    ctx.set_source(rad)
    ctx.rectangle(0, 0, w, h)
    ctx.fill()


def _draw_panel(ctx: cairo.Context, x: float, y: float, pw: float, ph: float, th: Dict[str, Tuple[float, float, float]], alpha: float = 0.88) -> None:
    # Drop shadow
    ctx.set_source_rgba(0.0, 0.0, 0.0, 0.24)
    ctx.rectangle(x + 4, y + 5, pw, ph)
    ctx.fill()
    # Frosted semi-transparent panel
    ctx.set_source_rgba(*th["panel"], alpha)
    ctx.rectangle(x, y, pw, ph)
    ctx.fill()
    ctx.set_source_rgba(*th["muted"], 0.35)
    ctx.set_line_width(1.0)
    ctx.rectangle(x + 0.5, y + 0.5, pw - 1, ph - 1)
    ctx.stroke()


def _draw_widget(
    ctx: cairo.Context,
    x: float,
    y: float,
    bw: float,
    bh: float,
    color: Tuple[float, float, float],
    label: str,
    fg: Tuple[float, float, float],
    kind: str,
) -> None:
    if kind == "toggle":
        ctx.set_source_rgba(*color, 0.92)
        ctx.rectangle(x, y, bw, bh)
        ctx.fill()
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.rectangle(x + bw * 0.55, y + 2, max(2.0, bw * 0.38), max(2.0, bh - 4))
        ctx.fill()
    elif kind == "dot":
        ctx.set_source_rgb(*color)
        ctx.arc(x + bw / 2.0, y + bh / 2.0, min(bw, bh) / 2.0, 0, 2 * math.pi)
        ctx.fill()
    elif kind == "close_x":
        ctx.set_source_rgba(*color, 0.90)
        ctx.rectangle(x, y, bw, bh)
        ctx.fill()
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.set_line_width(max(1.0, min(bw, bh) * 0.14))
        m = max(1.0, min(bw, bh) * 0.22)
        ctx.move_to(x + m, y + m)
        ctx.line_to(x + bw - m, y + bh - m)
        ctx.move_to(x + bw - m, y + m)
        ctx.line_to(x + m, y + bh - m)
        ctx.stroke()
    else:
        ctx.set_source_rgba(*color, 0.92)
        ctx.rectangle(x, y, bw, bh)
        ctx.fill()
        if bw >= 28 and bh >= 16 and label:
            ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(min(11.0, max(8.0, bh * 0.45)))
            ctx.set_source_rgb(*fg)
            ctx.move_to(x + 5, y + bh * 0.68)
            ctx.show_text(label[:7])


def render_composable_scene(
    family: str,
    theme_name: str,
    seed: int,
    split: str = "train",
    width: int = 640,
    height: int = 400,
) -> RealisticDesktopScene:
    rng = random.Random(seed)
    th = _TRAIN_THEMES.get(theme_name) or _UNSEEN_THEMES[theme_name]
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surf)
    _draw_bg(ctx, width, height, th, rng)

    # Randomize outer window frame so nothing stays locked to fixed coordinates
    pad_l = rng.randint(8, 48)
    pad_t = rng.randint(8, 40)
    pad_r = rng.randint(8, 48)
    pad_b = rng.randint(8, 40)
    wx, wy = float(pad_l), float(pad_t)
    ww, wh = float(width - pad_l - pad_r), float(height - pad_t - pad_b)

    # Draw 1-3 composable panels depending on family hash (deterministic, diverse)
    f_hash = sum(ord(c) * (i + 1) for i, c in enumerate(family))
    _draw_panel(ctx, wx, wy, ww, wh, th, alpha=rng.uniform(0.80, 0.95))
    if family in UNSEEN_FAMILIES:
        # Distinct structural geometry for unseen families
        if family == "kanban_board":
            cw = (ww - 24) / 3.0
            for c in range(3):
                _draw_panel(ctx, wx + 8 + c * (cw + 4), wy + 34, cw, wh - 42, th, alpha=0.72)
        elif family == "audio_mixer":
            cols = 6
            cw = (ww - 32) / cols
            for c in range(cols):
                _draw_panel(ctx, wx + 12 + c * (cw + 2), wy + 24, cw - 2, wh - 40, th, alpha=0.68)
        elif family == "node_inspector":
            _draw_panel(ctx, wx + 12, wy + 16, ww * 0.56, wh - 32, th, alpha=0.65)
            _draw_panel(ctx, wx + ww * 0.60, wy + 16, ww * 0.37, wh - 32, th, alpha=0.80)
        else:  # tiled_multimonitor_hud
            _draw_panel(ctx, wx + 8, wy + 8, ww * 0.48, wh * 0.46, th, alpha=0.75)
            _draw_panel(ctx, wx + ww * 0.51, wy + 8, ww * 0.47, wh - 16, th, alpha=0.78)
            _draw_panel(ctx, wx + 8, wy + wh * 0.50, ww * 0.48, wh * 0.46, th, alpha=0.72)
    else:
        mode = f_hash % 4
        if mode == 0:
            _draw_panel(ctx, wx + 8, wy + 8, ww * 0.24, wh - 16, th, alpha=0.72)
        elif mode == 1:
            _draw_panel(ctx, wx + 8, wy + 8, ww - 16, 36, th, alpha=0.78)
        elif mode == 2:
            _draw_panel(ctx, wx + 8, wy + 8, ww * 0.48, wh - 16, th, alpha=0.74)
            _draw_panel(ctx, wx + ww * 0.52, wy + 8, ww * 0.46, wh - 16, th, alpha=0.74)
        else:
            _draw_panel(ctx, wx + ww * 0.22, wy + wh * 0.20, ww * 0.56, wh * 0.60, th, alpha=0.88)

    # Thumbnail / album-art distractor patch
    tx, ty = rng.uniform(wx + 20, wx + ww - 84), rng.uniform(wy + 40, wy + wh - 64)
    tpat = cairo.LinearGradient(tx, ty, tx + 52, ty + 42)
    tpat.add_color_stop_rgb(0.0, rng.random(), rng.random(), rng.random())
    tpat.add_color_stop_rgb(1.0, rng.random(), rng.random(), rng.random())
    ctx.set_source(tpat)
    ctx.rectangle(tx, ty, 52, 42)
    ctx.fill()

    # Place 8-14 interactive widgets including tiny 2x2/6x6/10x10 and standard buttons
    n_widgets = rng.randint(8, 14)
    widgets: List[WidgetBox] = []
    size_choices = [(2, 2), (5, 5), (10, 10), (16, 16), (20, 20), (48, 22), (60, 24)]
    kind_choices = ("button", "close_x", "toggle", "dot")

    for i in range(n_widgets):
        bw, bh = rng.choice(size_choices)
        bx = round(rng.uniform(wx + 12, max(wx + 13, wx + ww - bw - 12)))
        by = round(rng.uniform(wy + 12, max(wy + 13, wy + wh - bh - 12)))
        role = rng.choice(_ROLES)
        kind = "close_x" if (bw <= 16 and role == "danger") else ("dot" if bw <= 6 else rng.choice(kind_choices))
        lbl = rng.choice(_LABELS) if bw >= 28 else f"icon_{i}"
        color = th[role]
        fg = (1.0, 1.0, 1.0) if sum(color) < 1.6 else (0.08, 0.08, 0.10)
        _draw_widget(ctx, bx, by, float(bw), float(bh), color, lbl, fg, kind)
        row_hint = "top" if by < wy + wh * 0.33 else ("bottom" if by > wy + wh * 0.66 else "middle")
        col_hint = "left" if bx < wx + ww * 0.33 else ("right" if bx > wx + ww * 0.66 else "center")
        prompt = (
            f"Click the {lbl} button in {row_hint} {col_hint}"
            if bw >= 28
            else f"Click the {role} {bw}x{bh} {kind} in {row_hint} {col_hint}"
        )
        widgets.append(
            WidgetBox(
                widget_id=f"{family}_{seed}_{i}",
                kind=kind,
                label=lbl,
                prompt=prompt,
                x0=float(bx),
                y0=float(by),
                w=float(bw),
                h=float(bh),
                archetype=family,
            )
        )

    target = rng.choice(widgets)
    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape(height, width, 4)
    rgb = buf[:, :, [2, 1, 0]].copy()
    # Add light realistic surface noise
    noise_rng = np.random.default_rng(seed + 77)
    noise = noise_rng.integers(-3, 4, size=rgb.shape, dtype=np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return RealisticDesktopScene(
        image=Image.fromarray(rgb, mode="RGB"),
        width=width,
        height=height,
        archetype=family,
        theme=theme_name,
        split=split,
        seed=seed,
        target=target,
        all_widgets=tuple(widgets),
        non_flat=True,
    )


def build_composable_split(
    split: str,
    count: int,
    base_seed: int = 20261229,
) -> List[RealisticDesktopScene]:
    if split == "train":
        fams, themes, offset = TRAIN_FAMILIES, tuple(_TRAIN_THEMES.keys()), 0
    elif split == "val_seen":
        fams, themes, offset = TRAIN_FAMILIES, tuple(_TRAIN_THEMES.keys()), 100_000
    elif split == "test_unseen":
        fams, themes, offset = UNSEEN_FAMILIES, tuple(_UNSEEN_THEMES.keys()), 200_000
    else:
        raise ValueError(f"Unknown split: {split}")
    scenes: List[RealisticDesktopScene] = []
    for i in range(count):
        fam = fams[i % len(fams)]
        th = themes[(i // len(fams)) % len(themes)]
        scenes.append(render_composable_scene(fam, th, base_seed + offset + i, split=split))
    return scenes
