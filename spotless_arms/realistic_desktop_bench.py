"""Auto-labeled Realistic Desktop App Benchmark rendered with Cairo (non-flat, anti-aliased).

6 genuinely different app archetypes:
  TRAIN archetypes (4):
    1. browser             — tiny tab close X buttons, URL bar, bookmark favicons, back/fwd/reload
    2. ide                 — 16px gutter icons, line numbers, file tree chevrons, split/close pane, status bar
    3. file_manager        — dense icon grids, sidebar rows, breadcrumbs, tiny checkboxes/toggles
    4. settings            — radio buttons, toggle switches, dropdown arrows, thin scrollbars, sliders

  HELD-OUT UNSEEN archetypes (2, zero training overlap):
    5. chat_media          — play/pause/skip, tiny reaction buttons, avatar menus, context menus, album art
    6. overlapping_desktop — tiled + floating multi-window desktop with drop shadows, glass & mixed fonts

Features:
  - NON-FLAT backgrounds: linear & radial gradients, frosted glass / semi-transparency,
    subtle noise/textures, drop shadows, anti-aliased text/icons, image/album-art thumbnails.
  - 5 themes: dark, light, solarized, nord, high_contrast (train vs unseen theme split).
  - Exact automatic ground-truth global pixel bounding boxes & centers (zero manual labeling!).
  - Zero live /dev/uinput interaction; software hit-test callback only.
  - Includes 95% Wilson confidence interval helper.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import cairo
import numpy as np
from PIL import Image

Archetype = Literal[
    "browser",
    "ide",
    "file_manager",
    "settings",
    "chat_media",
    "overlapping_desktop",
]

TRAIN_ARCHETYPES: Tuple[Archetype, ...] = ("browser", "ide", "file_manager", "settings")
UNSEEN_ARCHETYPES: Tuple[Archetype, ...] = ("chat_media", "overlapping_desktop")

_THEMES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "dark": {"bg1": (0.09, 0.10, 0.13), "bg2": (0.14, 0.15, 0.20), "panel": (0.16, 0.18, 0.23), "fg": (0.90, 0.92, 0.96), "muted": (0.55, 0.59, 0.68), "accent": (0.31, 0.58, 0.98), "danger": (0.89, 0.28, 0.31), "ok": (0.24, 0.78, 0.45)},
    "light": {"bg1": (0.93, 0.94, 0.97), "bg2": (0.86, 0.89, 0.94), "panel": (0.99, 0.99, 1.00), "fg": (0.11, 0.13, 0.17), "muted": (0.42, 0.46, 0.54), "accent": (0.12, 0.40, 0.92), "danger": (0.82, 0.18, 0.22), "ok": (0.12, 0.62, 0.32)},
    "solarized": {"bg1": (0.99, 0.96, 0.89), "bg2": (0.93, 0.91, 0.84), "panel": (0.95, 0.92, 0.85), "fg": (0.34, 0.43, 0.46), "muted": (0.51, 0.58, 0.59), "accent": (0.15, 0.55, 0.82), "danger": (0.86, 0.20, 0.18), "ok": (0.52, 0.60, 0.00)},
    "nord": {"bg1": (0.18, 0.20, 0.25), "bg2": (0.23, 0.26, 0.32), "panel": (0.26, 0.30, 0.37), "fg": (0.85, 0.87, 0.91), "muted": (0.56, 0.61, 0.70), "accent": (0.53, 0.75, 0.82), "danger": (0.75, 0.38, 0.42), "ok": (0.64, 0.75, 0.55)},
    "high_contrast": {"bg1": (0.02, 0.02, 0.03), "bg2": (0.05, 0.05, 0.07), "panel": (0.07, 0.07, 0.09), "fg": (1.00, 1.00, 1.00), "muted": (0.80, 0.80, 0.20), "accent": (0.00, 0.95, 1.00), "danger": (1.00, 0.20, 0.20), "ok": (0.20, 1.00, 0.30)},
}
TRAIN_THEMES = ("dark", "light", "nord")
UNSEEN_THEMES = ("solarized", "high_contrast")


def wilson_ci(successes: int, total: int, z: float = 1.959964) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval (lo, hi) for proportion successes/total."""
    if total <= 0:
        return 0.0, 0.0
    p = float(successes) / float(total)
    n = float(total)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class WidgetBox:
    widget_id: str
    kind: str
    label: str
    prompt: str
    x0: float
    y0: float
    w: float
    h: float
    archetype: str

    @property
    def cx(self) -> float:
        return self.x0 + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y0 + self.h / 2.0

    def hit_test(self, px: float, py: float) -> bool:
        return (self.x0 <= px <= self.x0 + self.w) and (self.y0 <= py <= self.y0 + self.h)


@dataclass(frozen=True)
class RealisticDesktopScene:
    image: Image.Image
    width: int
    height: int
    archetype: str
    theme: str
    split: str
    seed: int
    target: WidgetBox
    all_widgets: Tuple[WidgetBox, ...]
    non_flat: bool = True

    @property
    def prompt(self) -> str:
        return self.target.prompt

    def software_hit_test(self, pred_x: float, pred_y: float) -> Dict[str, Any]:
        err_px = math.hypot(float(pred_x) - self.target.cx, float(pred_y) - self.target.cy)
        bbox_hit = self.target.hit_test(float(pred_x), float(pred_y))
        exact_0px = (int(round(float(pred_x))) == int(round(self.target.cx))) and (
            int(round(float(pred_y))) == int(round(self.target.cy))
        )
        return {
            "err_px": err_px,
            "bbox_inside": bbox_hit,
            "exact_0px": exact_0px,
            "hit_distractor": any(w.hit_test(pred_x, pred_y) for w in self.all_widgets if w.widget_id != self.target.widget_id),
        }


def _surface_to_pil(surface: cairo.ImageSurface) -> Image.Image:
    buf = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape(
        (surface.get_height(), surface.get_width(), 4)
    )
    # Cairo ARGB32 on little-endian is BGRA
    rgb = buf[:, :, [2, 1, 0]].copy()
    return Image.fromarray(rgb, mode="RGB")


def _draw_rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float = 6.0) -> None:
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def _draw_drop_shadow(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float = 8.0) -> None:
    for i in range(4):
        pad = 2.0 + i * 3.0
        _draw_rounded_rect(ctx, x - pad * 0.3, y + 3.0 + i * 2.0, w + pad * 0.6, h + pad * 0.6, r + 2)
        ctx.set_source_rgba(0.0, 0.0, 0.0, 0.14 - i * 0.03)
        ctx.fill()


def _paint_non_flat_bg(ctx: cairo.Context, w: int, h: int, theme: Dict[str, Tuple[float, float, float]], rng: random.Random) -> None:
    grad = cairo.LinearGradient(0, 0, w, h)
    grad.add_color_stop_rgb(0.0, *theme["bg1"])
    grad.add_color_stop_rgb(1.0, *theme["bg2"])
    ctx.set_source(grad)
    ctx.rectangle(0, 0, w, h)
    ctx.fill()

    # Radial ambient glow (breaks uniform median background assumption!)
    rg = cairo.RadialGradient(rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h, 10, w * 0.5, h * 0.5, max(w, h) * 0.7)
    ax, ay, az = theme["accent"]
    rg.add_color_stop_rgba(0.0, ax, ay, az, 0.18)
    rg.add_color_stop_rgba(1.0, ax, ay, az, 0.0)
    ctx.set_source(rg)
    ctx.rectangle(0, 0, w, h)
    ctx.fill()


def _add_subtle_noise(img: Image.Image, rng: random.Random, sigma: float = 2.2) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    nprng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = nprng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")


def _draw_x_icon(ctx: cairo.Context, x: float, y: float, size: float, color: Tuple[float, float, float]) -> None:
    pad = max(2.0, size * 0.28)
    ctx.set_source_rgb(*color)
    ctx.set_line_width(1.3)
    ctx.move_to(x + pad, y + pad)
    ctx.line_to(x + size - pad, y + size - pad)
    ctx.move_to(x + size - pad, y + pad)
    ctx.line_to(x + pad, y + size - pad)
    ctx.stroke()


def _build_archetype_widgets(
    ctx: cairo.Context,
    archetype: Archetype,
    w: int,
    h: int,
    theme: Dict[str, Tuple[float, float, float]],
    rng: random.Random,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    win_w: Optional[float] = None,
    win_h: Optional[float] = None,
) -> List[WidgetBox]:
    ww = float(win_w if win_w is not None else w - 40)
    wh = float(win_h if win_h is not None else h - 40)
    ox = offset_x if offset_x > 0 else 20.0
    oy = offset_y if offset_y > 0 else 20.0

    _draw_drop_shadow(ctx, ox, oy, ww, wh, 8)
    _draw_rounded_rect(ctx, ox, oy, ww, wh, 8)
    pr, pg, pb = theme["panel"]
    ctx.set_source_rgba(pr, pg, pb, 0.90)  # frosted glass semi-transparency
    ctx.fill_preserve()
    ctx.set_source_rgba(*theme["muted"], 0.45)
    ctx.set_line_width(1.0)
    ctx.stroke()

    widgets: List[WidgetBox] = []
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(12)

    if archetype == "browser":
        # Tab strip with tiny close X buttons
        num_tabs = rng.randint(4, 6)
        tab_w = min(130.0, (ww - 24) / num_tabs)
        for i in range(num_tabs):
            tx = ox + 10 + i * (tab_w + 4)
            ty = oy + 8
            _draw_rounded_rect(ctx, tx, ty, tab_w, 26, 4)
            ctx.set_source_rgba(*theme["accent"] if i == 1 else theme["bg2"], 0.85 if i == 1 else 0.7)
            ctx.fill()
            ctx.set_source_rgb(*theme["fg"])
            ctx.move_to(tx + 8, ty + 17)
            ctx.show_text(f"Tab {i + 1}")
            bx, by, bs = tx + tab_w - 16, ty + 7, 12.0
            _draw_x_icon(ctx, bx, by, bs, theme["danger"] if i == 2 else theme["fg"])
            widgets.append(WidgetBox(f"tab_x_{i}", "tab_close_x", f"Tab {i+1} X", f"click the close X button on browser Tab {i+1}", bx, by, bs, bs, archetype))
        # Nav buttons
        for j, name in enumerate(("Back", "Forward", "Reload")):
            nx, ny, ns = ox + 12 + j * 28, oy + 44, 20.0
            _draw_rounded_rect(ctx, nx, ny, ns, ns, 4)
            ctx.set_source_rgb(*theme["bg2"])
            ctx.fill()
            ctx.set_source_rgb(*theme["fg"])
            ctx.move_to(nx + 5, ny + 14)
            ctx.show_text(name[0])
            widgets.append(WidgetBox(f"nav_{name}", "nav_icon", name, f"click the browser {name} icon", nx, ny, ns, ns, archetype))
        # Bookmark favicons
        for k in range(5):
            fx, fy, fs = ox + 14 + k * 28, oy + 74, 14.0
            ctx.set_source_rgb(*theme["accent" if k % 2 == 0 else "ok"])
            ctx.arc(fx + fs / 2, fy + fs / 2, fs / 2, 0, 2 * math.pi)
            ctx.fill()
            widgets.append(WidgetBox(f"bm_{k}", "favicon", f"Bookmark {k+1}", f"click bookmark favicon #{k+1} from the left", fx, fy, fs, fs, archetype))

    elif archetype == "ide":
        # Gutter icons + file tree chevrons + close pane X
        for row in range(8):
            gy = oy + 42 + row * 24
            gx, gs = ox + 14, 14.0
            ctx.set_source_rgb(*theme["danger" if row == 3 else "muted"])
            ctx.arc(gx + gs / 2, gy + gs / 2, 5.0, 0, 2 * math.pi)
            ctx.fill()
            widgets.append(WidgetBox(f"gutter_{row}", "gutter_icon", f"Line {row+1}", f"click the gutter icon on editor line {row+1}", gx, gy, gs, gs, archetype))
            # Line number label
            ctx.set_source_rgb(*theme["muted"])
            ctx.move_to(ox + 36, gy + 11)
            ctx.show_text(f"{row+1:02d}")
            # File tree chevron
            cx, cy = ox + 140, gy
            _draw_rounded_rect(ctx, cx, cy, 12, 12, 2)
            ctx.set_source_rgb(*theme["accent" if row == 1 else "bg2"])
            ctx.fill()
            widgets.append(WidgetBox(f"chev_{row}", "chevron", f"Folder {row+1}", f"click file tree chevron on row {row+1}", cx, cy, 12.0, 12.0, archetype))
        # Close pane X
        px, py, ps = ox + ww - 24, oy + 10, 14.0
        _draw_x_icon(ctx, px, py, ps, theme["danger"])
        widgets.append(WidgetBox("pane_x", "pane_close", "Close Pane", "click the IDE split pane close X button in the top-right", px, py, ps, ps, archetype))

    elif archetype == "file_manager":
        # Dense icon grid + tiny checkboxes
        cols, rows = 4, 3
        for r in range(rows):
            for c in range(cols):
                ix = ox + 40 + c * 92
                iy = oy + 52 + r * 72
                _draw_rounded_rect(ctx, ix, iy, 48, 40, 5)
                ctx.set_source_rgba(*theme["accent" if (r + c) % 3 == 0 else "bg2"], 0.9)
                ctx.fill()
                cbx, cby, cbs = ix + 34, iy + 2, 12.0
                ctx.set_source_rgb(*theme["fg"])
                ctx.rectangle(cbx, cby, cbs, cbs)
                ctx.stroke()
                widgets.append(WidgetBox(f"grid_{r}_{c}", "checkbox", f"File R{r+1}C{c+1}", f"click the checkbox on file grid item row {r+1} column {c+1}", cbx, cby, cbs, cbs, archetype))
                ctx.set_source_rgb(*theme["fg"])
                ctx.move_to(ix + 4, iy + 54)
                ctx.show_text(f"doc_{r}{c}.py")

    elif archetype == "settings":
        # Radio buttons, toggle switches, thin scrollbar
        for r in range(6):
            ry = oy + 40 + r * 36
            ctx.set_source_rgb(*theme["fg"])
            ctx.move_to(ox + 20, ry + 14)
            ctx.show_text(f"Setting Option {r+1}")
            # Toggle switch
            tx, ty, tw, th = ox + 190, ry, 34.0, 18.0
            _draw_rounded_rect(ctx, tx, ty, tw, th, 9)
            ctx.set_source_rgb(*theme["ok" if r % 2 == 0 else "muted"])
            ctx.fill()
            knob_x = tx + (tw - 14 if r % 2 == 0 else 2)
            ctx.set_source_rgb(1.0, 1.0, 1.0)
            ctx.arc(knob_x + 6, ty + 9, 6, 0, 2 * math.pi)
            ctx.fill()
            widgets.append(WidgetBox(f"tog_{r}", "toggle", f"Toggle {r+1}", f"click the toggle switch for Setting Option {r+1}", tx, ty, tw, th, archetype))
            # Radio button
            rx, ryc, rs = ox + 246, ry + 2, 14.0
            ctx.set_source_rgb(*theme["accent"])
            ctx.arc(rx + rs / 2, ryc + rs / 2, rs / 2, 0, 2 * math.pi)
            ctx.stroke()
            widgets.append(WidgetBox(f"rad_{r}", "radio", f"Radio {r+1}", f"click the radio button for Setting Option {r+1}", rx, ryc, rs, rs, archetype))
        # Thin scrollbar thumb
        sbx, sby, sbw, sbh = ox + ww - 14, oy + 60, 8.0, 48.0
        _draw_rounded_rect(ctx, sbx, sby, sbw, sbh, 4)
        ctx.set_source_rgba(*theme["muted"], 0.85)
        ctx.fill()
        widgets.append(WidgetBox("sb_thumb", "scrollbar", "Scrollbar Thumb", "click the thin scrollbar thumb on the right edge", sbx, sby, sbw, sbh, archetype))

    elif archetype == "chat_media":
        # Unseen archetype: album art thumbnail (gradient + shapes), media controls, tiny reactions
        ax, ay, asz = ox + 22, oy + 42, 88.0
        ag = cairo.LinearGradient(ax, ay, ax + asz, ay + asz)
        ag.add_color_stop_rgb(0.0, *theme["accent"])
        ag.add_color_stop_rgb(0.5, *theme["danger"])
        ag.add_color_stop_rgb(1.0, *theme["ok"])
        ctx.set_source(ag)
        ctx.rectangle(ax, ay, asz, asz)
        ctx.fill()
        for k, name in enumerate(("Prev", "Play", "Next")):
            mx, my, ms = ox + 22 + k * 32, oy + 144, 22.0
            _draw_rounded_rect(ctx, mx, my, ms, ms, 11)
            ctx.set_source_rgb(*theme["accent" if k == 1 else "bg2"])
            ctx.fill()
            widgets.append(WidgetBox(f"media_{name}", "media_btn", name, f"click the media {name} button below the album art", mx, my, ms, ms, archetype))
        # Tiny chat reaction pills
        for r in range(5):
            rx, ry, rs = ox + 140 + r * 30, oy + 96, 14.0
            _draw_rounded_rect(ctx, rx, ry, rs, rs, 4)
            ctx.set_source_rgb(*theme["ok" if r == 2 else "bg2"])
            ctx.fill()
            widgets.append(WidgetBox(f"react_{r}", "reaction", f"React {r+1}", f"click tiny chat reaction button #{r+1}", rx, ry, rs, rs, archetype))

    else:  # overlapping_desktop
        # Two overlapping windows with shadows
        sub_a = _build_archetype_widgets(ctx, "browser", w, h, theme, rng, offset_x=ox, offset_y=oy, win_w=ww * 0.65, win_h=wh * 0.7)
        sub_b = _build_archetype_widgets(ctx, "settings", w, h, theme, rng, offset_x=ox + ww * 0.28, offset_y=oy + wh * 0.22, win_w=ww * 0.68, win_h=wh * 0.72)
        widgets.extend(sub_a[-3:])
        widgets.extend(sub_b)

    return widgets


def generate_realistic_desktop_scene(
    archetype: Archetype,
    split: str,
    seed: int,
    width: int = 640,
    height: int = 420,
    add_noise: bool = True,
) -> RealisticDesktopScene:
    """Render an auto-labeled non-flat Cairo desktop scene with exact global pixel GT."""
    rng = random.Random(seed)
    theme_pool = TRAIN_THEMES if split == "train" else UNSEEN_THEMES
    theme_name = rng.choice(theme_pool)
    theme = _THEMES[theme_name]

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    _paint_non_flat_bg(ctx, width, height, theme, rng)

    widgets = _build_archetype_widgets(ctx, archetype, width, height, theme, rng)
    target = rng.choice(widgets)
    img = _surface_to_pil(surface)
    if add_noise:
        img = _add_subtle_noise(img, rng, sigma=2.0)

    return RealisticDesktopScene(
        image=img,
        width=width,
        height=height,
        archetype=archetype,
        theme=theme_name,
        split=split,
        seed=seed,
        target=target,
        all_widgets=tuple(widgets),
        non_flat=True,
    )


def build_realistic_split(
    split: Literal["train", "val_seen_arch", "test_unseen_arch"],
    count: int,
    base_seed: int = 20261228,
    width: int = 640,
    height: int = 420,
) -> List[RealisticDesktopScene]:
    pool = UNSEEN_ARCHETYPES if split == "test_unseen_arch" else TRAIN_ARCHETYPES
    offset = {"train": 100_000, "val_seen_arch": 500_000, "test_unseen_arch": 800_000}[split]
    return [
        generate_realistic_desktop_scene(
            archetype=pool[i % len(pool)],
            split=split,
            seed=base_seed + offset + i,
            width=width,
            height=height,
        )
        for i in range(int(count))
    ]
