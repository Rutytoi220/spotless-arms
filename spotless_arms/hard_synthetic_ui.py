"""Hard multi-tier synthetic UI generator with strictly disjoint splits.

Splits:
  - train:           standard + tiny_dense + dark/neutral themes
  - val_standard:    unseen standard controls (disjoint seed & label templates)
  - val_tiny_dense:  unseen tiny/dense targets (6x6 to 24x24 px)
  - val_ood_theme:   unseen light/high-contrast/solarized themes & layouts

Exact float ground-truth center (x_gt, y_gt) + bbox (w, h) in native pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Literal, Tuple

from PIL import Image, ImageDraw

SplitName = Literal["train", "val_standard", "val_tiny_dense", "val_ood_theme"]


@dataclass(frozen=True)
class UITargetSample:
    """Single synthetic UI grounding sample with exact float geometry."""

    image: Image.Image
    prompt: str
    x_gt: float
    y_gt: float
    bbox_w: float
    bbox_h: float
    width: int
    height: int
    category: str
    split: str
    has_distractors: bool = False
    is_tiny: bool = False

    @property
    def x_norm(self) -> float:
        return self.x_gt / float(self.width)

    @property
    def y_norm(self) -> float:
        return self.y_gt / float(self.height)

    @property
    def bbox_w_norm(self) -> float:
        return self.bbox_w / float(self.width)

    @property
    def bbox_h_norm(self) -> float:
        return self.bbox_h / float(self.height)


_TRAIN_THEMES = [
    {"bg": (22, 24, 30), "win": (34, 38, 46), "border": (68, 76, 92), "fg": (228, 232, 240), "accent": (88, 166, 255)},
    {"bg": (18, 20, 26), "win": (28, 32, 40), "border": (58, 64, 78), "fg": (215, 222, 235), "accent": (124, 92, 255)},
    {"bg": (28, 28, 34), "win": (40, 42, 52), "border": (82, 86, 104), "fg": (240, 240, 245), "accent": (64, 200, 140)},
]

_OOD_THEMES = [
    # Light theme
    {"bg": (242, 244, 248), "win": (255, 255, 255), "border": (190, 198, 210), "fg": (28, 32, 40), "accent": (30, 102, 245)},
    # High-contrast theme
    {"bg": (0, 0, 0), "win": (12, 12, 12), "border": (255, 255, 0), "fg": (255, 255, 255), "accent": (0, 255, 255)},
    # Solarized-like warm theme
    {"bg": (253, 246, 227), "win": (238, 232, 213), "border": (147, 161, 161), "fg": (88, 110, 117), "accent": (203, 75, 22)},
]

_TRAIN_LABELS = ("Save", "Open", "Cancel", "Apply", "Run", "Build", "Settings", "Search", "Copy", "Paste")
_VAL_LABELS = ("Export", "Commit", "Dismiss", "Confirm", "Deploy", "Inspect", "Preferences", "Filter", "Duplicate", "Archive")

_TINY_CATEGORIES = (
    "window_close_x",
    "window_min_btn",
    "window_max_btn",
    "tab_close_x",
    "tray_icon",
    "gutter_dot",
    "thin_scrollbar_thumb",
    "terminal_cell",
)

_STANDARD_CATEGORIES = (
    "button",
    "checkbox",
    "input_field",
    "context_menu_row",
    "sidebar_item",
)


def _prompt_for_target(category: str, label: str, split: str, idx: int) -> str:
    if split == "train":
        templates = (
            f"click the {label} {category.replace('_', ' ')}",
            f"select {category.replace('_', ' ')} '{label}'",
            f"move cursor to {label}",
        )
    else:
        templates = (
            f"target the {label} control ({category.replace('_', ' ')})",
            f"press {category.replace('_', ' ')} labeled {label}",
            f"point directly at {label}",
        )
    return templates[idx % len(templates)]


def _draw_non_overlapping_box(
    occupied: List[Tuple[float, float, float, float]],
    w: float,
    h: float,
    canvas_w: int,
    canvas_h: int,
    rng: random.Random,
    margin: float = 8.0,
) -> Tuple[float, float]:
    for _ in range(120):
        x0 = rng.uniform(margin, max(margin, canvas_w - w - margin))
        y0 = rng.uniform(margin, max(margin, canvas_h - h - margin))
        x1, y1 = x0 + w, y0 + h
        overlap = False
        for ox0, oy0, ox1, oy1 in occupied:
            if not (x1 + 2 < ox0 or x0 - 2 > ox1 or y1 + 2 < oy0 or y0 - 2 > oy1):
                overlap = True
                break
        if not overlap:
            occupied.append((x0, y0, x1, y1))
            return x0, y0
    # Fallback random placement
    x0 = rng.uniform(margin, max(margin, canvas_w - w - margin))
    y0 = rng.uniform(margin, max(margin, canvas_h - h - margin))
    occupied.append((x0, y0, x0 + w, y0 + h))
    return x0, y0


def _draw_tiny_widget(
    draw: ImageDraw.ImageDraw,
    category: str,
    x0: float,
    y0: float,
    w: float,
    h: float,
    theme: Dict[str, Tuple[int, int, int]],
    is_target: bool,
) -> None:
    color = theme["accent"] if is_target else theme["border"]
    fg = theme["fg"]
    rect = [x0, y0, x0 + w, y0 + h]

    if category == "window_close_x":
        bg = (220, 68, 72) if is_target else (120, 72, 76)
        draw.rectangle(rect, fill=bg, outline=theme["border"])
        pad = max(2.0, min(w, h) * 0.25)
        draw.line([(x0 + pad, y0 + pad), (x0 + w - pad, y0 + h - pad)], fill=(255, 255, 255), width=1)
        draw.line([(x0 + w - pad, y0 + pad), (x0 + pad, y0 + h - pad)], fill=(255, 255, 255), width=1)
    elif category == "window_min_btn":
        draw.rectangle(rect, fill=color, outline=theme["border"])
        draw.line([(x0 + 3, y0 + h - 4), (x0 + w - 3, y0 + h - 4)], fill=fg, width=1)
    elif category == "window_max_btn":
        draw.rectangle(rect, fill=color, outline=theme["border"])
        draw.rectangle([x0 + 3, y0 + 3, x0 + w - 3, y0 + h - 3], outline=fg, width=1)
    elif category == "tab_close_x":
        draw.rounded_rectangle(rect, radius=2, fill=color)
        pad = max(2.0, min(w, h) * 0.28)
        draw.line([(x0 + pad, y0 + pad), (x0 + w - pad, y0 + h - pad)], fill=fg, width=1)
        draw.line([(x0 + w - pad, y0 + pad), (x0 + pad, y0 + h - pad)], fill=fg, width=1)
    elif category == "gutter_dot":
        draw.ellipse(rect, fill=(235, 92, 92) if is_target else (105, 112, 128))
    elif category == "thin_scrollbar_thumb":
        draw.rounded_rectangle(rect, radius=2, fill=color)
    elif category == "terminal_cell":
        draw.rectangle(rect, fill=color if is_target else theme["win"], outline=theme["border"])
    else:  # tray_icon
        draw.ellipse(rect, fill=color, outline=fg)


def _draw_standard_widget(
    draw: ImageDraw.ImageDraw,
    category: str,
    x0: float,
    y0: float,
    w: float,
    h: float,
    label: str,
    theme: Dict[str, Tuple[int, int, int]],
    is_target: bool,
) -> None:
    rect = [x0, y0, x0 + w, y0 + h]
    fill = theme["accent"] if is_target else theme["win"]
    draw.rounded_rectangle(rect, radius=4, fill=fill, outline=theme["border"], width=1)
    tx = x0 + 8
    ty = y0 + max(2.0, h * 0.3)
    draw.text((tx, ty), label[:14], fill=theme["fg"])


def generate_ui_sample(
    split: SplitName,
    seed: int,
    width: int = 1280,
    height: int = 819,
    idx: int = 0,
) -> UITargetSample:
    """Generate a single deterministic synthetic UI sample for the requested split."""
    rng = random.Random(seed)
    themes = _OOD_THEMES if split == "val_ood_theme" else _TRAIN_THEMES
    theme = rng.choice(themes)
    labels = _TRAIN_LABELS if split == "train" else _VAL_LABELS

    img = Image.new("RGB", (width, height), color=theme["bg"])
    draw = ImageDraw.Draw(img)

    # Background tiled Hyprland-style windows
    num_windows = rng.randint(2, 4)
    occupied: List[Tuple[float, float, float, float]] = []
    for wi in range(num_windows):
        wx0 = rng.randint(12, max(16, width // 2))
        wy0 = rng.randint(28, max(32, height // 2))
        wx1 = min(width - 10, wx0 + rng.randint(220, max(240, width // 2)))
        wy1 = min(height - 10, wy0 + rng.randint(160, max(180, height // 2)))
        draw.rounded_rectangle([wx0, wy0, wx1, wy1], radius=6, fill=theme["win"], outline=theme["border"], width=2)
        draw.line([(wx0, wy0 + 26), (wx1, wy0 + 26)], fill=theme["border"], width=1)

    is_tiny = (split == "val_tiny_dense") or (split == "train" and rng.random() < 0.45) or (
        split == "val_ood_theme" and rng.random() < 0.5
    )

    if is_tiny:
        category = rng.choice(_TINY_CATEGORIES)
        if category == "thin_scrollbar_thumb":
            bw = float(rng.randint(6, 10))
            bh = float(rng.randint(18, 24))
        else:
            bw = float(rng.randint(6, 24))
            bh = float(rng.randint(6, 24))
    else:
        category = rng.choice(_STANDARD_CATEGORIES)
        bw = float(rng.randint(56, 150))
        bh = float(rng.randint(26, 44))

    label = rng.choice(labels)
    x0, y0 = _draw_non_overlapping_box(occupied, bw, bh, width, height, rng, margin=12.0)

    # Draw distractors (including identical duplicate shapes to test disambiguation)
    num_distractors = rng.randint(3, 8)
    for di in range(num_distractors):
        dx0, dy0 = _draw_non_overlapping_box(occupied, bw, bh, width, height, rng, margin=12.0)
        if is_tiny:
            _draw_tiny_widget(draw, category, dx0, dy0, bw, bh, theme, is_target=False)
        else:
            dlabel = rng.choice([l for l in labels if l != label])
            _draw_standard_widget(draw, category, dx0, dy0, bw, bh, dlabel, theme, is_target=False)

    # Draw actual target last (never occluded)
    if is_tiny:
        _draw_tiny_widget(draw, category, x0, y0, bw, bh, theme, is_target=True)
    else:
        _draw_standard_widget(draw, category, x0, y0, bw, bh, label, theme, is_target=True)

    return UITargetSample(
        image=img,
        prompt=_prompt_for_target(category, label, split, idx),
        x_gt=x0 + bw / 2.0,
        y_gt=y0 + bh / 2.0,
        bbox_w=bw,
        bbox_h=bh,
        width=width,
        height=height,
        category=category,
        split=split,
        has_distractors=True,
        is_tiny=is_tiny,
    )


def build_split(
    split: SplitName,
    count: int,
    base_seed: int,
    width: int = 1280,
    height: int = 819,
) -> List[UITargetSample]:
    """Build a deterministic list of synthetic UI samples with disjoint seeds per split."""
    split_offsets = {
        "train": 100_000,
        "val_standard": 200_000,
        "val_tiny_dense": 300_000,
        "val_ood_theme": 400_000,
    }
    offset = split_offsets[split]
    return [
        generate_ui_sample(split=split, seed=base_seed + offset + i, width=width, height=height, idx=i)
        for i in range(int(count))
    ]
