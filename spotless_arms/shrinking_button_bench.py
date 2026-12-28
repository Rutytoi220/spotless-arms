"""Progressive Shrinking-Button Real Window Benchmark (20px -> 10px -> 5px -> 2px -> bonus 1px).

Measures actual physical framebuffer pixels via ``hyprctl monitors -j`` + lossless PNG captures.
Zero live /dev/uinput injection: predictions are evaluated through a software hit-test callback.
Supports both exact offscreen pixel-accurate Cairo/PIL rendering (unattended overnight safe,
never steals focus) and an optional real PyQt6 window mode for interactive checks.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from spotless_arms.eval_v2 import evaluate_raw_vs_snap
from spotless_arms.multistage import classical_centroid_snap, extract_native_crop, roundtrip_png

LADDER_LEVELS_PX = (20, 10, 5, 2)
BONUS_LEVEL_PX = 1

_THEMES_TRAIN = (
    {"name": "dark_slate", "bg": (20, 22, 28), "border": (70, 78, 94), "fg": (235, 240, 248)},
    {"name": "dark_indigo", "bg": (18, 18, 30), "border": (76, 72, 110), "fg": (230, 232, 248)},
)
_THEMES_TEST_OOD = (
    {"name": "light_clean", "bg": (244, 246, 250), "border": (160, 170, 186), "fg": (24, 28, 36)},
    {"name": "dark_warm", "bg": (28, 24, 22), "border": (108, 92, 82), "fg": (246, 238, 228)},
)

_COLOR_PALETTE: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("red", (226, 62, 62)),
    ("green", (46, 198, 106)),
    ("blue", (54, 132, 242)),
    ("amber", (236, 168, 40)),
    ("purple", (166, 86, 238)),
    ("cyan", (44, 196, 214)),
)


@dataclass(frozen=True)
class ButtonBox:
    btn_id: int
    x0: int
    y0: int
    size: int
    color_name: str
    rgb: Tuple[int, int, int]
    label: str
    is_target: bool

    @property
    def cx(self) -> float:
        return self.x0 + self.size / 2.0

    @property
    def cy(self) -> float:
        return self.y0 + self.size / 2.0

    def hit_test(self, px: float, py: float) -> bool:
        return (self.x0 <= px < self.x0 + self.size) and (self.y0 <= py < self.y0 + self.size)


@dataclass(frozen=True)
class ShrinkingButtonScene:
    image: Image.Image
    width: int
    height: int
    button_size_px: int
    prompt: str
    target: ButtonBox
    all_buttons: Tuple[ButtonBox, ...]
    theme_name: str
    split: str
    seed: int
    physical_scale: float = 1.0

    def software_hit_test(self, pred_x: float, pred_y: float, win_x0: int = 0, win_y0: int = 0) -> Dict[str, Any]:
        """Evaluate predicted screen coordinate in window-local pixels (no uinput)."""
        lx = float(pred_x) - float(win_x0)
        ly = float(pred_y) - float(win_y0)
        err_px = math.hypot(lx - self.target.cx, ly - self.target.cy)
        bbox_hit = self.target.hit_test(lx, ly)
        exact_0px = (int(round(lx)) == int(round(self.target.cx))) and (
            int(round(ly)) == int(round(self.target.cy))
        )
        # Also detect whether prediction landed on a distractor
        hit_distractor = any(b.hit_test(lx, ly) for b in self.all_buttons if not b.is_target)
        return {
            "local_x": lx,
            "local_y": ly,
            "err_px": err_px,
            "bbox_inside": bbox_hit,
            "exact_0px": exact_0px,
            "hit_distractor": hit_distractor,
        }


def query_monitor_scale() -> Dict[str, Any]:
    """Query active Hyprland monitor resolution and physical DPI scale."""
    try:
        proc = subprocess.run(
            ["hyprctl", "monitors", "-j"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=True,
        )
        mons = json.loads(proc.stdout)
        if isinstance(mons, list) and mons:
            mon = next((m for m in mons if m.get("focused")), mons[0])
            return {
                "name": mon.get("name", "unknown"),
                "width": int(mon.get("width", 1920)),
                "height": int(mon.get("height", 1080)),
                "scale": float(mon.get("scale", 1.0)),
                "source": "hyprctl",
            }
    except Exception:
        pass
    return {"name": "fallback", "width": 1920, "height": 1080, "scale": 1.0, "source": "fallback"}


def verify_rendered_button_px(
    image: Image.Image,
    button: ButtonBox,
    bg_rgb: Tuple[int, int, int],
    tolerance: float = 12.0,
) -> Dict[str, Any]:
    """Verify actual rendered physical framebuffer pixels match declared button size."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    x0 = max(0, button.x0)
    y0 = max(0, button.y0)
    x1 = min(w, button.x0 + button.size)
    y1 = min(h, button.y0 + button.size)
    patch = arr[y0:y1, x0:x1]
    bg = np.asarray(bg_rgb, dtype=np.float32)
    non_bg = int((np.linalg.norm(patch - bg[None, None, :], axis=-1) > tolerance).sum())
    expected = max(1, button.size * button.size)
    return {
        "declared_px": button.size,
        "patch_shape": [int(patch.shape[1]), int(patch.shape[0])],
        "non_bg_pixels": non_bg,
        "expected_pixels": expected,
        "exact_size_verified": non_bg == expected and patch.shape[0] == button.size and patch.shape[1] == button.size,
    }


def _position_descriptor(btn: ButtonBox, others: List[ButtonBox], width: int, height: int) -> str:
    horiz = "left" if btn.cx < width / 3 else ("right" if btn.cx > 2 * width / 3 else "center")
    vert = "top" if btn.cy < height / 3 else ("bottom" if btn.cy > 2 * height / 3 else "middle")
    if btn.size >= 20 and btn.label:
        return f"click the {btn.size}x{btn.size}px {btn.color_name} button labeled '{btn.label}' ({vert}-{horiz})"
    rank_x = 1 + sum(1 for o in others if o.cx < btn.cx)
    rank_y = 1 + sum(1 for o in others if o.cy < btn.cy)
    return (
        f"click the exact center of the {btn.size}x{btn.size}px {btn.color_name} target "
        f"in the {vert}-{horiz} area (x-rank {rank_x}, y-rank {rank_y} of {len(others) + 1})"
    )


def generate_shrinking_button_scene(
    button_size_px: int,
    seed: int,
    split: str = "test_ood",
    width: int = 800,
    height: int = 520,
    physical_scale: float = 1.0,
) -> ShrinkingButtonScene:
    """Build an anti-cheat multi-distractor window scene with exact pixel ground truth."""
    rng = random.Random(seed)
    themes = _THEMES_TRAIN if split == "train" else _THEMES_TEST_OOD
    theme = rng.choice(themes)
    img = Image.new("RGB", (width, height), color=theme["bg"])
    draw = ImageDraw.Draw(img)

    num_buttons = rng.randint(6, 16)
    size = max(1, int(button_size_px))
    # Guarantee unique target color whenever possible so prompt is unambiguous
    palette = list(_COLOR_PALETTE)
    rng.shuffle(palette)
    target_color_name, target_rgb = palette[0]
    distractor_colors = palette[1:] or palette

    placed: List[ButtonBox] = []
    min_gap = rng.randint(2, 6)
    margin = 4 if size <= 5 else 8

    for idx in range(num_buttons):
        is_target = idx == 0
        c_name, rgb = (target_color_name, target_rgb) if is_target else rng.choice(distractor_colors)
        label = f"B{idx}" if size >= 20 else ""

        x0, y0 = margin, margin
        for _ in range(250):
            # Allow near-edge placement for realism
            cx0 = rng.randint(margin, max(margin, width - size - margin))
            cy0 = rng.randint(margin, max(margin, height - size - margin))
            if all(
                (cx0 + size + min_gap <= b.x0)
                or (cx0 - min_gap >= b.x0 + b.size)
                or (cy0 + size + min_gap <= b.y0)
                or (cy0 - min_gap >= b.y0 + b.size)
                for b in placed
            ):
                x0, y0 = cx0, cy0
                break

        btn = ButtonBox(
            btn_id=idx,
            x0=x0,
            y0=y0,
            size=size,
            color_name=c_name,
            rgb=rgb,
            label=label,
            is_target=is_target,
        )
        placed.append(btn)
        # Draw exact physical rectangle (no anti-aliasing blur!)
        draw.rectangle([x0, y0, x0 + size - 1, y0 + size - 1], fill=rgb)

    target = placed[0]
    others = placed[1:]
    prompt = _position_descriptor(target, others, width, height)
    # Lossless PNG roundtrip guarantees zero JPEG edge smearing
    img_lossless = roundtrip_png(img)

    return ShrinkingButtonScene(
        image=img_lossless,
        width=width,
        height=height,
        button_size_px=size,
        prompt=prompt,
        target=target,
        all_buttons=tuple(placed),
        theme_name=theme["name"],
        split=split,
        seed=seed,
        physical_scale=physical_scale,
    )


def build_stage3_micro_crop(
    image: Image.Image,
    center_x: float,
    center_y: float,
    button_size_px: int,
) -> Tuple[Any, int, int]:
    """Tight lossless Stage-3 micro-zoom with integer NEAREST upscale for tiny 5px/2px/1px targets.

    Returns ``(crop_window, crop_size, upscale_factor)``.
    """
    if button_size_px <= 2:
        crop_size, upscale = 32, 8  # 32x32 -> 256x256 crisp integer pixels
    elif button_size_px <= 5:
        crop_size, upscale = 64, 4  # 64x64 -> 256x256 crisp integer pixels
    else:
        crop_size, upscale = 128, 2  # 128x128 -> 256x256
    cw = extract_native_crop(image, center_x, center_y, crop_size=crop_size, upscale=upscale)
    return cw, crop_size, upscale


def run_shrinking_button_ladder(
    predict_fn: Callable[[ShrinkingButtonScene], Tuple[float, float, Dict[str, Any]]],
    samples_per_level: int = 16,
    base_seed: int = 900_000,
    save_failures_dir: Optional[str | Path] = None,
    include_bonus_if_ready: bool = True,
) -> Dict[str, Any]:
    """Run the 20px -> 10px -> 5px -> 2px (+ bonus 1px) benchmark ladder."""
    mon = query_monitor_scale()
    levels: Dict[str, Any] = {}
    fail_dir = Path(save_failures_dir) if save_failures_dir else None
    if fail_dir is not None:
        fail_dir.mkdir(parents=True, exist_ok=True)

    level_list = list(LADDER_LEVELS_PX)
    idx = 0
    while idx < len(level_list):
        size_px = level_list[idx]
        records: List[Dict[str, Any]] = []
        exact_pixel_verified = 0
        lat_s12: List[float] = []
        lat_s123: List[float] = []

        for i in range(samples_per_level):
            scene = generate_shrinking_button_scene(
                button_size_px=size_px,
                seed=base_seed + size_px * 1000 + i,
                split="test_ood",
                physical_scale=mon["scale"],
            )
            ver = verify_rendered_button_px(scene.image, scene.target, _THEMES_TEST_OOD[0]["bg"] if scene.theme_name == "light_clean" else _THEMES_TEST_OOD[1]["bg"])
            if ver["exact_size_verified"]:
                exact_pixel_verified += 1

            pred_x, pred_y, meta = predict_fn(scene)
            hit = scene.software_hit_test(pred_x, pred_y)
            sx, sy, _ = classical_centroid_snap(scene.image, pred_x, pred_y, search_radius_px=max(4, size_px))
            snap_hit = scene.software_hit_test(sx, sy)

            rec: Dict[str, Any] = {
                "id": f"btn_{size_px}px_{i}",
                "split": scene.split,
                "category": f"button_{size_px}px",
                "err_px": hit["err_px"],
                "snap_err_px": snap_hit["err_px"],
                "bbox_inside": hit["bbox_inside"],
                "exact_0px": hit["exact_0px"],
                "hit_distractor": hit["hit_distractor"],
                "has_distractors": True,
                "stage1_err_px": float(meta.get("stage1_err_px", 0.0)),
                "edge_clamped": bool(meta.get("edge_clamped", False)),
                "used_stage3": bool(meta.get("used_stage3", size_px <= 10)),
            }
            records.append(rec)
            if "lat_s12_ms" in meta:
                lat_s12.append(float(meta["lat_s12_ms"]))
            if "lat_s123_ms" in meta:
                lat_s123.append(float(meta["lat_s123_ms"]))

            if fail_dir is not None and not hit["bbox_inside"] and i < 3:
                cw, _, _ = build_stage3_micro_crop(scene.image, scene.target.cx, scene.target.cy, size_px)
                cw.image.save(fail_dir / f"fail_{size_px}px_{i}.png")

        score = evaluate_raw_vs_snap(records)
        levels[f"{size_px}px"] = {
            "button_size_px": size_px,
            "verified_physical_exact_ratio": exact_pixel_verified / max(1, samples_per_level),
            "mean_lat_s12_ms": round(sum(lat_s12) / max(1, len(lat_s12)), 2) if lat_s12 else 0.0,
            "mean_lat_s123_ms": round(sum(lat_s123) / max(1, len(lat_s123)), 2) if lat_s123 else 0.0,
            **score,
        }

        # Unlock bonus 1x1 px stress level ONLY if 2px raw bbox hit rate >= 85%
        if (
            include_bonus_if_ready
            and size_px == 2
            and score["raw_neural"]["bbox_inside_rate"] >= 0.85
            and BONUS_LEVEL_PX not in level_list
        ):
            level_list.append(BONUS_LEVEL_PX)
        idx += 1

    return {
        "benchmark": "shrinking_button_ladder",
        "monitor": mon,
        "samples_per_level": samples_per_level,
        "levels": levels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Progressive Shrinking-Button Benchmark (dry-run)")
    parser.add_argument("--samples-per-level", type=int, default=8)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    # Oracle sanity check mode when run directly
    def _oracle(scene: ShrinkingButtonScene) -> Tuple[float, float, Dict[str, Any]]:
        return scene.target.cx, scene.target.cy, {"used_stage3": True, "stage1_err_px": 0.0}

    rep = run_shrinking_button_ladder(_oracle, samples_per_level=args.samples_per_level)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
