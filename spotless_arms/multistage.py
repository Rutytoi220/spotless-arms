"""Multi-stage coarse-to-fine foveated cropping and lossless capture helpers.

Pipeline stages:
  Stage 1 (Global):    full frame -> coarse (x1, y1) + estimated bbox/uncertainty
  Stage 2 (1:1 Zoom):  lossless 448x448 native crop around (x1, y1) -> offset (dx, dy)
  Stage 3 (Micro):     optional tight 128x128 or 64x64 crop (2x/4x nearest-neighbor upscale)
                       when target bbox <= 32 px or Stage 2 uncertainty stays high

Includes an explicitly isolated classical centroid/edge snap helper so raw neural error
and optional classical snapping are ALWAYS reported as separate metric rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CropWindow:
    """Native-resolution crop metadata mapping crop-local [0,1] back to full-frame px."""

    image: Image.Image
    x0: int
    y0: int
    crop_w: int
    crop_h: int
    full_w: int
    full_h: int
    scale: float = 1.0
    edge_clamped: bool = False

    def local_norm_to_global_px(self, u: float, v: float) -> Tuple[float, float]:
        u_c = max(0.0, min(1.0, float(u)))
        v_c = max(0.0, min(1.0, float(v)))
        gx = self.x0 + u_c * self.crop_w
        gy = self.y0 + v_c * self.crop_h
        return gx, gy

    def global_px_to_local_norm(self, gx: float, gy: float) -> Tuple[float, float]:
        u = (float(gx) - self.x0) / max(1.0, float(self.crop_w))
        v = (float(gy) - self.y0) / max(1.0, float(self.crop_h))
        return u, v

    def contains_global_px(self, gx: float, gy: float) -> bool:
        return (self.x0 <= gx <= self.x0 + self.crop_w) and (self.y0 <= gy <= self.y0 + self.crop_h)


def roundtrip_jpeg(image: Image.Image, quality: int = 80) -> Image.Image:
    """Simulate JPEG compression loss for isolated PNG vs JPEG ablation."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def roundtrip_png(image: Image.Image) -> Image.Image:
    """Lossless PNG roundtrip for Stage 2/3 fine crops."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def extract_native_crop(
    image: Image.Image,
    center_x_px: float,
    center_y_px: float,
    crop_size: int = 448,
    upscale: int = 1,
    jitter_px: float = 0.0,
    rng: Optional[random.Random] = None,
) -> CropWindow:
    """Extract a 1:1 native crop centered at (center_x_px, center_y_px) with edge clamping."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    full_w, full_h = image.size

    cx = float(center_x_px)
    cy = float(center_y_px)
    if jitter_px > 0.0:
        gen = rng if rng is not None else random
        cx += gen.uniform(-jitter_px, jitter_px)
        cy += gen.uniform(-jitter_px, jitter_px)

    cw = min(int(crop_size), full_w)
    ch = min(int(crop_size), full_h)
    raw_x0 = int(round(cx - cw / 2.0))
    raw_y0 = int(round(cy - ch / 2.0))

    x0 = max(0, min(full_w - cw, raw_x0))
    y0 = max(0, min(full_h - ch, raw_y0))
    clamped = (x0 != raw_x0) or (y0 != raw_y0)

    crop = image.crop((x0, y0, x0 + cw, y0 + ch))
    scale = float(max(1, int(upscale)))
    if scale > 1.0:
        crop = crop.resize(
            (int(round(cw * scale)), int(round(ch * scale))),
            Image.Resampling.NEAREST,
        )

    return CropWindow(
        image=crop,
        x0=x0,
        y0=y0,
        crop_w=cw,
        crop_h=ch,
        full_w=full_w,
        full_h=full_h,
        scale=scale,
        edge_clamped=clamped,
    )


def should_run_stage3(
    pred_bbox_w_px: float,
    pred_bbox_h_px: float,
    uncertainty: float = 0.0,
    size_threshold_px: float = 32.0,
    uncertainty_threshold: float = 1.5,
) -> bool:
    """Decide whether to trigger Stage 3 micro-zoom refinement."""
    min_dim = min(float(pred_bbox_w_px), float(pred_bbox_h_px))
    max_dim = max(float(pred_bbox_w_px), float(pred_bbox_h_px))
    return (max_dim <= size_threshold_px) or (min_dim <= size_threshold_px * 0.75) or (
        float(uncertainty) >= uncertainty_threshold
    )


def classical_centroid_snap(
    image: Image.Image,
    pred_x_px: float,
    pred_y_px: float,
    search_radius_px: int = 8,
    bg_tolerance: float = 18.0,
) -> Tuple[float, float, bool]:
    """Optional classical local edge/foreground centroid snap within a tiny radius.

    ALWAYS evaluate & report this separately from raw neural accuracy.
    Returns ``(snapped_x, snapped_y, did_snap)``.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    cx = int(round(max(0, min(w - 1, pred_x_px))))
    cy = int(round(max(0, min(h - 1, pred_y_px))))
    r = max(2, int(search_radius_px))

    x0 = max(0, cx - r)
    y0 = max(0, cy - r)
    x1 = min(w, cx + r + 1)
    y1 = min(h, cy + r + 1)
    patch = arr[y0:y1, x0:x1]
    if patch.size == 0:
        return float(pred_x_px), float(pred_y_px), False

    # Estimate local background color from patch border pixels
    border = np.concatenate(
        [patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]],
        axis=0,
    )
    if border.shape[0] == 0:
        return float(pred_x_px), float(pred_y_px), False
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(patch - bg[None, None, :], axis=-1)
    mask = dist > bg_tolerance

    if int(mask.sum()) < 4 or int(mask.sum()) > int(mask.size * 0.9):
        return float(pred_x_px), float(pred_y_px), False

    ys, xs = np.nonzero(mask)
    snap_x = float(x0) + float(xs.mean())
    snap_y = float(y0) + float(ys.mean())
    # Never snap further than search_radius_px
    if np.hypot(snap_x - pred_x_px, snap_y - pred_y_px) > float(search_radius_px):
        return float(pred_x_px), float(pred_y_px), False
    return snap_x, snap_y, True
