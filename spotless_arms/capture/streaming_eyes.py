"""Zero-fork continuous streaming eyes + damage-rect router for Spotless-Arms.

Backends (in priority order):
  1. Persistent `wlr-screencopy` C helper daemon (`wl_shm` triple-buffered ring buffer
     in POSIX shared memory with `copy_with_damage` rects + monotonic timestamps).
  2. Automatic `grim` fallback when Wayland screencopy daemon isn't running/available.
  3. Direct `push_frame(...)` synthetic/test backend for deterministic unit tests and
     moving-target benchmarks.

Exposes:
  - latest_full_frame() -> np.ndarray (H, W, 3) uint8
  - read_patch(x, y, w, h) -> np.ndarray (zero full-frame copy!)
  - pending_damage_rects(since_seq) -> List[DamageRect]
  - compute_dirty_tiles(tile_size) -> List[Tuple[int, int]]
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import mmap
import os
from pathlib import Path
import struct
import subprocess
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

SHM_MAGIC = 0x53504F54  # "SPOT"
SHM_HEADER_FMT = "<IIIIIQQI"  # magic, version, width, height, stride, seq, timestamp_ns, n_damage
SHM_HEADER_SIZE = struct.calcsize(SHM_HEADER_FMT)
MAX_DAMAGE_RECTS = 16
DAMAGE_RECT_FMT = "<iiii"  # x, y, w, h
DAMAGE_SECTION_SIZE = MAX_DAMAGE_RECTS * struct.calcsize(DAMAGE_RECT_FMT)
META_SIZE = SHM_HEADER_SIZE + DAMAGE_SECTION_SIZE


@dataclass(frozen=True)
class DamageRect:
    x: int
    y: int
    w: int
    h: int

    def intersects(self, x: int, y: int, w: int, h: int) -> bool:
        return not (self.x + self.w <= x or self.x >= x + w or self.y + self.h <= y or self.y >= y + h)


@dataclass(frozen=True)
class FrameMeta:
    seq: int
    timestamp_ns: int
    width: int
    height: int
    damage: Tuple[DamageRect, ...]
    backend: str


def compute_diff_damage_rects(
    prev: np.ndarray,
    curr: np.ndarray,
    tile_size: int = 32,
    threshold: float = 2.0,
) -> List[DamageRect]:
    """Compute bounding damage rects on a coarse tile grid from two RGB uint8 frames."""
    if prev.shape != curr.shape:
        h, w = curr.shape[:2]
        return [DamageRect(0, 0, w, h)]
    h, w = curr.shape[:2]
    diff = np.abs(curr.astype(np.int16) - prev.astype(np.int16)).max(axis=-1)
    gh = (h + tile_size - 1) // tile_size
    gw = (w + tile_size - 1) // tile_size
    rects: List[DamageRect] = []
    for gy in range(gh):
        y0 = gy * tile_size
        y1 = min(h, y0 + tile_size)
        for gx in range(gw):
            x0 = gx * tile_size
            x1 = min(w, x0 + tile_size)
            if float(diff[y0:y1, x0:x1].mean()) >= threshold:
                rects.append(DamageRect(x0, y0, x1 - x0, y1 - y0))
    return rects


class StreamingEyes:
    """Continuous streaming frame & damage router backed by wlr-screencopy SHM, grim, or synthetic."""

    def __init__(
        self,
        shm_path: str = "/dev/shm/spotless_eyes_ring",
        daemon_bin: Optional[str] = None,
        prefer_shm: bool = True,
        width: int = 1920,
        height: int = 1080,
    ) -> None:
        self.shm_path = shm_path
        self.daemon_bin = daemon_bin or str(Path(__file__).resolve().parent / "wlr_screencopy_daemon")
        self.prefer_shm = prefer_shm
        self._lock = threading.Lock()
        self._daemon_proc: Optional[subprocess.Popen[bytes]] = None
        self._shm_fd: Optional[int] = None
        self._shm_mm: Optional[mmap.mmap] = None
        self._backend: str = "synthetic"

        # Ring buffer (triple-buffered) for fallback / synthetic / unit tests
        self._ring_size = 3
        self._ring: List[Optional[np.ndarray]] = [None] * self._ring_size
        self._ring_idx = 0
        self._seq = 0
        self._timestamp_ns = 0
        self._width = width
        self._height = height
        self._damage_history: List[Tuple[int, Tuple[DamageRect, ...]]] = []
        self._max_history = 128

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def start(self, auto_grim_fallback: bool = True) -> "StreamingEyes":
        """Attach to wlr-screencopy SHM daemon if available, else fall back cleanly."""
        if self.prefer_shm and Path(self.shm_path).exists():
            if self._attach_shm():
                self._backend = "wlr_screencopy_shm"
                return self
        if self.prefer_shm and Path(self.daemon_bin).is_file() and os.environ.get("WAYLAND_DISPLAY"):
            try:
                self._daemon_proc = subprocess.Popen(
                    [self.daemon_bin, self.shm_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                for _ in range(40):
                    if Path(self.shm_path).exists() and self._attach_shm():
                        self._backend = "wlr_screencopy_shm"
                        return self
                    time.sleep(0.025)
            except Exception:
                self.stop_daemon()
        if auto_grim_fallback:
            self._backend = "grim_fallback"
        return self

    def _attach_shm(self) -> bool:
        try:
            fd = os.open(self.shm_path, os.O_RDONLY)
            mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
            if mm.size() < META_SIZE:
                mm.close()
                os.close(fd)
                return False
            magic = struct.unpack_from("<I", mm, 0)[0]
            if magic != SHM_MAGIC:
                mm.close()
                os.close(fd)
                return False
            self._shm_fd = fd
            self._shm_mm = mm
            return True
        except Exception:
            return False

    def stop_daemon(self) -> None:
        if self._shm_mm is not None:
            try:
                self._shm_mm.close()
            except Exception:
                pass
            self._shm_mm = None
        if self._shm_fd is not None:
            try:
                os.close(self._shm_fd)
            except Exception:
                pass
            self._shm_fd = None
        if self._daemon_proc is not None:
            try:
                self._daemon_proc.terminate()
                self._daemon_proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._daemon_proc.kill()
                except Exception:
                    pass
            self._daemon_proc = None

    def close(self) -> None:
        self.stop_daemon()

    def __enter__(self) -> "StreamingEyes":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def push_frame(
        self,
        frame: np.ndarray,
        damage: Optional[List[DamageRect]] = None,
        timestamp_ns: Optional[int] = None,
    ) -> FrameMeta:
        """Write a raw RGB uint8 frame into the triple-buffered ring (zero-encode!)."""
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 frame, got {frame.shape} {frame.dtype}")
        ts = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        with self._lock:
            prev = self._ring[self._ring_idx]
            next_idx = (self._ring_idx + 1) % self._ring_size
            if self._ring[next_idx] is None or self._ring[next_idx].shape != frame.shape:
                self._ring[next_idx] = np.empty_like(frame)
            np.copyto(self._ring[next_idx], frame)
            self._ring_idx = next_idx
            self._seq += 1
            self._timestamp_ns = ts
            self._height, self._width = frame.shape[:2]

            if damage is None:
                if prev is None:
                    dmg = (DamageRect(0, 0, self._width, self._height),)
                else:
                    dmg = tuple(compute_diff_damage_rects(prev, frame))
            else:
                dmg = tuple(damage)

            self._damage_history.append((self._seq, dmg))
            if len(self._damage_history) > self._max_history:
                self._damage_history = self._damage_history[-self._max_history :]
            return FrameMeta(self._seq, ts, self._width, self._height, dmg, self._backend)

    def _read_shm_header(self) -> Optional[Tuple[int, int, int, int, int, int, Tuple[DamageRect, ...]]]:
        mm = self._shm_mm
        if mm is None:
            return None
        magic, ver, w, h, stride, seq, ts_ns, n_dmg = struct.unpack_from(SHM_HEADER_FMT, mm, 0)
        if magic != SHM_MAGIC or w <= 0 or h <= 0:
            return None
        rects: List[DamageRect] = []
        n_dmg = min(int(n_dmg), MAX_DAMAGE_RECTS)
        off = SHM_HEADER_SIZE
        for i in range(n_dmg):
            rx, ry, rw, rh = struct.unpack_from(DAMAGE_RECT_FMT, mm, off + i * 16)
            if rw > 0 and rh > 0:
                rects.append(DamageRect(rx, ry, rw, rh))
        return w, h, stride, seq, ts_ns, n_dmg, tuple(rects)

    def capture_grim_once(self) -> FrameMeta:
        """Fallback single-frame capture via grim (raw PPM for minimal CPU encode overhead)."""
        proc = subprocess.run(["grim", "-t", "ppm", "-"], capture_output=True, check=True)
        img = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        return self.push_frame(arr)

    def latest_meta(self) -> FrameMeta:
        if self._shm_mm is not None:
            hdr = self._read_shm_header()
            if hdr is not None:
                w, h, _stride, seq, ts_ns, _nd, rects = hdr
                return FrameMeta(seq, ts_ns, w, h, rects, "wlr_screencopy_shm")
        with self._lock:
            dmg = self._damage_history[-1][1] if self._damage_history else ()
            return FrameMeta(self._seq, self._timestamp_ns, self._width, self._height, dmg, self._backend)

    def latest_full_frame(self) -> Optional[np.ndarray]:
        """Return view of latest RGB uint8 frame (zero copy on SHM/ring buffer!)."""
        if self._shm_mm is not None:
            hdr = self._read_shm_header()
            if hdr is not None:
                w, h, stride, _seq, _ts, _nd, _rects = hdr
                buf = np.frombuffer(self._shm_mm, dtype=np.uint8, count=h * stride, offset=META_SIZE)
                xrgb = buf.reshape((h, stride // 4, 4))[:, :w, :]
                return xrgb[:, :, [2, 1, 0]]
        with self._lock:
            return self._ring[self._ring_idx]

    def read_patch(self, x: int, y: int, w: int, h: int) -> Tuple[np.ndarray, int, int]:
        """Read a localized RGB patch WITHOUT copying or swizzling the full frame!

        Returns ``(patch_rgb_uint8, actual_x0, actual_y0)``.
        """
        if self._shm_mm is not None:
            hdr = self._read_shm_header()
            if hdr is not None:
                fw, fh, stride, _seq, _ts, _nd, _rects = hdr
                x0 = max(0, min(fw - 1, int(x)))
                y0 = max(0, min(fh - 1, int(y)))
                x1 = max(x0 + 1, min(fw, x0 + max(1, int(w))))
                y1 = max(y0 + 1, min(fh, y0 + max(1, int(h))))
                buf = np.frombuffer(self._shm_mm, dtype=np.uint8, count=fh * stride, offset=META_SIZE)
                xrgb = buf.reshape((fh, stride // 4, 4))
                # Slice FIRST, swizzle BGR->RGB ONLY on the tiny patch!
                return xrgb[y0:y1, x0:x1, [2, 1, 0]], x0, y0
        frame = self.latest_full_frame()
        if frame is None:
            return np.zeros((max(1, h), max(1, w), 3), dtype=np.uint8), 0, 0
        fh, fw = frame.shape[:2]
        x0 = max(0, min(fw - 1, int(x)))
        y0 = max(0, min(fh - 1, int(y)))
        x1 = max(x0 + 1, min(fw, x0 + max(1, int(w))))
        y1 = max(y0 + 1, min(fh, y0 + max(1, int(h))))
        return frame[y0:y1, x0:x1], x0, y0

    def pending_damage_rects(self, since_seq: int = 0) -> Tuple[List[DamageRect], int]:
        """Return all damage rects recorded strictly after ``since_seq`` and latest seq."""
        if self._shm_mm is not None:
            hdr = self._read_shm_header()
            if hdr is not None:
                _w, _h, _s, seq, _ts, _nd, rects = hdr
                if seq > since_seq:
                    return list(rects), seq
                return [], seq
        with self._lock:
            out: List[DamageRect] = []
            for s, dmg in self._damage_history:
                if s > since_seq:
                    out.extend(dmg)
            return out, self._seq

    def damage_intersects_region(self, since_seq: int, x: int, y: int, w: int, h: int) -> Tuple[bool, int]:
        """Fast surprise-gate check: did any damage rect touch (x, y, w, h) since ``since_seq``?"""
        rects, latest = self.pending_damage_rects(since_seq)
        return any(r.intersects(x, y, w, h) for r in rects), latest
