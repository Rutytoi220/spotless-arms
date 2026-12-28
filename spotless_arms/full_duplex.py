"""Full-duplex async visual servoing: Fast Spinal Loop (30-120 Hz) + Slow Cortex Loop (event-triggered).

Shared thread-safe AgentState decouples continuous cursor motion from VLM deliberation so
the agent moves *while* seeing — zero blink-loop freezing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from spotless_arms.capture.streaming_eyes import StreamingEyes


@dataclass
class TargetLock:
    x: float
    y: float
    w: float
    h: float
    template_patch: Optional[np.ndarray] = None
    z_target_latent: Optional[Any] = None
    version: int = 0
    timestamp_ns: int = 0


class Kalman2D:
    """Constant-velocity 2D Kalman tracker [x, y, vx, vy] for smooth target prediction."""

    def __init__(self, x0: float = 0.0, y0: float = 0.0, process_var: float = 40.0, meas_var: float = 1.5) -> None:
        self.x = float(x0)
        self.y = float(y0)
        self.vx = 0.0
        self.vy = 0.0
        self.p_pos = 4.0
        self.p_vel = 20.0
        self.q = float(process_var)
        self.r = float(meas_var)

    def reset(self, x: float, y: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.vx = 0.0
        self.vy = 0.0
        self.p_pos = 4.0
        self.p_vel = 20.0

    def predict(self, dt: float) -> Tuple[float, float]:
        dt = max(1e-4, min(0.2, float(dt)))
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.p_pos += self.p_vel * dt * dt + self.q * dt
        self.p_vel += self.q * dt
        return self.x, self.y

    def update(self, meas_x: float, meas_y: float, dt: float) -> Tuple[float, float, float]:
        """Update with measurement; return (x, y, innovation_err_px)."""
        dt = max(1e-4, min(0.2, float(dt)))
        ix = float(meas_x) - self.x
        iy = float(meas_y) - self.y
        innov = math.hypot(ix, iy)
        k_pos = self.p_pos / (self.p_pos + self.r)
        k_vel = min(0.6, k_pos / max(0.01, dt) * 0.12)
        self.x += k_pos * ix
        self.y += k_pos * iy
        self.vx = 0.7 * self.vx + k_vel * ix
        self.vy = 0.7 * self.vy + k_vel * iy
        self.p_pos *= (1.0 - k_pos)
        self.p_vel *= 0.9
        return self.x, self.y, innov


class AgentState:
    """Thread-safe shared working memory connecting Fast Spinal Loop & Slow Cortex Loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.target: Optional[TargetLock] = None
        self.cursor_x: float = 0.0
        self.cursor_y: float = 0.0
        self.confidence: float = 0.0
        self.innovation_px: float = 0.0
        self.cortex_needed: threading.Event = threading.Event()
        self.cortex_needed.set()
        self.cortex_runs: int = 0
        self.spinal_ticks: int = 0
        self.done: bool = False
        self.last_damage_seq: int = 0
        self.persistent_latent_h: Optional[Any] = None
        self.trajectory: List[Dict[str, float]] = []

    def set_target_lock(self, lock: TargetLock) -> None:
        with self._lock:
            self.target = lock
            self.confidence = 1.0
            self.cortex_runs += 1
            self.cortex_needed.clear()

    def get_target_lock(self) -> Optional[TargetLock]:
        with self._lock:
            return self.target

    def request_cortex(self) -> None:
        self.cortex_needed.set()


def fast_ncc_track(
    patch_rgb: np.ndarray,
    template_rgb: np.ndarray,
    x0: int,
    y0: int,
) -> Tuple[float, float, float]:
    """Ultra-fast normalized cross-correlation (NCC) template tracker in pure NumPy.

    Returns ``(global_center_x, global_center_y, confidence in [0, 1])``.
    """
    ph, pw = patch_rgb.shape[:2]
    th, tw = template_rgb.shape[:2]
    if th >= ph or tw >= pw or th <= 0 or tw <= 0:
        return x0 + pw / 2.0, y0 + ph / 2.0, 0.0

    # Fast exact squared-difference search (works on 1x1 / 2x2 solid squares where NCC variance=0!)
    p = patch_rgb.astype(np.float32)
    t = template_rgb.astype(np.float32)
    oh = ph - th + 1
    ow = pw - tw + 1

    # Stride view via as_strided for zero-copy vectorized template matching
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(p, (th, tw, 3)).squeeze(2)  # [oh, ow, th, tw, 3]
    diff = np.mean((win - t[None, None, :, :, :]) ** 2, axis=(2, 3, 4))  # [oh, ow]
    best_flat = int(np.argmin(diff))
    by, bx = divmod(best_flat, ow)
    best_mse = float(diff[by, bx])
    conf = float(math.exp(-best_mse / (25.0 ** 2)))
    cx = float(x0) + float(bx) + tw / 2.0
    cy = float(y0) + float(by) + th / 2.0
    return cx, cy, conf


class FullDuplexRunner:
    """Runs Fast Spinal Loop (30-120 Hz) concurrently with Slow Event-Triggered Cortex Loop."""

    def __init__(
        self,
        eyes: StreamingEyes,
        state: Optional[AgentState] = None,
        cortex_fn: Optional[Callable[[StreamingEyes, AgentState], Optional[TargetLock]]] = None,
        spinal_hz: float = 90.0,
        search_pad_px: int = 28,
        conf_threshold: float = 0.55,
        pd_kp: float = 0.65,
        pd_kd: float = 0.12,
        live_uinput: bool = False,
    ) -> None:
        if live_uinput:
            raise RuntimeError("Refusing unattended live /dev/uinput in overnight/automated mode.")
        self.eyes = eyes
        self.state = state if state is not None else AgentState()
        self.cortex_fn = cortex_fn
        self.spinal_dt = 1.0 / max(10.0, float(spinal_hz))
        self.search_pad_px = int(search_pad_px)
        self.conf_threshold = float(conf_threshold)
        self.pd_kp = float(pd_kp)
        self.pd_kd = float(pd_kd)
        self._stop = threading.Event()
        self._kalman = Kalman2D()
        self._prev_err_x = 0.0
        self._prev_err_y = 0.0
        self._spinal_latencies_ms: List[float] = []
        self._cortex_latencies_ms: List[float] = []
        self._last_lock_ver = -1

    def _cortex_worker(self) -> None:
        while not self._stop.is_set() and not self.state.done:
            triggered = self.state.cortex_needed.wait(timeout=0.05)
            if self._stop.is_set() or self.state.done:
                break
            if not triggered:
                # Periodic damage-rect surprise gate
                lock = self.state.get_target_lock()
                if lock is not None:
                    hit, latest = self.eyes.damage_intersects_region(
                        self.state.last_damage_seq,
                        int(lock.x - lock.w),
                        int(lock.y - lock.h),
                        int(lock.w * 2),
                        int(lock.h * 2),
                    )
                    self.state.last_damage_seq = latest
                    if not hit:
                        continue
                else:
                    continue
            if self.cortex_fn is None:
                self.state.cortex_needed.clear()
                continue
            t0 = time.perf_counter()
            new_lock = self.cortex_fn(self.eyes, self.state)
            self._cortex_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if new_lock is not None:
                self.state.set_target_lock(new_lock)

    def _spinal_step(self, dt: float) -> None:
        t0 = time.perf_counter()
        lock = self.state.get_target_lock()
        if lock is None:
            self.state.request_cortex()
            return
        if lock.version != self._last_lock_ver:
            self._kalman.reset(lock.x, lock.y)
            self._last_lock_ver = lock.version

        pred_x, pred_y = self._kalman.predict(dt)
        obs_x, obs_y, conf = pred_x, pred_y, 0.0

        if lock.template_patch is not None:
            th, tw = lock.template_patch.shape[:2]
            sx = int(round(pred_x - tw / 2.0 - self.search_pad_px))
            sy = int(round(pred_y - th / 2.0 - self.search_pad_px))
            sw = tw + 2 * self.search_pad_px
            sh = th + 2 * self.search_pad_px
            patch, x0, y0 = self.eyes.read_patch(sx, sy, sw, sh)
            obs_x, obs_y, conf = fast_ncc_track(patch, lock.template_patch, x0, y0)
        else:
            obs_x, obs_y, conf = lock.x, lock.y, 1.0

        if conf < self.conf_threshold:
            self.state.confidence = conf
            self.state.request_cortex()
            est_x, est_y, innov = pred_x, pred_y, 0.0
        else:
            est_x, est_y, innov = self._kalman.update(obs_x, obs_y, dt)
            self.state.confidence = conf
            self.state.innovation_px = innov

        # PD velocity/position damping toward tracked estimate (dry-run mock actuator)
        ex = est_x - self.state.cursor_x
        ey = est_y - self.state.cursor_y
        dex = (ex - self._prev_err_x) / max(1e-4, dt)
        dey = (ey - self._prev_err_y) / max(1e-4, dt)
        self._prev_err_x, self._prev_err_y = ex, ey
        self.state.cursor_x += self.pd_kp * ex + min(0.2, self.pd_kd * dt) * dex
        self.state.cursor_y += self.pd_kp * ey + min(0.2, self.pd_kd * dt) * dey
        self.state.spinal_ticks += 1

        lat_ms = (time.perf_counter() - t0) * 1000.0
        self._spinal_latencies_ms.append(lat_ms)
        self.state.trajectory.append(
            {
                "t": time.monotonic(),
                "cx": self.state.cursor_x,
                "cy": self.state.cursor_y,
                "est_x": est_x,
                "est_y": est_y,
                "conf": conf,
                "innov": innov,
                "lat_ms": lat_ms,
            }
        )

    def run_for(self, duration_sec: float = 2.0) -> Dict[str, Any]:
        """Run both loops concurrently for ``duration_sec`` and return telemetry summary."""
        self._stop.clear()
        c_thread = threading.Thread(target=self._cortex_worker, name="SpotlessCortex", daemon=True)
        c_thread.start()

        t_start = time.monotonic()
        last_t = t_start
        while time.monotonic() - t_start < duration_sec and not self.state.done:
            now = time.monotonic()
            dt = max(1e-4, now - last_t)
            last_t = now
            self._spinal_step(dt)
            elapsed = time.monotonic() - now
            sleep_for = self.spinal_dt - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

        self._stop.set()
        self.state.cortex_needed.set()
        c_thread.join(timeout=1.0)

        sl = sorted(self._spinal_latencies_ms)
        cl = sorted(self._cortex_latencies_ms)
        total_s = max(1e-4, time.monotonic() - t_start)
        return {
            "duration_sec": round(total_s, 3),
            "spinal_ticks": self.state.spinal_ticks,
            "spinal_hz": round(self.state.spinal_ticks / total_s, 2),
            "spinal_p50_ms": round(sl[len(sl) // 2], 4) if sl else 0.0,
            "spinal_p95_ms": round(sl[min(len(sl) - 1, int(0.95 * len(sl)))], 4) if sl else 0.0,
            "cortex_runs": self.state.cortex_runs,
            "cortex_hz": round(self.state.cortex_runs / total_s, 2),
            "cortex_p50_ms": round(cl[len(cl) // 2], 3) if cl else 0.0,
        }
