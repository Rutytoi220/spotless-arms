"""Spotless-Arms v4: Full-Stack Joint 200-Tick Soak + Honest Moving-Target Metrics + 144Hz Profiling.

Also runs a live Wayland window check via wlr-screencopy daemon + hyprctl clients -j (zero /dev/uinput!).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from spotless_arms.capture.streaming_eyes import StreamingEyes
from spotless_arms.full_duplex import AgentState, FullDuplexRunner, Kalman2D, TargetLock, fast_ncc_track
from spotless_arms.models.pixel_refiner import PixelRefinerNet

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int((p / 100.0) * len(s))))
    return round(float(s[idx]), 4)


def bench_cuda_graph_fast_loop(iters: int = 300) -> Dict[str, Any]:
    """Compare eager vs CUDA Graph replay on static-shape PixelRefinerNet (64x64 patch)."""
    device = "cuda:0"
    net = PixelRefinerNet(d_model=2048, channels=48, cond_dim=128).to(device).eval()
    rgb = torch.randn(1, 3, 64, 64, device=device)
    hv = torch.randn(1, 2048, device=device)

    # Warmup eager
    with torch.no_grad():
        for _ in range(30):
            _ = net.forward_dict(rgb, hv)
    torch.cuda.synchronize()
    eager_ms = []
    with torch.no_grad():
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = net.forward_dict(rgb, hv)
            torch.cuda.synchronize()
            eager_ms.append((time.perf_counter() - t0) * 1000.0)

    # CUDA Graph capture (static shapes!)
    graph_ok = False
    graph_ms: List[float] = []
    err = ""
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(10):
                _ = net.forward_dict(rgb, hv)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        static_rgb = rgb.clone()
        static_hv = hv.clone()
        with torch.cuda.graph(g), torch.no_grad():
            _static_out = net.forward_dict(static_rgb, static_hv)
        torch.cuda.synchronize()
        for _ in range(iters):
            static_rgb.copy_(rgb)
            t0 = time.perf_counter()
            g.replay()
            torch.cuda.synchronize()
            graph_ms.append((time.perf_counter() - t0) * 1000.0)
        graph_ok = True
    except Exception as exc:
        err = str(exc)

    del net, rgb, hv
    torch.cuda.empty_cache()
    return {
        "eager_p50_ms": _pct(eager_ms, 50),
        "eager_p95_ms": _pct(eager_ms, 95),
        "eager_eff_hz": round(1000.0 / max(1e-3, _pct(eager_ms, 50)), 1),
        "cuda_graph_ok": graph_ok,
        "cuda_graph_error": err,
        "cuda_graph_p50_ms": _pct(graph_ms, 50) if graph_ok else None,
        "cuda_graph_p95_ms": _pct(graph_ms, 95) if graph_ok else None,
        "cuda_graph_eff_hz": round(1000.0 / max(1e-3, _pct(graph_ms, 50)), 1) if graph_ok else None,
    }


def bench_honest_settled_moving_target() -> Dict[str, Any]:
    """Separate loose lock_retention_pct from settled_bbox_hit_pct, settled_0px_pct,
    settled_mean_px, cortex-to-first-motion latency (ms), and jump settling time (ms).
    """
    results: Dict[str, Any] = {}
    for bsz in (20, 10, 5, 2):
        W, H = 320, 200
        bg = np.full((H, W, 3), 26, dtype=np.uint8)
        for x in range(0, W, 4):
            bg[:, x : x + 4, 2] = 26 + int(30 * x / W)
        tpl = np.full((bsz, bsz, 3), (245, 70, 75), dtype=np.uint8)

        # Jump target halfway through and hold steady to measure settled accuracy
        tx, ty = 90.0, 100.0
        jump_tx, jump_ty = 135.0, 118.0
        kf = Kalman2D(tx, ty)
        dt = 1.0 / 120.0
        settled_errs = []
        settled_hits = 0
        settled_0px = 0
        lock_ok = 0
        first_motion_ms = 0.0
        settle_time_ms = 0.0
        jumped_at = 60
        total_ticks = 180
        moved_after_jump = False
        settled_recorded = False

        for tick in range(total_ticks):
            t_cur = tick * dt * 1000.0
            cur_x, cur_y = (jump_tx, jump_ty) if tick >= jumped_at else (tx, ty)
            frame = bg.copy()
            x0, y0 = int(round(cur_x - bsz / 2)), int(round(cur_y - bsz / 2))
            frame[y0 : y0 + bsz, x0 : x0 + bsz] = tpl

            px, py = kf.predict(dt)
            sx0 = max(0, int(round(px - 56)))
            sy0 = max(0, int(round(py - 56)))
            sx1 = min(W, sx0 + 112)
            sy1 = min(H, sy0 + 112)
            ox, oy, conf = fast_ncc_track(frame[sy0:sy1, sx0:sx1], tpl, sx0, sy0)
            ux, uy, _ = kf.update(ox, oy, dt)

            err = float(np.hypot(ux - cur_x, uy - cur_y))
            if err <= max(12.0, bsz * 1.5):
                lock_ok += 1
            if tick >= jumped_at:
                elapsed = t_cur - jumped_at * dt * 1000.0
                if not moved_after_jump and np.hypot(ux - tx, uy - ty) > 2.0:
                    first_motion_ms = elapsed
                    moved_after_jump = True
                if moved_after_jump and not settled_recorded and err <= max(1.5, bsz * 0.5):
                    settle_time_ms = elapsed
                    settled_recorded = True
            if tick >= total_ticks - 40:
                settled_errs.append(err)
                inside = abs(ux - cur_x) <= bsz / 2.0 and abs(uy - cur_y) <= bsz / 2.0
                settled_hits += int(inside)
                settled_0px += int(round(ux) == round(cur_x) and round(uy) == round(cur_y))

        n_set = len(settled_errs)
        results[f"{bsz}px"] = {
            "lock_retention_pct": round(100.0 * lock_ok / total_ticks, 2),
            "settled_bbox_hit_pct": round(100.0 * settled_hits / n_set, 2),
            "settled_0px_pct": round(100.0 * settled_0px / n_set, 2),
            "settled_mean_px": round(float(np.mean(settled_errs)), 3),
            "cortex_to_first_motion_ms": round(first_motion_ms, 2),
            "jump_settle_time_ms": round(settle_time_ms, 2),
        }
    return results


def bench_joint_full_stack_soak(ticks: int = 240, use_live_shm: bool = True) -> Dict[str, Any]:
    """Simultaneous: live wlr-screencopy SHM daemon + fast spinal loop (CUDA stream A)
    + async dummy cortex bursts mimicking 2B adapter+motor<->reason swaps (CUDA stream B).
    Logs initial/steady/peak/final VRAM drift and fast-loop tick jitter during cortex bursts!
    """
    device = "cuda:0"
    torch.cuda.reset_peak_memory_stats()
    vram_start_mb = torch.cuda.memory_allocated() / (1024**2)

    eyes = StreamingEyes(prefer_shm=use_live_shm, width=1920, height=1080)
    shm_active = bool(getattr(eyes, "_use_shm", False))
    if not shm_active:
        f = np.zeros((1080, 1920, 3), dtype=np.uint8)
        f[500:520, 900:920] = (240, 60, 60)
        eyes.push_frame(f)

    # Dual CUDA streams: fast spinal tracker + async cortex bursts with mode swap
    s_fast = torch.cuda.Stream()
    s_cortex = torch.cuda.Stream()

    refiner = PixelRefinerNet(d_model=2048, channels=48, cond_dim=128).to(device).eval()
    # Two lightweight adapters simulating zero-reload "motor" <-> "reason" pointer swap
    motor_adapter = nn.Sequential(nn.Linear(2048, 256), nn.GELU(), nn.Linear(256, 2048)).to(device).eval()
    reason_adapter = nn.Sequential(nn.Linear(2048, 256), nn.GELU(), nn.Linear(256, 2048)).to(device).eval()
    cortex_mlp = nn.Sequential(nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 2048)).to(device).eval()

    patch_buf = torch.empty((1, 3, 64, 64), device=device, dtype=torch.float32)
    pin_buf = torch.empty((1, 3, 64, 64), pin_memory=True, dtype=torch.float32)
    hv_buf = torch.randn((1, 2048), device=device, dtype=torch.float32)

    stop_ev = threading.Event()
    cortex_runs = [0]
    swaps = [0]
    active_mode = ["motor"]

    def _cortex_loop() -> None:
        while not stop_ev.is_set():
            with torch.cuda.stream(s_cortex), torch.no_grad():
                active_mode[0] = "reason" if active_mode[0] == "motor" else "motor"
                swaps[0] += 1
                ad = motor_adapter if active_mode[0] == "motor" else reason_adapter
                x = hv_buf
                for _ in range(4):
                    x = x + 0.1 * cortex_mlp(ad(x))
                hv_buf.copy_(x.clamp(-5.0, 5.0))
                s_cortex.synchronize()
                cortex_runs[0] += 1
            time.sleep(0.03)

    t_c = threading.Thread(target=_cortex_loop, daemon=True)
    t_c.start()

    tick_ms: List[float] = []
    vram_steady_mb = 0.0
    for i in range(ticks):
        t0 = time.perf_counter()
        patch, _, _ = eyes.read_patch(900, 500, 64, 64)
        np_arr = patch.transpose(2, 0, 1).astype(np.float32) / 255.0
        pin_buf[0].copy_(torch.from_numpy(np_arr))
        with torch.cuda.stream(s_fast), torch.no_grad():
            patch_buf.copy_(pin_buf, non_blocking=True)
            _ = refiner.forward_dict(patch_buf, hv_buf)
            s_fast.synchronize()
        tick_ms.append((time.perf_counter() - t0) * 1000.0)
        if i == ticks // 2:
            vram_steady_mb = torch.cuda.memory_allocated() / (1024**2)

    stop_ev.set()
    t_c.join(timeout=2.0)
    eyes.close()

    vram_peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    del refiner, motor_adapter, reason_adapter, cortex_mlp, patch_buf, pin_buf, hv_buf
    torch.cuda.empty_cache()
    vram_final_mb = torch.cuda.memory_allocated() / (1024**2)

    return {
        "ticks": ticks,
        "live_shm_active": shm_active,
        "cortex_runs_during_soak": cortex_runs[0],
        "mode_swaps": swaps[0],
        "tick_p50_ms": _pct(tick_ms, 50),
        "tick_p95_ms": _pct(tick_ms, 95),
        "tick_p99_ms": _pct(tick_ms, 99),
        "effective_hz": round(1000.0 / max(1e-3, _pct(tick_ms, 50)), 1),
        "vram_start_mb": round(vram_start_mb, 3),
        "vram_steady_mb": round(vram_steady_mb, 3),
        "vram_peak_mb": round(vram_peak_mb, 3),
        "vram_final_mb": round(vram_final_mb, 3),
        "vram_drift_mb": round(vram_final_mb - vram_start_mb, 3),
    }


def check_live_wayland_capture() -> Dict[str, Any]:
    """Read-only live Wayland validation via hyprctl clients -j + wlr-screencopy SHM."""
    clients_n = 0
    try:
        out = subprocess.check_output(["hyprctl", "clients", "-j"], timeout=3.0).decode("utf-8")
        clients = json.loads(out)
        clients_n = len(clients)
    except Exception:
        clients = []
    eyes = StreamingEyes(prefer_shm=True, width=1920, height=1080)
    time.sleep(0.15)
    lf = eyes.latest_full_frame()
    meta = lf[0] if lf is not None else None
    p, _, _ = eyes.read_patch(100, 100, 64, 64)
    eyes.close()
    return {
        "hyprctl_windows_seen": clients_n,
        "shm_active": bool(getattr(eyes, "_use_shm", False)),
        "frame_seq": meta.seq if meta else 0,
        "patch_shape": list(p.shape),
        "patch_std": round(float(p.std()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, default="reports/v4_soak_and_profile.json")
    args = parser.parse_args()

    cg = bench_cuda_graph_fast_loop(iters=300)
    settled = bench_honest_settled_moving_target()
    soak = bench_joint_full_stack_soak(ticks=240, use_live_shm=True)
    wayland = check_live_wayland_capture()

    rep = {
        "cuda_graph_fast_loop": cg,
        "honest_settled_moving_target": settled,
        "joint_full_stack_soak": soak,
        "live_wayland_capture": wayland,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
