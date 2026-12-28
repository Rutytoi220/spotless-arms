"""Benchmark torch.compile speedup, pinned-memory non_blocking transfer, and 200-tick VRAM soak."""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from spotless_arms.models.pixel_refiner import PixelRefinerNet


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    net = PixelRefinerNet(d_model=2048, channels=48, cond_dim=128).to(device).eval()

    # Pre-allocated pinned CPU + resident GPU buffers (zero per-tick allocation churn)
    pinned_rgb = torch.randn(1, 3, 64, 64, pin_memory=(device.startswith("cuda")))
    gpu_rgb = torch.empty(1, 3, 64, 64, device=device)
    gpu_h = torch.randn(1, 2048, device=device)

    # 1. Eager benchmark
    with torch.no_grad():
        for _ in range(20):
            gpu_rgb.copy_(pinned_rgb, non_blocking=True)
            _ = net.forward_dict(gpu_rgb, gpu_h)
        if device.startswith("cuda"):
            torch.cuda.synchronize()

        eager_ms = []
        for _ in range(200):
            t0 = time.perf_counter()
            gpu_rgb.copy_(pinned_rgb, non_blocking=True)
            _ = net.forward_dict(gpu_rgb, gpu_h)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            eager_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. torch.compile benchmark
    compiled_ok = False
    compile_ms = []
    try:
        cnet = torch.compile(net, mode="reduce-overhead")
        with torch.no_grad():
            for _ in range(15):
                gpu_rgb.copy_(pinned_rgb, non_blocking=True)
                _ = cnet.forward_dict(gpu_rgb, gpu_h)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            for _ in range(200):
                t0 = time.perf_counter()
                gpu_rgb.copy_(pinned_rgb, non_blocking=True)
                _ = cnet.forward_dict(gpu_rgb, gpu_h)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                compile_ms.append((time.perf_counter() - t0) * 1000.0)
        compiled_ok = True
    except Exception as exc:
        print(f"[compile fallback] {exc}")

    # 3. 200-tick continuous VRAM soak check
    vram_start = torch.cuda.memory_allocated() / (1024**2) if device.startswith("cuda") else 0.0
    with torch.no_grad():
        for _ in range(200):
            gpu_rgb.copy_(pinned_rgb, non_blocking=True)
            _ = net.forward_dict(gpu_rgb, gpu_h)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    vram_end = torch.cuda.memory_allocated() / (1024**2) if device.startswith("cuda") else 0.0

    es = sorted(eager_ms)
    cs = sorted(compile_ms) if compile_ms else []
    rep = {
        "device": device,
        "eager_p50_ms": round(es[len(es) // 2], 4),
        "eager_p95_ms": round(es[int(0.95 * len(es))], 4),
        "torch_compile_ok": compiled_ok,
        "compile_p50_ms": round(cs[len(cs) // 2], 4) if cs else None,
        "compile_p95_ms": round(cs[int(0.95 * len(cs))], 4) if cs else None,
        "soak_200_ticks_vram_start_mb": round(vram_start, 3),
        "soak_200_ticks_vram_end_mb": round(vram_end, 3),
        "soak_vram_drift_mb": round(vram_end - vram_start, 3),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/compile_and_soak.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
