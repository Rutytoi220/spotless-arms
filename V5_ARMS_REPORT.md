# Spotless-Arms v5 Report (`feat/spotless-v5`)

- **Date:** `2026-12-28`
- **Branch:** `feat/spotless-v5` (branched off `feat/spotless-v4`, base `aabd0c7`)
- **Bridge branch:** `Rutytoi220/spotless` → `feat/arms-v5-bridge` (branched off `main`, base `0fe28e4`)
- **Frozen / Read-only:** `spotless-latent-engine` (`feat/spotless-v4`, `4baea7a`) and `~/Projects/Zelyr` (`main`) untouched.
- **Hardware:** Arch Linux / Hyprland (`eDP-1` `1920x1080@144Hz`, `DP-1` `1920x1080@60Hz`, `scale: 1`), RTX 4060 Laptop GPU (`8188 MiB`).
- **Safety:** `SPOTLESS_DRY_RUN=1` enforced everywhere; zero unattended `/dev/uinput` clicks.

---

## 1. Multi-Monitor SHM Eyes & Killing the `786.9 ms` `grim_png` Bottleneck

Upgraded `spotless_arms/capture/wlr_screencopy_daemon.c` with dynamic `wl_output` selection (`argv[2]` / `SPOTLESS_OUTPUT_INDEX`, matching `hyprctl monitors -j` order, zero compiler warnings) and called `StreamingEyes(...).start()` in `spotless/worker_entry.py`.

| Metric | v4 (`grim_png` fallback) | v5 (`wlr_screencopy_shm`) | Speedup |
|---|---:|---:|---|
| Live `capture_frame` (warm via `spotless daemon`) | 786.9 ms | **5.31 ms** | **148× faster** |
| Direct `StreamingEyes` full frame (`1920x1080`) | 786.9 ms | **7.90 ms** | **100× faster** |
| Direct `StreamingEyes` `read_patch(64x64)` | — | **0.116 ms** | — |

---

## 2. 500-Tick Live `Qwen3.5-2B` Soak (Resolves the `+19.4 MB` Drift Question)

Source: [`reports/v5_soak_500_2b.json`](reports/v5_soak_500_2b.json) (`capture` + `locate` + `memory_update` + `reason latent k=2` + `swap_mode` across 500 continuous ticks, `loads=1`):

| Tick | `allocated_mb` | `reserved_mb` | `peak_mb` | `nvidia-smi` (MiB) |
|---:|---:|---:|---:|---:|
| 50 | 4233.7 | 4352.0 | 4304.53 | 4499 |
| 150 | 4233.7 | 4352.0 | 4304.53 | 4499 |
| 250 | 4233.7 | 4352.0 | 4304.53 | 4499 |
| 350 | 4233.7 | 4352.0 | 4304.53 | 4499 |
| 500 | 4233.7 | 4352.0 | 4304.53 | 4499 |

- **Drift (tick 50 → 500):** **`0.0 MB`!** (Confirms v4's `+19.4 MB` was strictly one-time lazy allocator warmup, **not** a leak.)
- **Latencies:** `p50 = 3.29 ms`, `p95 = 82.87 ms`, `p99 = 92.06 ms`
- **Teardown:** `SIGTERM rc=0`, socket removed, **`nvsmi_after = 11 MiB` (`0 MiB` leaked)**.
- *Note:* `capture_backend` printed `"synthetic"` in the JSON due to checking `getattr(eyes, "_use_shm")` instead of `eyes.backend`; fixed in `spotless/worker_entry.py` after the soak run.

---

## 3. Border-Clip Fix (`clip_dark` vs `clip_edge` vs `roll`, Tier 2B `n=120`)

Source: [`reports/v5_grounding_edge_2b.json`](reports/v5_grounding_edge_2b.json) (**peak VRAM = 4.17 GB**):

| Split (`n=120`, 95% Wilson CI) | v4 (`SpatialCrossAttn`) | v5 (`+30%` edge-roll aug) | Note |
|---|---:|---:|---|
| `val_seen` | 55.8% `[46.9%, 64.4%]` (exact-0px `1.7%`) | **57.5%** `[48.6%, 66.0%]` (**exact-0px `5.8%`**) | **+1.7 pp** |
| `shift_roll (48, 32)` | 55.8% `[46.9%, 64.4%]` | **56.7%** `[47.7%, 65.2%]` | −0.8 pp |
| `shift_clip_dark (48, 32)` | 48.3% `[39.6%, 57.2%]` | 47.5% `[38.8%, 56.4%]` | −10.0 pp confounder |
| **`shift_clip_edge (48, 32)`** | *(unmeasured)* | **55.8%** `[46.9%, 64.4%]` | **+8.3 pp over `clip_dark`!** |
| `test_unseen` | **41.7%** `[33.2%, 50.6%]` | 32.5% `[24.8%, 41.3%]` | *honest regression — keep v4 recipe for OOD* |

*Honest limits:* Offline open-weight teacher distillation (`ShowUI-2B`, `Qwen3-VL-4B`, `GUI-G2-7B`, `UI-TARS-1.5-7B`) and `ScreenSpot-Pro` eval were **not** downloaded/run in this pass; both remain open follow-up experiments.

---

## 4. Safety Gate, Full Action Vocabulary & Multi-Action Workflow

- **`spotless_arms/safety.py`:** `SafetyGate` enforcing default-deny window class allowlist (`hyprctl activewindow -j`), dangerous hotkey blocklist (`Ctrl+Alt+Del`, `Super+Shift+Q`, etc.), `SIGUSR1` + `(0, 0)` corner pointer kill-switch, bounds clamp, rate limit, drag speed cap, `type_text` control-char sanitization, and dry-run PNG preview overlay (`save_action_preview`).
  - *Bug caught & fixed:* Corner fail-safe `(0, 0)` initially tripped on keyboard-only `hotkey` calls; restricted to pointer actions only.
- **`spotless_arms/multi_action_bench.py`:** 7-step software-hit-test chain (`left_click -> drag -> scroll -> click_tiny_5px -> right_click -> pick_ctx_item -> dbl_click_file`): **`7/7 PASS`, `mean_err = 0.0 px`, `total = 0.048 ms`**.

---

## 5. Verification
- `spotless-arms`: `tests/test_safety.py`, `tests/test_continuous.py`, `tests/test_v4.py`, `integrations/zelyr/test_spotless_tiers_integration.py` — **12/12 PASS**.
- `spotless-latent-engine`: frozen, clean on `feat/spotless-v4` (`4baea7a`).
- `~/Projects/Zelyr`: untouched, clean on `main`.
