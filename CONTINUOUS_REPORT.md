# Continuous Full-Duplex Spotless Report

- **Timestamp:** `2026-12-28 09:05 CET`
- **Branch:** `feat/continuous-spotless` (branched off `feat/overnight-spotless-tiers`)
  - `spotless-arms` base: `48ec1c0`
  - `spotless-latent-engine` base: `1df3128`
- **Zelyr isolation:** `~/Projects/Zelyr` untouched on `main` (`37e67dd`, clean working tree). All integration updates live in `spotless-arms/integrations/zelyr/`.
- **Hardware:** Arch Linux / Hyprland / Wayland (`eDP-1` `1920x1080@144Hz`, `scale: 1`), RTX 4060 Laptop GPU (8 GB VRAM, strict ceiling `< 7.2 GB`).
- **Safety:** Dry-run / software-actuator only (zero unattended `/dev/uinput` clicks).

---

## 1. Continuous Streaming Eyes (`wlr-screencopy` Daemon + Zero-Copy SHM Reader)

Replaced per-tick `grim` subprocess spawning + PNG/JPEG encode/decode with a persistent C daemon (`spotless_arms/capture/wlr_screencopy_daemon.c`) using `zwlr_screencopy_manager_v1` / `wl_shm` + Python shared-memory reader (`spotless_arms/capture/streaming_eyes.py`).

| Metric | BEFORE (`grim` subprocess) | AFTER (`wlr-screencopy` + SHM) | Improvement |
|---|---:|---:|---|
| Live capture rate (`1920x1080`) | ~3.66 Hz (serial tick) | **145.7 Hz** (matches 144 Hz panel) | **~40×** |
| `read_patch(64x64)` latency (slice-first BGR→RGB) | 2.1184 ms (initial full-frame swizzle) | **p50 = 0.0071 ms / p95 = 0.0175 ms** | **298×** |
| Dirty damage rect reporting | None (full-frame re-read) | `damage_rects=1` live via `pending_damage_rects()` | Zero-fork |

---

## 2. Full-Duplex Async Visual Servoing (`Moving-Target Chase Benchmark`)

Split runtime into a concurrent **Fast Spinal Loop** (normalized cross-correlation + `Kalman2D` + PD damping) and an event-triggered **Slow Cortex Loop** (`spotless_arms/full_duplex.py`).

Source: [`reports/moving_target_bench.json`](reports/moving_target_bench.json) (3.0 s dry-run per button size):

| Button Size | Serial Blink Baseline | Full-Duplex Spinal Hz | Spinal p50 / p95 (ms) | Cortex Runs / Hz (p50 ms) | Mean / p95 Lag (px) | Lock Retention |
|---|---:|---:|---:|---:|---:|---:|
| **20×20 px** | 3.66 Hz (273 ms, 36.35 px lag) | **66.21 Hz** | 14.61 / 16.75 | 34 / 11.31 Hz (40.13) | 10.84 / 6.78 | **96.5%** |
| **10×10 px** | 3.66 Hz (273 ms, 36.35 px lag) | **87.69 Hz** | 1.26 / 6.31 | 33 / 10.96 Hz (40.12) | 6.41 / 3.75 | **97.7%** |
| **5×5 px** | 3.66 Hz (273 ms, 36.35 px lag) | **86.56 Hz** | 0.64 / 5.60 | 34 / 11.15 Hz (40.11) | 6.40 / 3.59 | **97.3%** |
| **2×2 px** | 3.66 Hz (273 ms, 36.35 px lag) | **87.87 Hz** | **0.34 / 6.05** | 3 / 1.00 Hz (40.11) | 6.74 / 3.54 | **97.3%** |

---

## 3. Translation-Equivariant Dual-Branch Grounder (Tier 2B, OOD Audit)

`EquivariantDualBranchGrounder` (`spotless_arms/models/equivariant_grounder.py`): removes CoordConv, combines max-salience (`1–4 px`) + avg-context (`10–40+ px`) branches with a learned fusion gate, and uses spatial dot-product cross-attention.

Source: [`reports/equivariant_ood_2b.json`](reports/equivariant_ood_2b.json) (`n = 120` per split, 95% Wilson CIs, **peak VRAM = 4.14 GB**):

| Split | `n` | BBox Hit Rate (95% CI) | Exact-0px Rate | Mean / Median / p95 Error (px) |
|---|---:|---:|---:|---:|
| Seen archetypes | 120 | **26.7%** `[19.6%, 35.2%]` | 1.7% | 79.99 / 60.13 / 274.01 |
| Seen shifted `(48, 32)` | 120 | **18.3%** `[12.4%, 26.2%]` | 1.7% | 116.25 / 90.02 / 411.46 |
| **Unseen archetypes** | 120 | **9.2%** `[5.2%, 15.7%]` | 0.0% | 179.38 / 146.60 / 464.41 |

*Honest note:* Unseen-app hit rate improved over the earlier `CoordConvUNetFiLM` baseline (`1.7%–5.8% → 9.2%`), but remains far from solved and still requires larger randomized multi-archetype training and a full end-to-end training schedule.

---

## 4. Speed & Efficiency (`torch.compile` + 200-Tick Soak)

Source: [`reports/compile_and_soak.json`](reports/compile_and_soak.json) (`cuda:0`):

| Metric | Eager | `torch.compile` | Delta |
|---|---:|---:|---|
| p50 latency (ms) | 0.5537 | 0.5574 | ~0% |
| **p95 tail latency (ms)** | 1.1520 | **0.8283** | **−28.1%** |
| 200-tick VRAM soak | 1.400 MB start | 1.400 MB end | **0.000 MB drift** |

---

## 5. Latent Thinking Upgrade (`spotless-latent-engine` v3 Unrolled)

Implemented `GatedRMSNormRecurrence` (`h_{k+1} = RMSNorm(h_k + alpha * delta)`, learnable `alpha` init `0.1`) and `TemporalLatentCell` (GRU-gated persistent state cell) in `spotless_latent/temporal.py`.

Sources: `spotless-latent-engine/reports/tier_{1b,2b,4b}_latent_v3_unrolled.json` (`eval_items = 70`, `text_cot` subset `n = 20`, `max_new_tokens = 1024`, `TemporalLatentCell` `n = 100`):

| Tier (Model, Peak VRAM) | `k0_direct` | `text_cot (1024)` (trunc%) | Unrolled `k1 / k2 / k4` | `k4` Latency / Tokens | `k4` Norm Drift (`h1→h4`) | `k4` `cos_to_h0` | `TemporalLatentCell` vs No-Mem |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1B** (`Qwen3.5-0.8B`, 1.64 GB) | 0.0% `[0.0%, 5.2%]` | 10.0% (trunc 100%, 22.1 s) | **28.6% / 28.6% / 28.6%** | 61.1 ms / 2.46 tok | 31.999 → 32.008 | 0.9960 | **100% vs 24%** (+76 pp) |
| **2B** (`Qwen3.5-2B`, 4.19 GB) | 32.9% `[23.0%, 44.5%]` | 0.0% (trunc 100%, 25.0 s) | **30.0% / 28.6% / 28.6%** | 97.6 ms / 3.07 tok | 45.257 → 45.279 | 0.9785 | **100% vs 26%** (+74 pp) |
| **4B** (`Qwen3.5-4B` NF4, 3.23 GB) | **38.6%** `[28.1%, 50.3%]` | **55.0%** (trunc 65%, 36.2 s) | **32.9% / 31.4% / 31.4%** *(was 2% in v2!)* | 171.6 ms / 3.29 tok | 50.601 → 50.613 | 0.9947 | **100% vs 30%** (+70 pp) |

### Key Honest Takeaways
1. **`1B k0_direct = 0%` audit:** Genuine zero-shot arithmetic failure by `0.8B` (e.g., `"1400"` vs `"973"`, `"31 + 3 = 34"`), **not** an eval parser bug.
2. **`text_cot` truncation audit:** At `1024` tokens, `Qwen3.5` `<think>` blocks truncated **100%** of the time on 1B/2B and **65%** on 4B — a larger cap (e.g., `2048–4096`) is needed to measure full CoT ceiling.
3. **Unrolled `K=4` stability:** `GatedRMSNormRecurrence` completely fixed the v2 `K=4` collapse on Tier 4B (`2% → 31.4%`), keeping norms bounded and `cos_to_h0 >= 0.978` across all tiers.
4. **Honest reasoning verdict:** On single-turn `eval_suite_v2`, `4B text_cot (55%)` and `k0_direct (38.6%)` still outperform `k1–k4 (31.4–32.9%)`. The demonstrated wins right now are **~210×–360× latency reduction vs `text_cot`**, **bounded multi-step `K=4` stability**, and **persistent `TemporalLatentCell` memory (`100% vs 24–30%`)** on stateful GUI sequences.

---

## 6. Verification Tests
- `spotless-arms/tests/test_continuous.py`: **3/3 PASS** (`0.268s`, CPU, includes exact `(4, 6)` shift equivariance test)
- `spotless-arms/integrations/zelyr/test_spotless_tiers_integration.py`: **3/3 PASS** (`0.000s`, zero torch/Zelyr imports)
- `spotless-latent-engine/tests/test_temporal.py`: **2/2 PASS** (`0.083s`, CPU)
- `~/Projects/Zelyr`: untouched on `main` (`37e67dd`), clean status.
