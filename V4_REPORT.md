# Spotless v4 Report (`feat/spotless-v4`)

- **Timestamp:** `2026-12-28 12:06 CET`
- **Branch:** `feat/spotless-v4` (branched off `feat/continuous-spotless`)
  - `spotless-arms` base: `56cedd8`
  - `spotless-latent-engine` base: `1ae284c`
- **Zelyr isolation:** `~/Projects/Zelyr` untouched on `main` (zero edits, commits, or pushes). Integration docs/tests live strictly in `spotless-arms/integrations/zelyr/`.
- **Hardware:** Arch Linux / Hyprland (`eDP-1` `1920x1080@144Hz`, `scale: 1`), RTX 4060 Laptop GPU (`8188 MiB`, strict ceiling `< 7.2 GB`).
- **Safety:** Dry-run / software-actuator only (zero unattended `/dev/uinput` clicks).

---

## 1. Shift-Equivariance Fix & Unseen-App Grounding (`spotless-arms`)

### Diagnosis of the v3 `(48, 32)` shift drop (`26.7% → 18.3%`)
1. `tests/test_continuous.py` rolled only `sal` without rolling `avg`. Fixed to roll **both** `sal` and `avg` together and verify interior logit invariance `< 1e-4` (with `torch.manual_seed(0)` preventing zero-pad corner artifacts).
2. `bench_equivariant_ood.py` pasted shifted frames onto a dark `(20, 22, 28)` border, which both **clipped right/bottom targets** and **shifted the global image median RGB** (`-7.5 pp` confounder).
3. Added `padding_mode="replicate"` to `SpatialCrossAttnDualGrounder` (`spotless_arms/models/equivariant_grounder_v4.py`).

### v3 vs v4 Grounding (Tier 2B, `n = 120` per split, 95% Wilson CIs)
Strategy (A): `SpatialCrossAttnDualGrounder` (multi-head patch-level text-image cross-attention) + GUI-G2-inspired `compute_adaptive_gaussian_loss` + 24 composable layout families (20 train, 4 strictly unseen + unseen themes). Source: [`reports/v4_grounding_a_2b.json`](reports/v4_grounding_a_2b.json) (**peak VRAM = 4.18 GB**).

| Split | v3 (`EquivariantDualBranch`) | v4 (`SpatialCrossAttn + AdaptiveGaussian`) | Delta |
|---|---:|---:|---|
| `val_seen` bbox hit | 26.7% `[19.6%, 35.2%]` | **55.8%** `[46.9%, 64.4%]` | **+29.1 pp** |
| `val_seen` median / mean (px) | 60.13 / 79.99 | **5.10** / 85.33 | **11.8× lower median** |
| `shift_clip_dark (48,32)` | 18.3% `[12.4%, 26.2%]` | 48.3% `[39.6%, 57.2%]` | −7.5 pp confounder |
| **`shift_roll (48,32)`** | *(unmeasured)* | **55.8%** `[46.9%, 64.4%]` | **`0.00 pp` (exact!)** |
| **`test_unseen` bbox hit** | 9.2% `[5.2%, 15.7%]` | **41.7%** `[33.2%, 50.6%]` | **+32.5 pp (4.5×)** |
| `test_unseen` median / mean (px) | 146.60 / 179.38 | **6.40 / 74.72** | **22.9× lower median** |

*Strategy (C) teacher availability probe:* `showlab/ShowUI-2B`, `Qwen/Qwen3-VL-4B-Instruct`, `inclusionAI/GUI-G2-7B`, and `ByteDance-Seed/UI-TARS-1.5-7B` all returned `HTTP 200`; offline teacher distillation was deferred in favor of verifying Strategies (A), CUDA Graphs, joint soak, and uncapped latent v4 causal ablations within the session.

---

## 2. CUDA Graph Fast Loop, Honest Settled Moving-Target & Joint Soak

Source: [`reports/v4_soak_and_profile.json`](reports/v4_soak_and_profile.json) (`cuda:0`):

### Static-Shape `PixelRefinerNet(64x64)` Profiling
| Path | p50 (ms) | p95 (ms) | Effective Hz | Speedup |
|---|---:|---:|---:|---:|
| Eager | 0.5372 | 0.6360 | 1861.5 Hz | 1.0× |
| **CUDA Graph** | **0.2130** | **0.2664** | **4694.8 Hz** | **2.52×** |

### Honest Settled Moving-Target Metrics
| Button Size | Lock Retention | Settled BBox Hit | Settled 0-px | Settled Mean (px) | Jump Settle Time |
|---|---:|---:|---:|---:|---:|
| **20×20 px** | 99.4% | **100.0%** | **100.0%** | **0.000** | 25.0 ms |
| **10×10 px** | 98.9% | **100.0%** | **100.0%** | **0.000** | 33.3 ms |
| **5×5 px** | 98.9% | **100.0%** | 0.0% *(0.5 px odd center)* | 0.707 | 50.0 ms |
| **2×2 px** | 98.9% | **100.0%** | **100.0%** | **0.000** | 50.0 ms |

### 240-Tick Joint Dual-Stream Soak (Fast Loop + Async Cortex Bursts + 6 `"motor"<->"reason"` Swaps)
- **Tick jitter:** `p50 = 0.6684 ms` (**1496.1 Hz**), `p95 = 0.9538 ms`, `p99 = 2.4700 ms`
- **VRAM:** `start = 0.000 MB`, `steady = 41.441 MB`, `peak = 45.418 MB`, `final = 0.033 MB` (**drift = +0.033 MB**)
- *Honest note:* `live_shm_active` was `false` in this standalone script (fell back to synthetic ring frame while `hyprctl clients -j` reported 6 live windows); the live `145.7 Hz` `wlr-screencopy` SHM verification remains from v3.

---

## 3. Uncapped `text_cot` Audit, Causal Step-Ablation & Noisy Temporal Memory (`spotless-latent-engine`)

Sources: `spotless-latent-engine/reports/tier_{2b,4b}_latent_v4_causal.json` (`eval_items = 115`, `text_cot` subset `n = 8`, `max_new_tokens = 2048`, `noisy_temporal_gui_trace` `n = 200`, `occlusion_prob = 0.35`):

| Tier (Peak VRAM) | `text_cot (2048)` (trunc / `</think>` closed) | `k0 / k1 / k2 / k4` | `k4` Latency | `skip_k1..k4` Causal Drop | `TemporalLatentCell` vs FIFO Buf vs Stateless |
|---|---:|---:|---:|---:|---:|
| **2B** (`Qwen3.5-2B`, 4.19 GB) | 25.0% (100% / 0%, 50.6 s) | **33.9%** / 33.9% / 33.9% / 33.9% | 86.2 ms (**588× faster**) | **0.0 pp** (all 4 steps) | **99.0%** vs 54.5% vs 26.5% (**+44.5 pp**) |
| **4B** (`Qwen3.5-4B` NF4, 3.23 GB) | **87.5%** (12.5% / **100%**, 46.0 s) | 34.8% / 34.8% / 34.8% / 34.8% | 167.0 ms (**275× faster**) | **0.0 pp** (all 4 steps) | **99.0%** vs 54.5% vs 26.5% (**+44.5 pp**) |

### Honest Takeaways
1. **True teacher ceiling found:** Uncapping `text_cot` from `1024 → 2048` on Tier 4B jumped accuracy from **`55.0% → 87.5%`** (`think_closed_rate = 100%`, `truncation = 12.5%`, mean `1173` tokens).
2. **Causal step-ablation verdict:** Although the diversity loss pushed **train-time** `cos_to_h0` down (`0.756` on 2B, `0.907` on 4B), **held-out** `cos_to_h0` stayed `>= 0.998` and dropping any step `k=1..4` changed accuracy by **`0.00 pp`**. A shallow MLP adapter trained on final-answer CE does **not** perform causal multi-step reasoning on single-turn OOD tasks (`34.8%` vs `87.5%` CoT).
3. **Where latent state clearly wins:** On the noisy, occluded 6-frame stateful GUI trace (`n=200`), `TemporalLatentCell` scored **`99.0%`**, crushing both a simple FIFO mean-history buffer (**`54.5%`, +44.5 pp**) and a stateless baseline (**`26.5%`, +72.5 pp**).

---

## 4. Verification
- `spotless-arms`: `tests/test_continuous.py`, `tests/test_v4.py`, `integrations/zelyr/test_spotless_tiers_integration.py`: **9/9 PASS** (`0.581s`)
- `spotless-latent-engine`: `tests/test_temporal.py`, `tests/test_v4_causal.py`: **4/4 PASS** (`5.519s`)
- `~/Projects/Zelyr`: untouched and clean on `main`.
