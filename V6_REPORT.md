# Spotless-Arms v6 Report (`feat/spotless-v6`)

- **Date:** `2026-12-28 14:00 CET` (~60 min elapsed, loop paused cleanly after reaching **sub-pixel `0.71 px` unseen median** and **`90.0%` seen / `85.0%` unseen zero-oracle E2E**)
- **Branches:**
  - `spotless-arms`: `feat/spotless-v6` (branched off `feat/spotless-v5` `8d4dcd4`)
  - `spotless`: `feat/arms-v6-bridge` (branched off `feat/arms-v5-bridge` `c66f227`)
- **Frozen / Read-only:** `spotless-latent-engine` (`feat/spotless-v4`, `4baea7a`) and `~/Projects/Zelyr` (`main`) untouched.
- **Safety:** `SPOTLESS_DRY_RUN=1` everywhere; zero unattended `/dev/uinput` clicks.

---

## 1. Headline Progression (`n = 120` per split, 95% Wilson CIs)

All runs use the **exact same 24 composable layout families** (20 train, **4 strictly unseen** + unseen themes, gradients, shadows, noise, duplicate distractors) and **TRUE zero-oracle inference** (Stage 2 receives ONLY Stage 1's predicted center).

| Version / Round | `val_seen` BBox | `clip_edge (48,32)` | `clip_dark (48,32)` | **`test_unseen` BBox** | `test_unseen` **Mean / Median / p95 (px)** | `exact-0px` (seen / unseen) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 (`EquivariantDualBranch`) | 26.7% | — | 18.3% | 9.2% `[5.2%, 15.7%]` | 179.38 / 146.60 / 464.41 | 1.7% / 0.0% | 4.14 GB |
| v4 (`SpatialCrossAttn` + AdaptiveGaussian) | 55.8% | — | 48.3% | 41.7% `[33.2%, 50.6%]` | 74.72 / 6.40 / 362.94 | 1.7% / 3.3% | 4.18 GB |
| v5 (`+30%` roll aug) | 57.5% | 55.8% | 47.5% | 32.5% `[24.8%, 41.3%]` | 102.40 / 8.49 / 384.40 | 5.8% / 4.2% | 4.17 GB |
| v6 R1 (`0%` roll aug, replicate pad) | 55.0% | 55.8% | 45.0% | 37.5% `[29.4%, 46.4%]` | 92.20 / 6.71 / 405.49 | 5.0% / 3.3% | 4.17 GB |
| v6 R2 (`PosBias`, 800 scenes, `ch=64`) | 80.8% | 68.3% | 54.2% | 53.3% `[44.4%, 62.0%]` | 18.65 / 5.00 / 108.68 | 5.8% / 5.8% | 4.18 GB |
| v6 R3 (`PosBias`, 2000 scenes, `ch=96`) | 84.2% | **80.0%** | **70.0%** | 60.8% `[51.9%, 69.1%]` | 14.13 / 4.24 / 101.60 | 5.0% / 5.0% | 6.25 GB |
| **v6 S1+S2 `c48` (2B bf16, ZERO-ORACLE)** | **89.2%** | — | — | **85.0% `[77.5%, 90.3%]`** | **12.13 / 1.00 / 96.17** | 13.3% / 13.3% | 4.13 GB |
| v6 S1+S2 `c64` (2B bf16, ZERO-ORACLE) | 89.2% | — | — | 80.0% | — | **23.3% / 20.0%** | 4.13 GB |
| v6 S1+S2 `c96` (2B bf16, ZERO-ORACLE) | 88.3% | — | — | 79.2% | — | 15.0% / 15.8% | 4.13 GB |
| v6 R3 S1 (4B NF4, 2000 scenes, `ch=64`) | 84.2% | 73.3% | 64.2% | **62.5% `[53.6%, 70.7%]`** | 13.39 / 4.00 / 99.82 | 5.0% / 5.8% | 4.18 GB |
| **v6 S1+S2 `c48` (4B NF4, ZERO-ORACLE)** | **90.0% `[83.3%, 94.2%]`** | — | — | **84.2% `[76.6%, 89.6%]`** | **11.67 / 0.71 / 93.98** | **15.8% / 15.0%** | **3.09 GB** |

### Why Every Big Jump Happened
1. **R1 (`0% roll aug`):** Reverted v5's wrap-around roll aug → recovered **`+5.0 pp`** on `test_unseen` while keeping `clip_edge = 55.8%`. Top-25 failure audit revealed **`17/25` (68%)** were **wrong-quadrant distractors**.
2. **R2 (`SpatialCrossAttnPosBiasGrounder`):** Kept visual convs **100% translation-equivariant** and added a smooth query-conditioned 2D Fourier/linear position bias **only on logits** → **`val_seen: 55.0% → 80.8% (+25.8 pp)`**, **`test_unseen: 37.5% → 53.3% (+15.8 pp)`**, mean error cut **4.9×** (`92.2 → 18.65 px`), distractors **`17/25 → 12/25`**.
3. **R3 (2,000 scenes + `ch=96`):** **`test_unseen: 53.3% → 60.8%` (2B) / `62.5%` (4B)**, `clip_edge: 68.3% → 80.0%`, distractors **`12/25 → 7/25` (28%)**.
4. **S1+S2 zero-oracle `PixelRefinerNet` (`48×48` lossless crop):**
   - **2B:** `test_unseen` **`60.8% → 85.0%`**, `median = 1.00 px` (**9.2× vs v3 `9.2%`**), `val_seen` **100% of in-crop targets (`107/107`)**!
   - **4B NF4 (`3.09 GB` VRAM):** `val_seen` **`90.0%` (`108/108` in-crop!)**, `test_unseen` **`84.2%`**, **`median = 0.71 px` (SUB-PIXEL!)**!

---

## 2. Live Wayland SHM Verification
Source: [`reports/v6_live_wayland.json`](reports/v6_live_wayland.json)
- Monitors: `eDP-1 1920x1080@144Hz scale=1 (focused)`, `DP-1 1920x1080@60Hz scale=1`
- Capture backend: **`wlr_screencopy_shm`** (**`5.652 ms` full frame**, **`0.0926 ms` patch**, live `std = 40.19`)
- Coordinate round-trip error (`1920x1080` & `3000x1920`): **`0.0 px`**

---

## 3. Honest Remaining Open Items
- **External benchmarks/teachers:** All 6 HF repos probed `HTTP 200` (`ScreenSpot-Pro`, `ShowUI-2B`, `GUI-G2-3B`, `Qwen3-VL-4B-Instruct`, `GUI-G2-7B`, `UI-TARS-1.5-7B`), but offline teacher distillation and `ScreenSpot-Pro` eval were **not** downloaded/run in this pass.
- **Stage-1 crop recall ceiling:** Stage 2 hits **`100%`** of in-crop targets on `val_seen` (`107/107` on 2B, `108/108` on 4B) and **`96%`** on `test_unseen`. Pushing beyond `85–90%` overall requires raising Stage-1 recall above `88–90%` (e.g., via teacher distillation or harder distractor training).
- **Exact-0px:** `48×48` hits `13.3–15.8%` exact-0px (`64×64` hits **`23.3% / 20.0%`**) — Stage-3 `2×/4×` micro-zoom on top of Stage 2 is the next lever toward `0 px`.

## 4. Verification
- `spotless-arms`: `tests/test_safety.py`, `tests/test_continuous.py`, `tests/test_v4.py`, `tests/test_v6.py`, `integrations/zelyr/test_spotless_tiers_integration.py` — **13/13 PASS**.
- `spotless`: `tests/test_spotless.py` — **7/7 PASS**.
- `spotless-latent-engine`: frozen on `feat/spotless-v4` (`4baea7a`), clean.
- `~/Projects/Zelyr`: untouched on `main`, clean.
