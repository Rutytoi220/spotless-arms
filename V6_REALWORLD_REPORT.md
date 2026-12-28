# Spotless-Arms v6 Real-World Evaluation & Bridge Report (`feat/spotless-v6-real`)

- **Date:** `2026-12-28 14:40 CET`
- **Branches:**
  - `spotless-arms`: `feat/spotless-v6-real` (off `feat/spotless-v6` `1170c15`)
  - `spotless`: `feat/arms-v6-bridge` (off `feat/arms-v5-bridge` `c66f227`)
- **Frozen / Read-only:** `spotless-latent-engine` (`feat/spotless-v4`, `4baea7a`) and `~/Projects/Zelyr` (`main`) untouched.
- **Safety:** `SPOTLESS_DRY_RUN=1` everywhere; zero unattended `/dev/uinput` clicks.
- **`V6_REPORT.md` reconciliation:** `62.5%` is **4B NF4** Stage-1 `test_unseen` (`reports/v6_r3_posbias_4b.json`); `60.8%` is **2B bf16** Stage-1 `test_unseen` (`reports/v6_r3_posbias_scaled_2b.json`).

---

## 1. Real-World Benchmarks (Reported Separately — Never Blended!)

### (a) `likaixin/ScreenSpot-Pro` (Read-Only Stratified Slice — 6 Real Desktop Apps)
Apps: `linux_common`, `blender`, `excel`, `photoshop`, `macos_common`, `vscode` (eval IDs locked in `reports/screenspot_pro_eval_ids.json`, zero training leakage).

| Model | `n` | Overall Hit (95% CI) | Text Hit | Icon Hit | Mean / Median (px) | Peak VRAM | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cairo-trained **v6 `4B NF4 c48`** (conv only) | 150 | **0.0%** `[0.0%, 2.5%]` | 0.0% (72) | 0.0% (78) | 1087.2 / 1110.5 | ~3.1 GB | — |
| **`inclusionAI/GUI-G2-3B` NF4** (`1280px` input) | 60 | **13.3%** `[6.9%, 24.2%]` | **17.7%** (34) | **7.7%** (26) | **527.0 / 227.1** | **3.18 GB** | 17.4 s |

- *Critical bug caught & fixed during eval:* `GUI-G2-3B` outputs **absolute pixels in the resized input image `(in_w, in_h)`**, NOT `[0, 1000]` normalized coords. Fixing `_parse_xy()` took it from `0.0%` → **`13.3%`** (`parsed=100%`, `median = 227.1 px`, **4.9× lower** than Cairo conv!).
- *Honest takeaway:* Cairo-trained `rgb - median(rgb)` conv cannot read real desktop text/icons on `ScreenSpot-Pro` (`0.0%`). A real VLM vision backbone like **`GUI-G2-3B` NF4 (`3.18 GB`)** is required for real open-world screenshots.

### (b) Visual Affordance Stress Test (`v6 4B NF4 c48`, `n=120`, zero affordance training)
Source: [`reports/v6_real_affordance_4b.json`](reports/v6_real_affordance_4b.json)

| Category | `n` | Clickable Hit (95% CI) | Decoy Hit | Mean / Median (px) |
|---|---:|---:|---:|---:|
| `dup_icon` (boxed X vs decorative muted X) | 40 | **70.0%** `[54.6%, 81.9%]` | 12.5% | 91.66 / **1.07** |
| `ghost_dis` (active ghost btn vs disabled) | 40 | **65.0%** `[49.5%, 77.9%]` | 10.0% | 93.16 / 43.72 |
| `dup_text` (raised btn vs static text) | 40 | **60.0%** `[44.6%, 73.7%]` | 25.0% | 111.42 / 23.18 |
| **Overall** | 120 | **65.0%** `[56.1%, 73.0%]` | — | — |

### (c) Cairo v6 Baseline (Reference — Do Not Blend with Real!)
- **4B NF4 `c48`:** `val_seen = 90.0%` (`108/108` in-crop), `test_unseen = 84.2%` (**`0.71 px` median**), `peak_vram = 3.09 GB`.
- **2B bf16 `c48`:** `val_seen = 89.2%` (`107/107` in-crop), `test_unseen = 85.0%` (`1.00 px` median), `peak_vram = 4.13 GB`.

---

## 2. AT-SPI2 Read-Only Hybrid & `hover_probe.py`

- **`spotless_arms/atspi_grounder.py`:** Verified live on Arch Linux/Hyprland via system Python3 (`gi.repository.Atspi` 2.0): **`ok=True`, `visited=71`, `149.2 ms`**, subprocess-isolated, strictly read-only.
- **`spotless_arms/hover_probe.py`:** SQLite affordance cache keyed by `(window_class, dhash)`, cursor-free damage diff detector, top-k uncertain-only dry-run probe. Verified by `tests/test_v6_real.py` (**3/3 PASS**).

---

## 3. `spotless` Bridge (`feat/arms-v6-bridge`): Stage-by-Stage Profiling & 2.7× Speedup

Wired **`v6_r3_posbias_4b.pt`** (`SPOTLESS_MOTOR_CKPT`) + `stage_ms` telemetry into `spotless/worker_entry.py`:

| Warm `spotless_locate` Stage (`4B NF4 PosBias`, `3.15 GB`) | BEFORE (PIL resize + full median) | AFTER (strided downsample + `::4` median) | Speedup |
|---|---:|---:|---|
| `capture` (`wlr_screencopy_shm`) | 2.02 ms | **2.11 ms** | — |
| `preprocess` | **38.27 ms (86%)** | **9.07 ms** | **4.2×** |
| `stage1` (GPU `4B NF4 PosBias`) | 3.32 ms | **2.64 ms** | 1.3× |
| **Total warm `spotless_locate`** | **44.4 ms** (50.1 ms #3) | **14.71 ms best / 16.24 ms median** | **2.7–3.0× (61.6 Hz!)** |

- Dry-run guard verified (`refused=True`). `SIGTERM rc=0`, socket removed, GPU returned to **`11 MiB / 8188 MiB` (`0 MiB` leaked)**.

---

## 4. Verification
- `spotless-arms`: `test_safety.py`, `test_continuous.py`, `test_v4.py`, `test_v6.py`, `test_v6_real.py`, `test_spotless_tiers_integration.py` — **16/16 PASS**.
- `spotless`: `tests/test_spotless.py` — **7/7 PASS**.
- `spotless-latent-engine`: frozen on `feat/spotless-v4` (`4baea7a`), clean.
- `~/Projects/Zelyr`: untouched on `main`, clean.
