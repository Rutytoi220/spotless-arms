# Integrating Spotless Multi-Tier into Zelyr (Manual Review Only)

`spotless-tiers` is kept **completely decoupled** from `~/Projects/Zelyr` inside `spotless-arms/integrations/zelyr/`. Zero automatic commits or modifications are applied to Zelyr.

## Contents
- `spotless_tiers.py` — Zero-torch, zero-Zelyr-dependency tier registry (`1b`, `2b`, `4b`, `9b`/`7-9b`, `legacy`), env resolution, `switch_vla_mode`, `run_dual_mode_planner_dry_run`, and `run_shrinking_button_via_zelyr`.
- `test_spotless_tiers_integration.py` — Standalone unit tests (zero torch / Zelyr imports).
- `zelyr_spotless_tiers.patch` — Reviewable unified diff generated dry-run against Zelyr `main`.

## Manual Apply Steps
```bash
cd ~/Projects/Zelyr
git apply --check ~/Projects/spotless-arms/integrations/zelyr/zelyr_spotless_tiers.patch
git apply ~/Projects/spotless-arms/integrations/zelyr/zelyr_spotless_tiers.patch
```

## Environment Variables
- `SPOTLESS_TIER` — `"1b" | "2b" | "4b" | "9b" | "7-9b" | "legacy"` (default: `"legacy"`)
- `SPOTLESS_MOTOR_CKPT` — optional path to motor adapter `.pt` (gracefully `None` if missing)
- `SPOTLESS_REASON_CKPT` — optional path to reason adapter `.pt` (gracefully `None` if missing)
- `SPOTLESS_MOTOR_HEAD_CKPT` — optional path to motor/refiner head `.pt` (gracefully `None` if missing)

## Python / `transformers` Compatibility Notes
- **Legacy `openbmb/MiniCPM-V-2_6` (`d=3584`):** use `spotless-arms/.venv` (`transformers==4.57.6`, `<5.0.0`).
- **Qwen3.5 Tiers (`1b`, `2b`, `4b`):** use `spotless-arms/.venv-qwen35` (`transformers>=5.0.0`, `5.27.1` tested).
- **7–9B Tier on 8 GB VRAM:** `Qwen3.5-9B` NF4 hits ~7.34–7.48 GB weights alone on 7.67 GiB usable VRAM; use `openbmb/MiniCPM-V-2_6` (VLM) or `Qwen3-8B` / `Qwen2.5-Coder-7B-Instruct` (text/code).

## Rollback
```bash
cd ~/Projects/Zelyr
git apply -R ~/Projects/spotless-arms/integrations/zelyr/zelyr_spotless_tiers.patch
```

## Continuous Full-Duplex Streaming Stack (`feat/continuous-spotless`)
- `create_full_duplex_stack(...)` in `spotless_tiers.py` wires the persistent `wlr-screencopy` SHM daemon (`145.7 Hz` live on Hyprland, `0.0071 ms` p50 `read_patch`) into `FullDuplexRunner` (`87.9 Hz` spinal tracking + event-triggered cortex, `0.000 MB` VRAM drift over 200 ticks).
- Default is strictly dry-run (`live_uinput=False`).
