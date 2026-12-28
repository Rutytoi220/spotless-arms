"""Plug-and-play Spotless tier registry and dual-adapter mode config for Zelyr.

Zero heavy ML imports: safe to import in CI and lightweight CLI environments even when
torch, transformers, or spotless_arms weights are absent.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

SpotlessMode = Literal["motor", "reason"]


@dataclass(frozen=True)
class SpotlessTierInfo:
    key: str
    primary_model_id: str
    fallback_vlm_id: str
    fallback_text_id: str
    d_model: int
    bottleneck: int
    preferred_quant: str


SPOTLESS_TIERS: Dict[str, SpotlessTierInfo] = {
    "1b": SpotlessTierInfo("1b", "Qwen/Qwen3.5-0.8B", "openbmb/MiniCPM-V-4_7-1B", "Qwen/Qwen3-0.6B", 1024, 128, "bf16"),
    "2b": SpotlessTierInfo("2b", "Qwen/Qwen3.5-2B", "Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-1.7B", 2048, 256, "bf16"),
    "4b": SpotlessTierInfo("4b", "Qwen/Qwen3.5-4B", "Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-4B", 2560, 320, "nf4"),
    "9b": SpotlessTierInfo("9b", "Qwen/Qwen3.5-9B", "openbmb/MiniCPM-V-2_6", "Qwen/Qwen3-8B", 4096, 512, "nf4"),
    "legacy": SpotlessTierInfo("legacy", "openbmb/MiniCPM-V-2_6", "openbmb/MiniCPM-V-2_6", "Qwen/Qwen2.5-Coder-7B-Instruct", 3584, 448, "nf4"),
}

_ALIASES: Dict[str, str] = {
    "0.8b": "1b",
    "tiny": "1b",
    "1.7b": "2b",
    "light": "2b",
    "3b": "4b",
    "mid": "4b",
    "7-9b": "9b",
    "7b": "9b",
    "8b": "9b",
    "max": "9b",
}


def resolve_spotless_tier(tier: Optional[str] = None) -> SpotlessTierInfo:
    """Resolve tier from explicit argument, SPOTLESS_TIER env var, or 'legacy' default."""
    raw = tier if tier is not None else os.environ.get("SPOTLESS_TIER", "legacy")
    key = (raw or "legacy").strip().lower()
    key = _ALIASES.get(key, key)
    if key not in SPOTLESS_TIERS:
        valid = ", ".join(sorted(SPOTLESS_TIERS.keys()))
        raise ValueError(f"Unknown SPOTLESS_TIER {raw!r}. Expected one of: {valid} (or '7-9b').")
    return SPOTLESS_TIERS[key]


def resolve_spotless_runtime_config(tier: Optional[str] = None) -> Dict[str, Any]:
    """Return resolved tier spec + optional checkpoint paths (gracefully None if missing)."""
    info = resolve_spotless_tier(tier)

    def _existing(env_key: str) -> Optional[str]:
        val = os.environ.get(env_key)
        if not val:
            return None
        p = Path(val).expanduser()
        return str(p) if p.is_file() else None

    return {
        "tier": info.key,
        "base_model_id": info.primary_model_id,
        "fallback_vlm_id": info.fallback_vlm_id,
        "fallback_text_id": info.fallback_text_id,
        "d_model": info.d_model,
        "bottleneck": info.bottleneck,
        "preferred_quant": info.preferred_quant,
        "motor_ckpt": _existing("SPOTLESS_MOTOR_CKPT"),
        "reason_ckpt": _existing("SPOTLESS_REASON_CKPT"),
        "motor_head_ckpt": _existing("SPOTLESS_MOTOR_HEAD_CKPT"),
    }


def switch_vla_mode(vla: Any, mode: SpotlessMode) -> SpotlessMode:
    """Zero-reload pointer swap between 'motor' and 'reason' adapters when supported."""
    if mode not in ("motor", "reason"):
        raise ValueError(f"Invalid mode {mode!r}; expected 'motor' or 'reason'.")
    if hasattr(vla, "set_mode") and callable(vla.set_mode):
        vla.set_mode(mode)
    return mode


def run_dual_mode_planner_dry_run(
    vla: Any,
    instruction: str,
    max_ticks: int = 50,
    replan_every: int = 10,
    done_threshold: float = 0.0,
    step_fn: Optional[Callable[[Any, int, SpotlessMode], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Dry-run System 2 ('reason') <-> System 1 ('motor') planner loop on a single backbone.

    Calls 'reason' at startup (tick 1), every ``replan_every`` ticks, or when done_logit fires;
    runs 'motor' in between. Never touches /dev/uinput.
    """
    transitions: List[Dict[str, Any]] = []
    mode_counts = {"reason": 0, "motor": 0}
    last_mode: Optional[SpotlessMode] = None
    reason_needed = True

    for tick in range(1, max(1, int(max_ticks)) + 1):
        mode: SpotlessMode = "reason" if (reason_needed or tick == 1 or (replan_every > 0 and (tick - 1) % replan_every == 0)) else "motor"
        switch_vla_mode(vla, mode)
        if last_mode is not None and last_mode != mode:
            transitions.append({"tick": tick, "from": last_mode, "to": mode})
        last_mode = mode
        mode_counts[mode] += 1

        if step_fn is not None:
            out = step_fn(vla, tick, mode)
        elif mode == "reason":
            out = {"done_logit": -1.0, "plan": f"subgoal@{tick}:{instruction}"}
        else:
            out = {"done_logit": -1.0, "x_norm": 0.5, "y_norm": 0.5}

        if mode == "reason":
            reason_needed = False
        elif float(out.get("done_logit", -1.0)) >= done_threshold:
            reason_needed = True

    return {
        "ticks": max(1, int(max_ticks)),
        "mode_counts": mode_counts,
        "num_transitions": len(transitions),
        "transitions": transitions,
        "dry_run": True,
    }


def run_shrinking_button_via_zelyr(
    vla: Any,
    predict_fn: Callable[[Any, Any], Any],
    samples_per_level: int = 16,
    base_seed: int = 900_000,
) -> Dict[str, Any]:
    """Run spotless_arms shrinking-button ladder through Zelyr's dual-mode pointer swap.

    Strictly software hit-test / dry-run only (never emits /dev/uinput events).
    """
    from spotless_arms.shrinking_button_bench import run_shrinking_button_ladder

    def _wrapped(scene: Any) -> Any:
        switch_vla_mode(vla, "reason")
        switch_vla_mode(vla, "motor")
        return predict_fn(vla, scene)

    return run_shrinking_button_ladder(
        _wrapped,
        samples_per_level=samples_per_level,
        base_seed=base_seed,
    )


def create_full_duplex_stack(
    shm_path: str = "/dev/shm/spotless_eyes_ring",
    spinal_hz: float = 90.0,
    cortex_fn: Optional[Callable[[Any, Any], Any]] = None,
    live_uinput: bool = False,
) -> Dict[str, Any]:
    """Instantiate the decoupled continuous streaming eyes + full-duplex async runner.

    Leaves Zelyr completely untouched; defaults to dry-run (live_uinput=False).
    """
    from spotless_arms.capture.streaming_eyes import StreamingEyes
    from spotless_arms.full_duplex import AgentState, FullDuplexRunner

    eyes = StreamingEyes(shm_path=shm_path).start(auto_grim_fallback=True)
    state = AgentState()
    runner = FullDuplexRunner(
        eyes=eyes,
        state=state,
        cortex_fn=cortex_fn,
        spinal_hz=spinal_hz,
        live_uinput=live_uinput,
    )
    return {"eyes": eyes, "state": state, "runner": runner}
