"""Dimension-agnostic tier registry and versioned checkpoint contract for Spotless."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn

SCHEMA_VERSION = 2
SpotlessMode = Literal["motor", "reason"]
TierKey = Literal["1b", "2b", "4b", "9b", "legacy"]


@dataclass(frozen=True)
class SpotlessTierSpec:
    """Model tier specification shared across spotless-arms, spotless-latent-engine, and Zelyr."""

    key: str
    aliases: Tuple[str, ...]
    primary_model_id: str
    fallback_vlm_id: str
    fallback_text_id: str
    d_model: int
    bottleneck: int
    preferred_quant: str  # "bf16" or "nf4"
    motor_bottleneck: int
    notes: str = ""

    @property
    def checkpoint_prefix(self) -> str:
        return f"spotless_{self.key}"


TIER_REGISTRY: Dict[str, SpotlessTierSpec] = {
    "1b": SpotlessTierSpec(
        key="1b",
        aliases=("0.8b", "1b", "tiny", "ultra-light"),
        primary_model_id="Qwen/Qwen3.5-0.8B",
        fallback_vlm_id="openbmb/MiniCPM-V-4_7-1B",
        fallback_text_id="Qwen/Qwen3-0.6B",
        d_model=1024,
        bottleneck=128,
        preferred_quant="bf16",
        motor_bottleneck=256,
        notes="Ultra-light fast tier. bf16 fits comfortably under 3 GB VRAM.",
    ),
    "2b": SpotlessTierSpec(
        key="2b",
        aliases=("1.7b", "2b", "light", "balanced"),
        primary_model_id="Qwen/Qwen3.5-2B",
        fallback_vlm_id="Qwen/Qwen3-VL-2B-Instruct",
        fallback_text_id="Qwen/Qwen3-1.7B",
        d_model=2048,
        bottleneck=256,
        preferred_quant="bf16",
        motor_bottleneck=384,
        notes="Balanced speed/accuracy tier.",
    ),
    "4b": SpotlessTierSpec(
        key="4b",
        aliases=("3b", "4b", "mid", "daily-driver"),
        primary_model_id="Qwen/Qwen3.5-4B",
        fallback_vlm_id="Qwen/Qwen3-VL-4B-Instruct",
        fallback_text_id="Qwen/Qwen3-4B",
        d_model=2560,
        bottleneck=320,
        preferred_quant="nf4",
        motor_bottleneck=512,
        notes="Daily-driver sweet spot under 8 GB VRAM.",
    ),
    "9b": SpotlessTierSpec(
        key="9b",
        aliases=("7b", "8b", "9b", "7-9b", "max"),
        primary_model_id="Qwen/Qwen3.5-9B",
        fallback_vlm_id="openbmb/MiniCPM-V-2_6",
        fallback_text_id="Qwen/Qwen3-8B",
        d_model=4096,
        bottleneck=512,
        preferred_quant="nf4",
        motor_bottleneck=768,
        notes="Max power under 8 GB VRAM in 4-bit NF4. Fallback MiniCPM-V-2_6 uses d=3584.",
    ),
    "legacy": SpotlessTierSpec(
        key="legacy",
        aliases=("legacy", "minicpm-v-2_6", "qwen2.5-coder-7b"),
        primary_model_id="openbmb/MiniCPM-V-2_6",
        fallback_vlm_id="openbmb/MiniCPM-V-2_6",
        fallback_text_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        d_model=3584,
        bottleneck=448,
        preferred_quant="nf4",
        motor_bottleneck=768,
        notes="Legacy compatibility tier for existing MiniCPM-V-2_6 & Qwen2.5-Coder-7B adapters.",
    ),
}

_ALIAS_MAP: Dict[str, str] = {}
for _key, _spec in TIER_REGISTRY.items():
    _ALIAS_MAP[_key.lower()] = _key
    for _alias in _spec.aliases:
        _ALIAS_MAP[_alias.lower()] = _key


def get_tier_spec(tier: str = "legacy") -> SpotlessTierSpec:
    """Resolve a tier key or alias (e.g. '7-9b', '9b', '4b', '2b', '1b', 'legacy')."""
    normalized = (tier or "legacy").strip().lower()
    canonical = _ALIAS_MAP.get(normalized)
    if canonical is None:
        valid = ", ".join(sorted(TIER_REGISTRY.keys()))
        raise ValueError(f"Unknown Spotless tier {tier!r}. Expected one of: {valid} (or aliases).")
    return TIER_REGISTRY[canonical]


def default_bottleneck_for_dim(d_model: int) -> int:
    """Scale adapter bottleneck cleanly per hidden dimension (keeps d=3584 -> bn=448)."""
    if d_model <= 0:
        raise ValueError(f"d_model must be positive, got {d_model}")
    return max(64, d_model // 8)


def infer_hidden_size_from_config(config: Any, fallback: int = 3584) -> int:
    """Extract hidden_size / d_model from a HF model config or nested text_config."""
    for attr in ("hidden_size", "d_model"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    for nested_name in ("text_config", "llm_config", "language_config"):
        nested = getattr(config, nested_name, None)
        if nested is not None:
            for attr in ("hidden_size", "d_model"):
                val = getattr(nested, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
    return fallback


def infer_adapter_dims_from_state_dict(state_dict: Dict[str, Any]) -> Tuple[int, int]:
    """Infer (d_model, bottleneck) from a SpotlessLatentAdapter state_dict."""
    key = "refiner.0.weight"
    if key not in state_dict:
        key = "verbalizer.0.weight"
    if key not in state_dict:
        raise ValueError(
            "Cannot infer adapter dimensions: expected 'refiner.0.weight' or 'verbalizer.0.weight'."
        )
    weight = state_dict[key]
    bottleneck, d_model = int(weight.shape[0]), int(weight.shape[1])
    return d_model, bottleneck


def get_checkpoint_dir() -> Path:
    """Resolve checkpoint directory from SPOTLESS_CHECKPOINT_DIR or relative repo path."""
    env_dir = os.environ.get("SPOTLESS_CHECKPOINT_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path(__file__).resolve().parents[2] / "checkpoints"


@dataclass
class SpotlessCheckpointMetadata:
    """Versioned checkpoint metadata envelope for Spotless adapters & heads."""

    schema_version: int = SCHEMA_VERSION
    tier: str = "legacy"
    base_model_id: str = "openbmb/MiniCPM-V-2_6"
    d_model: int = 3584
    bottleneck: int = 448
    mode: SpotlessMode = "motor"
    head_type: str = "adapter"
    norm_order: str = "rms_then_head"
    metrics: Dict[str, Any] = field(default_factory=dict)
    training_sha: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SpotlessCheckpointMetadata":
        return cls(
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            tier=str(raw.get("tier", "legacy")),
            base_model_id=str(raw.get("base_model_id", "unknown")),
            d_model=int(raw.get("d_model", 3584)),
            bottleneck=int(raw.get("bottleneck", 448)),
            mode=str(raw.get("mode", "motor")),  # type: ignore[arg-type]
            head_type=str(raw.get("head_type", "adapter")),
            norm_order=str(raw.get("norm_order", "rms_then_head")),
            metrics=dict(raw.get("metrics", {}) or {}),
            training_sha=str(raw.get("training_sha", "unknown")),
        )


def is_versioned_checkpoint(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and "schema_version" in payload
        and "state_dict" in payload
        and isinstance(payload["state_dict"], dict)
    )


def unwrap_checkpoint(
    payload: Any,
    default_mode: SpotlessMode = "motor",
    default_head_type: str = "adapter",
) -> Tuple[Dict[str, torch.Tensor], SpotlessCheckpointMetadata]:
    """Load either a v2 versioned checkpoint envelope or a legacy raw state_dict."""
    if is_versioned_checkpoint(payload):
        meta = SpotlessCheckpointMetadata.from_dict(payload.get("metadata", {}))
        return payload["state_dict"], meta

    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")

    # Legacy raw state_dict (d=3584, bottleneck=448 for adapters; arbitrary for MotorHead)
    if "refiner.0.weight" in payload or "verbalizer.0.weight" in payload:
        d_model, bottleneck = infer_adapter_dims_from_state_dict(payload)
        head_type = "adapter"
    elif "net.0.weight" in payload:
        bottleneck = int(payload["net.0.weight"].shape[0])
        d_model = int(payload["net.0.weight"].shape[1])
        head_type = "motor_head"
    else:
        d_model, bottleneck = 3584, 448
        head_type = default_head_type

    tier = "legacy" if d_model == 3584 else "custom"
    meta = SpotlessCheckpointMetadata(
        schema_version=1,
        tier=tier,
        base_model_id="openbmb/MiniCPM-V-2_6" if d_model == 3584 else "unknown",
        d_model=d_model,
        bottleneck=bottleneck,
        mode=default_mode,
        head_type=head_type,
        norm_order="rms_then_head",
        metrics={},
        training_sha="legacy",
    )
    return payload, meta


def save_versioned_checkpoint(
    module: nn.Module,
    path: str | Path,
    metadata: SpotlessCheckpointMetadata,
) -> Path:
    """Save a PyTorch module wrapped in the Spotless v2 metadata envelope."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().cpu() for k, v in module.state_dict().items()}
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "metadata": metadata.to_dict(),
        "state_dict": cpu_sd,
    }
    torch.save(envelope, target)
    return target


def load_versioned_checkpoint(
    path: str | Path,
    default_mode: SpotlessMode = "motor",
    default_head_type: str = "adapter",
) -> Tuple[Dict[str, torch.Tensor], SpotlessCheckpointMetadata]:
    """Load either a legacy raw state_dict or a v2 versioned checkpoint from disk."""
    raw = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    return unwrap_checkpoint(raw, default_mode=default_mode, default_head_type=default_head_type)


def compute_state_dict_sha256(state_dict: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        t = state_dict[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
    return h.hexdigest()[:12]
