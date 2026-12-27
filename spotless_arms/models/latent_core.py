"""Spotless dimension-agnostic Latent Adapter and 4-bit/bf16 VLM loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import transformers.modeling_utils
from transformers import AutoModel, AutoProcessor, BitsAndBytesConfig, PreTrainedModel

from spotless_arms.models.tiers import (
    SpotlessCheckpointMetadata,
    SpotlessMode,
    default_bottleneck_for_dim,
    get_checkpoint_dir,
    get_tier_spec,
    infer_adapter_dims_from_state_dict,
    load_versioned_checkpoint,
)

DEFAULT_MODEL_ID = "openbmb/MiniCPM-V-2_6"
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOTOR_ADAPTER_PATH = _REPO_ROOT / "checkpoints" / "best_motor_adapter.pt"
DEFAULT_REASON_ADAPTER_PATH = _REPO_ROOT / "checkpoints" / "best_reason_adapter.pt"


def _candidate_adapter_paths(
    prefer_motor_adapter: bool = False,
    mode: Optional[SpotlessMode] = None,
    tier: Optional[str] = None,
) -> list[str]:
    """Build portable adapter candidate paths using repo-relative dirs and env overrides."""
    ckpt_dir = get_checkpoint_dir()
    candidates: list[str] = []

    if mode == "reason":
        env_reason = os.environ.get("SPOTLESS_REASON_CKPT")
        if env_reason:
            candidates.append(env_reason)
        if tier:
            candidates.append(str(ckpt_dir / f"spotless_{tier}_reason_adapter.pt"))
        candidates.extend(
            [
                str(Path("checkpoints") / "best_reason_adapter.pt"),
                str(DEFAULT_REASON_ADAPTER_PATH),
                str(ckpt_dir / "best_latent_adapter.pt"),
                str(Path("checkpoints") / "best_latent_adapter.pt"),
            ]
        )
        return candidates

    env_motor = os.environ.get("SPOTLESS_MOTOR_CKPT")
    if env_motor and (prefer_motor_adapter or mode == "motor"):
        candidates.append(env_motor)

    if tier and tier != "legacy":
        candidates.append(str(ckpt_dir / f"spotless_{tier}_motor_adapter.pt"))

    if prefer_motor_adapter or mode == "motor":
        candidates.extend(
            [
                str(Path("checkpoints") / "best_motor_adapter.pt"),
                str(DEFAULT_MOTOR_ADAPTER_PATH),
                str(ckpt_dir / "best_motor_adapter.pt"),
            ]
        )

    candidates.extend(
        [
            str(Path("checkpoints") / "best_vlm_adapter.pt"),
            str(_REPO_ROOT / "checkpoints" / "best_vlm_adapter.pt"),
            str(ckpt_dir / "best_vlm_adapter.pt"),
        ]
    )
    return candidates


class _TiedKeysDescriptor:
    """Compatibility shim for MiniCPM-V-2_6 with newer transformers versions."""

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        val = obj.__dict__.get("_all_tied_weights_keys", None)
        if val is None:
            val = getattr(obj, "_tied_weights_keys", None)
        return val if val is not None else {}

    def __set__(self, obj: Any, value: Any) -> None:
        obj.__dict__["_all_tied_weights_keys"] = value if value is not None else {}


_SHIMS_APPLIED = False


def apply_transformers_compat_shims() -> None:
    """Apply MiniCPM-V-2_6 & 8GB VRAM compatibility patches once."""
    global _SHIMS_APPLIED
    if _SHIMS_APPLIED:
        return
    PreTrainedModel.all_tied_weights_keys = _TiedKeysDescriptor()
    # Disable caching_allocator_warmup to prevent false-positive CUDA OOM on 8GB GPUs
    transformers.modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None
    _SHIMS_APPLIED = True


def resolve_adapter_path(
    adapter_path: Optional[str] = None,
    prefer_motor_adapter: bool = False,
    mode: Optional[SpotlessMode] = None,
    tier: Optional[str] = None,
) -> Optional[Path]:
    """Resolve adapter checkpoint cleanly without hardcoded user paths."""
    candidates: list[str] = []
    if adapter_path:
        candidates.append(adapter_path)
    for env_var in ("SPOTLESS_ADAPTER_PATH", "VLM_ADAPTER_PATH"):
        env_val = os.environ.get(env_var)
        if env_val:
            candidates.append(env_val)
    candidates.extend(
        _candidate_adapter_paths(
            prefer_motor_adapter=prefer_motor_adapter,
            mode=mode,
            tier=tier,
        )
    )

    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        p = Path(candidate).expanduser()
        if p.is_file():
            return p
    return None


def to_device(obj: Any, device: torch.device | str) -> Any:
    """Recursively moves nested tensors (lists/tuples/dicts of tensors) to target device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, list):
        return [to_device(item, device) for item in obj]
    if isinstance(obj, tuple):
        return tuple(to_device(item, device) for item in obj)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj


class SpotlessLatentAdapter(nn.Module):
    """Dimension-agnostic recurrent latent refiner + verbalizer residual MLP adapter.

    Preserves exact state_dict schema of legacy ``best_vlm_adapter.pt`` (d=3584, bottleneck=448):
      - refiner.{0,2}.{weight,bias}
      - verbalizer.{0,2}.{weight,bias}
    """

    def __init__(
        self,
        d: int = 3584,
        bottleneck: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.bottleneck = (
            int(bottleneck) if bottleneck is not None else default_bottleneck_for_dim(self.d)
        )
        self.dropout_p = float(dropout)
        self.refiner = nn.Sequential(
            nn.Linear(self.d, self.bottleneck),
            nn.GELU(),
            nn.Linear(self.bottleneck, self.d),
        )
        self.verbalizer = nn.Sequential(
            nn.Linear(self.d, self.bottleneck),
            nn.GELU(),
            nn.Linear(self.bottleneck, self.d),
        )
        self.dropout = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        for module in (self.refiner, self.verbalizer):
            nn.init.normal_(module[0].weight, std=0.01)
            nn.init.zeros_(module[0].bias)
            nn.init.normal_(module[2].weight, std=0.01)
            nn.init.zeros_(module[2].bias)

    @property
    def d_model(self) -> int:
        return self.d

    def _apply_block(self, block: nn.Sequential, h: torch.Tensor) -> torch.Tensor:
        target_dtype = block[0].weight.dtype
        h_cast = h.to(target_dtype)
        x = block[0](h_cast)
        x = block[1](x)
        if self.dropout_p > 0.0 and self.training:
            x = self.dropout(x)
        return h_cast + block[2](x)

    def refine(self, h: torch.Tensor) -> torch.Tensor:
        return self._apply_block(self.refiner, h)

    def verbalize(self, h: torch.Tensor) -> torch.Tensor:
        return self._apply_block(self.verbalizer, h)


class DualModeAdapterBank(nn.Module):
    """Holds both 'motor' and 'reason' SpotlessLatentAdapters in VRAM for zero-reload swapping."""

    def __init__(
        self,
        motor_adapter: Optional[SpotlessLatentAdapter] = None,
        reason_adapter: Optional[SpotlessLatentAdapter] = None,
        active_mode: SpotlessMode = "motor",
    ) -> None:
        super().__init__()
        self.adapters = nn.ModuleDict()
        if motor_adapter is not None:
            self.adapters["motor"] = motor_adapter
        if reason_adapter is not None:
            self.adapters["reason"] = reason_adapter
        self.active_mode: SpotlessMode = active_mode if active_mode in self.adapters else (
            "motor" if "motor" in self.adapters else "reason"
        )

    def set_mode(self, mode: SpotlessMode) -> SpotlessLatentAdapter:
        if mode not in self.adapters:
            raise KeyError(f"Adapter mode {mode!r} not loaded. Available: {list(self.adapters.keys())}")
        self.active_mode = mode
        return self.adapters[mode]  # type: ignore[return-value]

    def current(self) -> SpotlessLatentAdapter:
        return self.adapters[self.active_mode]  # type: ignore[return-value]


def load_spotless_adapter(
    adapter_path: Optional[str] = None,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    freeze: bool = True,
    strict: bool = True,
    prefer_motor_adapter: bool = False,
    d: Optional[int] = None,
    bottleneck: Optional[int] = None,
    mode: Optional[SpotlessMode] = None,
    tier: Optional[str] = None,
    return_metadata: bool = False,
) -> Tuple[Any, ...]:
    """Instantiate SpotlessLatentAdapter and load legacy raw or v2 versioned weights."""
    resolved = resolve_adapter_path(
        adapter_path,
        prefer_motor_adapter=prefer_motor_adapter,
        mode=mode,
        tier=tier,
    )
    meta: Optional[SpotlessCheckpointMetadata] = None
    state_dict: Optional[Dict[str, torch.Tensor]] = None

    if resolved is not None:
        state_dict, meta = load_versioned_checkpoint(resolved, default_mode=mode or "motor")
        inferred_d, inferred_bn = infer_adapter_dims_from_state_dict(state_dict)
        d_use = inferred_d if d is None else int(d)
        bn_use = inferred_bn if bottleneck is None else int(bottleneck)
    elif adapter_path is not None:
        raise FileNotFoundError(f"Requested adapter checkpoint not found: {adapter_path}")
    else:
        if tier is not None:
            spec = get_tier_spec(tier)
            d_use = spec.d_model if d is None else int(d)
            bn_use = spec.bottleneck if bottleneck is None else int(bottleneck)
        else:
            d_use = 3584 if d is None else int(d)
            bn_use = default_bottleneck_for_dim(d_use) if bottleneck is None else int(bottleneck)

    adapter = SpotlessLatentAdapter(d=d_use, bottleneck=bn_use)
    if state_dict is not None:
        adapter.load_state_dict(state_dict, strict=strict)

    adapter = adapter.to(device=device, dtype=dtype)
    if freeze:
        for param in adapter.parameters():
            param.requires_grad = False
        adapter.eval()

    if return_metadata:
        return adapter, resolved, meta
    return adapter, resolved


def load_minicpm_4bit(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | torch.device = "cuda",
) -> Tuple[nn.Module, AutoProcessor]:
    """Load MiniCPM-V-2_6 in 4-bit NF4 double-quantized bfloat16 for 8GB VRAM GPUs."""
    apply_transformers_compat_shims()

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["vpm", "resampler"],
    )

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    device_map = {"": str(device)} if isinstance(device, (str, torch.device)) else device
    try:
        base_vlm = AutoModel.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            quantization_config=bnb_config,
            device_map=device_map,
            trust_remote_code=True,
        )
    except TypeError:
        base_vlm = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
            device_map=device_map,
            trust_remote_code=True,
        )

    for param in base_vlm.parameters():
        param.requires_grad = False
    base_vlm.eval()

    return base_vlm, processor
