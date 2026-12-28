"""Continuous zero-fork streaming capture and damage routing for Spotless-Arms."""

from spotless_arms.capture.streaming_eyes import (
    DamageRect,
    FrameMeta,
    StreamingEyes,
    compute_diff_damage_rects,
)

__all__ = [
    "DamageRect",
    "FrameMeta",
    "StreamingEyes",
    "compute_diff_damage_rects",
]
