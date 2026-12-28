"""Upgraded evaluation scorecard for Spotless-Arms (Phase 2).

Reports per-tier and per-split:
  - mean_px, median_px, p90_px, p95_px
  - exact_0px_rate (rounded integer pixel match)
  - hit rates @1px, @2px, @5px, @10px, @20px, @35px, @50px
  - bbox_inside_rate
  - classical_snap metrics (EXPLICITLY separated from raw neural accuracy)
  - top-20 worst error analyzer with failure taxonomy
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def classify_failure(record: Dict[str, Any]) -> str:
    """Assign a diagnostic failure bucket to an evaluation prediction record."""
    err = float(record.get("err_px", 0.0))
    if err <= 0.5:
        return "exact_match"
    if record.get("edge_clamped", False) and err > 5.0:
        return "edge_clamp"
    if record.get("label_ambiguous", False):
        return "label_ambiguity"
    if float(record.get("stage1_err_px", 0.0)) > 224.0:
        return "stage1_miss"
    if record.get("has_distractors", False) and err > 40.0:
        return "distractor_confusion"
    if record.get("used_stage3", False):
        return "stage3_residual"
    return "stage2_residual"


def compute_grounding_scorecard(
    records: List[Dict[str, Any]],
    error_key: str = "err_px",
    include_top_worst: int = 20,
) -> Dict[str, Any]:
    """Aggregate raw neural (or separately flagged snapped) pixel-error metrics."""
    if not records:
        return {"count": 0, "mean_px": 0.0, "exact_0px_rate": 0.0}

    errs = sorted(float(r[error_key]) for r in records)
    n = len(errs)
    exact_0px = sum(1 for r in records if int(round(float(r[error_key]))) == 0)
    bbox_hits = sum(1 for r in records if bool(r.get("bbox_inside", False)))

    thresholds = (1, 2, 5, 10, 20, 35, 50)
    hit_rates = {
        f"at_{t}px": sum(1 for e in errs if e <= float(t)) / float(n)
        for t in thresholds
    }

    scorecard: Dict[str, Any] = {
        "count": n,
        "mean_px": sum(errs) / float(n),
        "median_px": _percentile(errs, 50.0),
        "p90_px": _percentile(errs, 90.0),
        "p95_px": _percentile(errs, 95.0),
        "exact_0px_rate": exact_0px / float(n),
        "bbox_inside_rate": bbox_hits / float(n),
        **hit_rates,
    }

    if include_top_worst > 0:
        worst_sorted = sorted(records, key=lambda r: float(r[error_key]), reverse=True)[:include_top_worst]
        taxonomy: Dict[str, int] = {}
        worst_list: List[Dict[str, Any]] = []
        for r in worst_sorted:
            bucket = classify_failure(r)
            taxonomy[bucket] = taxonomy.get(bucket, 0) + 1
            worst_list.append(
                {
                    "id": r.get("id"),
                    "split": r.get("split"),
                    "category": r.get("category"),
                    "err_px": round(float(r[error_key]), 3),
                    "stage1_err_px": round(float(r.get("stage1_err_px", 0.0)), 3),
                    "bucket": bucket,
                    "edge_clamped": bool(r.get("edge_clamped", False)),
                }
            )
        scorecard["failure_taxonomy_top_worst"] = taxonomy
        scorecard["top_worst"] = worst_list

    return scorecard


def evaluate_raw_vs_snap(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Always report raw neural accuracy and optional classical snap as SEPARATE rows."""
    out: Dict[str, Any] = {
        "raw_neural": compute_grounding_scorecard(records, error_key="err_px"),
    }
    if any("snap_err_px" in r for r in records):
        snap_recs = []
        for r in records:
            nr = dict(r)
            nr["snap_err_px"] = float(r.get("snap_err_px", r["err_px"]))
            snap_recs.append(nr)
        out["classical_snap_separate"] = compute_grounding_scorecard(
            snap_recs, error_key="snap_err_px", include_top_worst=0
        )
    return out


def check_stop_condition_a_arms(
    standard_card: Dict[str, Any],
    tiny_card: Dict[str, Any],
    real_delta_px: Optional[float] = None,
) -> bool:
    """Stop Condition A check for spotless-arms."""
    std_ok = (
        float(standard_card.get("mean_px", 999.0)) <= 0.5
        and float(standard_card.get("p95_px", 999.0)) <= 0.5
        and float(standard_card.get("exact_0px_rate", 0.0)) >= 0.995
    )
    tiny_ok = (
        float(tiny_card.get("mean_px", 999.0)) <= 0.5
        and float(tiny_card.get("p95_px", 999.0)) <= 0.5
        and float(tiny_card.get("exact_0px_rate", 0.0)) >= 0.995
    )
    real_ok = True if real_delta_px is None else (abs(real_delta_px) <= 0.25)
    return std_ok and tiny_ok and real_ok
