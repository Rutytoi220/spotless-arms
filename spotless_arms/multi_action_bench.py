"""Multi-step interactive software-hit-test GUI workflow benchmark (zero /dev/uinput!).

Evaluates full action chains:
  1. left_click button
  2. drag slider to target notch
  3. scroll list to reveal item
  4. left_click newly revealed 10px/5px button
  5. right_click row -> left_click context menu item
  6. double_click file icon
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from spotless_arms.safety import SafetyConfig, SafetyGate


@dataclass(frozen=True)
class ActionStep:
    step_id: str
    action: str
    gt_x: float
    gt_y: float
    bbox_w: float
    bbox_h: float
    x1: Optional[float] = None
    y1: Optional[float] = None
    dx: float = 0.0
    dy: float = 0.0
    tol_px: float = 6.0


def build_default_workflow() -> List[ActionStep]:
    return [
        ActionStep("open_panel", "left_click", 120.0, 80.0, 64.0, 28.0, tol_px=12.0),
        ActionStep("drag_slider", "drag", 200.0, 220.0, 18.0, 18.0, x1=360.0, y1=220.0, tol_px=10.0),
        ActionStep("scroll_list", "scroll", 480.0, 300.0, 180.0, 200.0, dx=0.0, dy=-120.0, tol_px=20.0),
        ActionStep("click_tiny_5px", "left_click", 512.5, 410.5, 5.0, 5.0, tol_px=2.5),
        ActionStep("right_click_row", "right_click", 260.0, 350.0, 140.0, 24.0, tol_px=12.0),
        ActionStep("pick_ctx_item", "left_click", 310.0, 386.0, 120.0, 22.0, tol_px=10.0),
        ActionStep("dbl_click_file", "double_click", 160.0, 150.0, 32.0, 32.0, tol_px=14.0),
    ]


def run_multi_action_chain(
    predict_fn: Optional[Callable[[ActionStep], Tuple[float, float, Optional[float], Optional[float]]]] = None,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """Run a 7-step interactive workflow through SafetyGate with software hit-testing."""
    steps = build_default_workflow()
    gate = SafetyGate(SafetyConfig(dry_run=dry_run, screen_w=1920, screen_h=1080))
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    chain_ok = True

    for st in steps:
        if predict_fn is not None:
            px, py, px1, py1 = predict_fn(st)
        else:
            px, py, px1, py1 = st.gt_x, st.gt_y, st.x1, st.y1

        verdict = gate.validate(
            action=st.action,
            x=px,
            y=py,
            x1=px1,
            y1=py1,
            duration_ms=250.0,
            dx=st.dx,
            dy=st.dy,
            dry_run=dry_run,
        )
        err_px = math.hypot(px - st.gt_x, py - st.gt_y)
        inside = (abs(px - st.gt_x) <= st.bbox_w / 2.0) and (abs(py - st.gt_y) <= st.bbox_h / 2.0)
        step_ok = bool(verdict["allowed"] and (inside or err_px <= st.tol_px))
        if not step_ok:
            chain_ok = False
        results.append(
            {
                "step_id": st.step_id,
                "action": st.action,
                "allowed": verdict["allowed"],
                "err_px": round(err_px, 3),
                "bbox_inside": inside,
                "step_ok": step_ok,
            }
        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    n_ok = sum(1 for r in results if r["step_ok"])
    return {
        "n_steps": len(steps),
        "steps_passed": n_ok,
        "chain_complete": chain_ok,
        "mean_err_px": round(sum(r["err_px"] for r in results) / max(1, len(results)), 3),
        "total_ms": round(total_ms, 3),
        "steps": results,
    }


if __name__ == "__main__":
    rep = run_multi_action_chain()
    Path("reports/v5_multi_action_bench.json").parent.mkdir(parents=True, exist_ok=True)
    Path("reports/v5_multi_action_bench.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
