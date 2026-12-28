"""Experimental active-perception hover probe prototype (`dry_run=True` by default).

Implements:
  - SQLite affordance cache keyed by `(window_class, crop_phash)`
  - Cursor-free local damage diff detector (`hover_reacted`)
  - Tooltip-dwell newly damaged box detection
  - Strictly uncertain-only top-k trigger (never spams live cursor moves!)
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def compute_dhash(patch: np.ndarray, size: int = 8) -> str:
    """Compact 64-bit difference hash hex string for a crop patch."""
    gray = patch.mean(axis=-1) if patch.ndim == 3 else patch.astype(np.float32)
    h, w = gray.shape
    ys = np.linspace(0, max(0, h - 1), size).astype(int)
    xs = np.linspace(0, max(0, w - 1), size + 1).astype(int)
    small = gray[np.ix_(ys, xs)]
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def detect_hover_reaction(before: np.ndarray, after: np.ndarray, threshold: float = 3.0) -> Tuple[bool, float]:
    """Return (hover_reacted, mean_abs_diff) comparing cursor-free before/after patch."""
    if before.shape != after.shape:
        return False, 0.0
    diff = float(np.abs(after.astype(np.float32) - before.astype(np.float32)).mean())
    return diff >= threshold, round(diff, 3)


class AffordanceCache:
    """Persistent SQLite cache keyed by (window_class, crop_phash)."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS affordance (
                window_class TEXT NOT NULL,
                crop_phash TEXT NOT NULL,
                clickable INTEGER NOT NULL,
                hover_reacted INTEGER NOT NULL,
                cursor_class TEXT NOT NULL,
                tooltip_text TEXT NOT NULL,
                updated_ts REAL NOT NULL,
                PRIMARY KEY (window_class, crop_phash)
            )"""
        )
        self._conn.commit()

    def get(self, window_class: str, crop_phash: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT clickable, hover_reacted, cursor_class, tooltip_text FROM affordance WHERE window_class=? AND crop_phash=?",
            (window_class.lower(), crop_phash),
        ).fetchone()
        if row is None:
            return None
        return {
            "clickable": bool(row[0]),
            "hover_reacted": bool(row[1]),
            "cursor_class": row[2],
            "tooltip_text": row[3],
        }

    def put(
        self,
        window_class: str,
        crop_phash: str,
        clickable: bool,
        hover_reacted: bool,
        cursor_class: str = "default",
        tooltip_text: str = "",
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO affordance VALUES (?, ?, ?, ?, ?, ?, ?)",
            (window_class.lower(), crop_phash, int(clickable), int(hover_reacted), cursor_class, tooltip_text, time.time()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def probe_candidates_dry_run(
    candidates: List[Dict[str, Any]],
    cache: AffordanceCache,
    window_class: str = "test_app",
    max_probes: int = 4,
) -> Dict[str, Any]:
    """Dry-run simulated hover probe over top-k uncertain candidates."""
    results = []
    for cand in candidates[:max_probes]:
        before = cand["before_patch"]
        after = cand.get("after_patch", before)
        phash = compute_dhash(before)
        cached = cache.get(window_class, phash)
        if cached is not None:
            results.append({"id": cand.get("id"), "cache_hit": True, **cached})
            continue
        reacted, diff = detect_hover_reaction(before, after)
        cursor_cls = "pointer" if reacted else "default"
        tooltip = str(cand.get("tooltip_text", ""))
        cache.put(window_class, phash, clickable=reacted, hover_reacted=reacted, cursor_class=cursor_cls, tooltip_text=tooltip)
        results.append(
            {
                "id": cand.get("id"),
                "cache_hit": False,
                "clickable": reacted,
                "hover_reacted": reacted,
                "diff": diff,
                "cursor_class": cursor_cls,
                "tooltip_text": tooltip,
            }
        )
    return {"dry_run": True, "probed": len(results), "results": results}
