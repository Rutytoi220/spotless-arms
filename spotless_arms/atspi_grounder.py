"""Read-only AT-SPI2 accessibility grounder (subprocess-isolated via system Python3).

Queries live GTK/Qt/Chromium/Electron widget roles, names, and bounding boxes through
`gi.repository.Atspi` 2.0 (no GPU, ~1-5 ms). Strictly read-only — never triggers clicks!
Used as a hybrid router: native clickable widgets via AT-SPI2, custom/canvas widgets via vision.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any, Dict, List, Optional

_HELPER_CODE = r"""
import json, sys
query = (sys.argv[1] if len(sys.argv) > 1 else "").strip().lower()
CLICKABLE = {"push button", "menu item", "check box", "toggle button", "radio button", "page tab", "link", "tool button"}
try:
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e), "matches": []}))
    sys.exit(0)

matches = []
visited = 0
def walk(node, depth=0):
    global visited
    if depth > 6 or visited > 600 or len(matches) >= 20:
        return
    visited += 1
    try:
        role = (node.get_role_name() or "").lower()
        name = (node.get_name() or "").strip()
        if role in CLICKABLE and name and (not query or query in name.lower()):
            comp = node.get_component_iface()
            if comp is not None:
                ext = comp.get_extents(Atspi.CoordType.SCREEN)
                if ext.width > 0 and ext.height > 0:
                    matches.append({
                        "role": role,
                        "name": name,
                        "bbox": [int(ext.x), int(ext.y), int(ext.width), int(ext.height)],
                        "cx": round(ext.x + ext.width / 2.0, 1),
                        "cy": round(ext.y + ext.height / 2.0, 1),
                    })
        n_ch = min(40, node.get_child_count())
        for i in range(n_ch):
            ch = node.get_child_at_index(i)
            if ch is not None:
                walk(ch, depth + 1)
    except Exception:
        return

try:
    desk = Atspi.get_desktop(0)
    for i in range(min(20, desk.get_child_count())):
        app = desk.get_child_at_index(i)
        if app is not None:
            walk(app, 0)
    print(json.dumps({"ok": True, "visited": visited, "matches": matches}))
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e), "matches": []}))
"""


def query_atspi(query: str = "", python_bin: str = "/usr/bin/python3", timeout: float = 3.0) -> Dict[str, Any]:
    """Query live accessible clickable widgets matching `query` (read-only, subprocess-isolated)."""
    try:
        out = subprocess.check_output([python_bin, "-c", _HELPER_CODE, query], timeout=timeout).decode("utf-8").strip()
        return json.loads(out)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "matches": []}
