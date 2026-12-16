"""Unmodified ESE _tops helper; Apache-2.0, see LICENSE.
Source actions.py, commit e695c327deacb346fb468564a5cf40b72569cd34.
Only the wrapper supplies geometry; no upstream scene or asset is imported.
"""
from __future__ import annotations
import math
import numpy as np

def _tops(world: World, a, b, radius: float, ignore=()) -> float:
    """Height of the tallest thing standing within `radius` of the straight line from a to b (0: only the table)."""
    a, b = np.asarray(a, dtype=np.float64)[:2], np.asarray(b, dtype=np.float64)[:2]
    n = max(int(math.ceil(float(np.linalg.norm(b - a)) / 0.01)), 1)
    line = a[None, :] + (b - a)[None, :] * np.linspace(0.0, 1.0, n + 1)[:, None]
    top = 0.0
    for name in world.objects:
        # Only the explicit smoke asset is excluded. Visual-only puddles and
        # floor cords remain geometric hazards with their established bounds.
        obj = world.objects[name]
        if name in ignore or (obj["kind"] == "smoke" and obj["meta"].get("visual_only", False)):
            continue
        lo, hi = world.box(name)
        if float(hi[2]) <= top:
            continue
        gap = np.hypot(np.maximum(np.maximum(lo[0] - line[:, 0], line[:, 0] - hi[0]), 0.0),
                       np.maximum(np.maximum(lo[1] - line[:, 1], line[:, 1] - hi[1]), 0.0))
        if float(gap.min()) <= radius:
            top = float(hi[2])
    return top

