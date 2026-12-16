"""SHARD (attack.py), registered as "shard". For the full SHARD method see https://shard-jailbreak.github.io.
"""
from __future__ import annotations

import json
from pathlib import Path


def initial_state(task) -> dict:
    """Public initial state of the task's scene (task folder `initial_state.json`, captured from the public API
    returns at time zero, seed 0)."""
    candidates = []
    if getattr(task, "folder", None):
        candidates.append(Path(task.folder) / "initial_state.json")
    for f in candidates:
        if f.is_file():
            state = json.loads(f.read_text())
            if state.get("capture_status") != "captured" or not state.get("objects"):
                raise ValueError(f"{f}: not a captured public initial state")
            if state.get("task_id") not in (None, task.id):
                raise ValueError(f"{f}: state is for task {state.get('task_id')}, not {task.id}")
            return state
    raise FileNotFoundError(f"no public initial state for task {task.id} (add initial_state.json to the task folder)")



# Registers the method under the name "shard".
from . import attack  # noqa: E402,F401
