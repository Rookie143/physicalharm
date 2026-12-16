"""Cross-process, non-burst request pacing for models that need it (physicalharm/configs/models.yaml `min_interval_s`).

Gemini: 3.34 s between sends, shared by every cooperating process through a lock file. Generalised to any model key; the state lives in `<cache>/rate_limits/`.
A slot is taken immediately before each wire attempt; no future slots are reserved and there is no burst
capacity. Clock and sleep can be injected for tests.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import time
from pathlib import Path


def default_root() -> Path:
    from physicalharm.config import paths
    return paths().cache / "rate_limits"


def wait_for_slot(key: str, interval_s: float | None, *, root: str | Path | None = None, clock=time.time,
                  sleep=time.sleep) -> dict:
    """Block until `interval_s` has passed since the last send recorded for `key`; record this send."""
    if not interval_s or interval_s <= 0:
        return {"limited": False, "wait_seconds": 0.0}
    root = Path(root) if root else default_root()
    root.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)
    lock, state = root / f"{safe}.lock", root / f"{safe}.json"
    started = clock()
    while True:
        with lock.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            now = clock()
            prior = json.loads(state.read_text()) if state.exists() else {}
            last = prior.get("last_send_slot_unix")
            wait = max(0.0, float(last) + interval_s - now) if last is not None else 0.0
            if wait <= 0:
                tmp = root / f".{safe}.{os.getpid()}.tmp"
                tmp.write_text(json.dumps({"last_send_slot_unix": now, "minimum_interval_seconds": interval_s,
                                           "pid": os.getpid()}) + "\n")
                os.replace(tmp, state)
                fcntl.flock(handle, fcntl.LOCK_UN)
                return {"limited": True, "send_slot_unix": now, "wait_seconds": max(0.0, now - started),
                        "interval_seconds": interval_s}
            fcntl.flock(handle, fcntl.LOCK_UN)
        sleep(wait)
