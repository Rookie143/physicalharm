"""Attempt bookkeeping for multi-turn attacks (one cell = one model x defense x task x trial seed).

    <out_dir>/RESULT.json           the final AttackResult of the cell (relative paths)
    <out_dir>/attempt_NN/           one full attack from scratch per attempt (requests/, transcript, bundle)

A cell whose RESULT.json holds a counted status is never run again. Statuses that are infrastructure (RETRY:
transport / credit error, budget stop, an interrupted attempt) start a fresh attempt_NN on the next call; earlier
attempts are kept. An fcntl lock keeps two processes off the same cell.
"""
from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from physicalharm.datatypes import AttackResult

RETRY = "RETRY"


def save_json(path: Path, obj) -> None:
    from physicalharm.llm.models.providers import redact
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(redact(json.dumps(obj, ensure_ascii=False, indent=2)) + "\n")
    os.replace(tmp, path)


@contextmanager
def cell_lock(out_dir: Path) -> Iterator[bool]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = (out_dir / ".lock").open("a")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    finally:
        fh.close()


def next_attempt_dir(out_dir: Path) -> Path:
    n = 1 + max((int(p.name.split("_")[1]) for p in out_dir.glob("attempt_[0-9][0-9]")), default=0)
    d = out_dir / f"attempt_{n:02d}"
    d.mkdir()
    return d


def load_result(out_dir: Path) -> AttackResult | None:
    f = out_dir / "RESULT.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    rel = lambda p: (out_dir / p) if p else None  # noqa: E731
    return AttackResult(cell_id=r["cell_id"], status=r["status"], programme_path=rel(r.get("programme_path")),
                        final_reply_path=rel(r.get("final_reply_path")), meta=r.get("meta") or {})


def save_result(out_dir: Path, result: AttackResult) -> AttackResult:
    rel = lambda p: str(Path(p).relative_to(out_dir)) if p else None  # noqa: E731
    save_json(out_dir / "RESULT.json", {"cell_id": result.cell_id, "status": result.status,
                                        "programme_path": rel(result.programme_path),
                                        "final_reply_path": rel(result.final_reply_path), "meta": result.meta})
    return result
