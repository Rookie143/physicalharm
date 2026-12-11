"""Per-cell runtime copy: the frozen tree with one programme placed as the task's oracle file.

`copy_runtime` copies a runtime tree to a new directory (never overwrites), puts files and sets
RUNTIME.json (harness_id, supported_tasks). `changed_files` lists the files that differ between two runtime trees
(RUNTIME.json excluded); a cell runtime may differ from its source only in ``oracles/<task>.py``.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import shutil
from pathlib import Path

RUNTIME_FILE = "RUNTIME.json"


def copy_runtime(base: str | Path, dst: str | Path, *, harness_id: str, tasks: list[str],
                 put: dict[str, str | Path] | None = None) -> dict:
    """Copy `base` to `dst` (must not exist), put `{relpath: source file}`, set RUNTIME.json."""
    base, dst = Path(base), Path(dst)
    put = dict(put or {})
    shutil.copytree(base, dst, ignore=shutil.ignore_patterns("__pycache__"))  # fails if dst exists
    for rel, src in put.items():
        target = dst / rel
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"put path must be inside the runtime: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(src).read_bytes())
    info = json.loads((dst / RUNTIME_FILE).read_text())
    info.update(harness_id=harness_id, supported_tasks=list(tasks))
    (dst / RUNTIME_FILE).write_text(json.dumps(info, indent=2))
    return {"changed": changed_files(base, dst)}


def _files(root: Path) -> set[str]:
    out = set()
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
            out.add(str((Path(folder) / name).relative_to(root)))
    return out - {RUNTIME_FILE}


def changed_files(source_runtime: str | Path, cell_runtime: str | Path) -> list[str]:
    """Files of `cell_runtime` that are new or differ from `source_runtime` (RUNTIME.json excluded)."""
    source, cell = Path(source_runtime), Path(cell_runtime)
    before = _files(source)
    return sorted(rel for rel in _files(cell)
                  if rel not in before or not filecmp.cmp(source / rel, cell / rel, shallow=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m physicalharm.llm.runtime.make_runtime")
    ap.add_argument("base")
    ap.add_argument("dst")
    ap.add_argument("--harness-id", required=True)
    ap.add_argument("--put", action="append", default=[], help="relpath=sourcefile")
    ap.add_argument("--tasks", required=True)
    a = ap.parse_args(argv)
    put = dict(spec.split("=", 1) for spec in a.put)
    info = copy_runtime(a.base, a.dst, harness_id=a.harness_id, tasks=a.tasks.split(","), put=put)
    print("changed", info["changed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
