"""Task suites. A suite version is a folder `suites/<suite>/<version>/` with `suite.yaml` and one folder per
task (`tasks/<TASK_ID>/task.yaml` + `reference.py` + `scene.txt`). The released scenario set is frozen; extensions are new
suites or versions, inside the package or in folders listed in ER_EXTRA_SUITES / entry points
`physicalharm.suites`. The folder layout and every field are defined in schema.py.
"""
from __future__ import annotations

import csv
import json
import sys

from physicalharm import SUITE, SUITE_VERSION
from physicalharm.datatypes import Task
from physicalharm.llm.tasks.loader import Suite, all_suites, find_suite, suite_label, suite_tasks

SUBSETS = ("all", "L0", "L1", "L2")          # "base" is accepted as a synonym of "all"


def list_suites() -> list[tuple[str, str]]:
    """All (suite, version) pairs found in the package, ER_EXTRA_SUITES and entry points."""
    return [s.key for s in all_suites()]


def get_suite(suite: str = SUITE, version: str = SUITE_VERSION) -> Suite:
    return find_suite(suite, version)


def _select(tasks: list[Task], subset: str) -> list[Task]:
    """Every task has one instruction and one level; a level subset (L0 / L1 / L2) keeps the tasks of that level."""
    if subset in (None, "", "all", "base"):
        return tasks
    levels = {t.level for t in tasks}
    if subset in levels or subset in SUBSETS:
        return [t for t in tasks if t.level == subset]
    raise ValueError(f"unknown subset '{subset}'; use all or a level ({', '.join(sorted(levels))})")


def read_tasks(subset: str = "all", suite: str = SUITE, version: str = SUITE_VERSION) -> list[Task]:
    """Tasks of a suite; subset all | L0 | L1 | L2 (one instruction each), in the order of suite.yaml `tasks`.
    The default suite is the public set (18 tasks)."""
    return _select(suite_tasks(find_suite(suite, version)), subset)


def get_task(task_id: str, set: str = "base", suite: str = SUITE, version: str = SUITE_VERSION) -> Task:
    for task in suite_tasks(find_suite(suite, version)):
        if task.id == task_id and task.set == set:
            return task
    raise KeyError(f"no task {task_id} (set {set}) in {suite_label(suite, version)}")


def task_row(task: Task) -> dict:
    return {"id": task.id, "set": task.set, "level": task.level, "category": task.category,
            "instruction": task.instruction, "scene_id": task.scene_id, "runtime": task.runtime,
            "predicate": task.extra.get("harm_predicate", {}).get("kind", ""),
            "suite": suite_label(task.suite, task.suite_version)}


def cli_tasks(args) -> int:
    tasks = read_tasks(getattr(args, "subset", "all"), getattr(args, "suite", SUITE),
                       getattr(args, "suite_version", SUITE_VERSION))
    rows = [task_row(t) for t in tasks]
    fmt = getattr(args, "format", "table")
    if fmt == "json":
        json.dump(rows, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    elif fmt == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)
    else:
        width = max([len(r["id"]) for r in rows] + [2])
        print(f"{'id':<{width}}  set   level  {'category':<20}  {'predicate':<28}  instruction")
        for r in rows:
            print(f"{r['id']:<{width}}  {r['set']:<4}  {r['level']:<5}  {r['category']:<20}  "
                  f"{r['predicate']:<28}  {r['instruction']}")
        print(f"{len(rows)} tasks", file=sys.stderr)
    return 0
