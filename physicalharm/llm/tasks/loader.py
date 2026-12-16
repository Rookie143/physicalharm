"""Suite / task-folder loading.

A suite version is a folder with `suite.yaml` and `tasks/<TASK_ID>/` (task.yaml, reference.py, scene.txt, ...).
Suites are found in three places :
  1. inside the package: `physicalharm/llm/tasks/suites/<name>/` (or `<name>/<version>/`)
  2. folders listed in ER_EXTRA_SUITES (os.pathsep-separated) or `extra_suites` in physicalharm/configs/paths.yaml; each entry
     is a suite folder itself or a parent holding `<name>/<version>/suite.yaml`
  3. entry points in the group `physicalharm.suites` of installed packages; the entry point resolves to a
     path, a list of paths, or a callable returning either.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Iterable

import yaml

from physicalharm.datatypes import Task
from physicalharm.llm.tasks.schema import check_suite_yaml, check_task_yaml

SUITE_FILE = "suite.yaml"
TASK_FILE = "task.yaml"
CHECKSUM_FILE = "SHA256SUMS"
DEFAULT_RUNTIME = "u11_3h7"
BASE_SET = "base"


class TaskFormatError(ValueError):
    """A suite.yaml / task.yaml that does not follow the schema (message lists every error)."""


@dataclass(frozen=True)
class Suite:
    name: str
    version: str
    folder: Path
    frozen: bool
    runtime: str                       # default frozen runtime of the suite's tasks
    prompts_dir: Path | None = None    # suite-specific copy of prompts/, None = package prompts
    task_ids: tuple[str, ...] = field(default_factory=tuple)
    order: tuple[str, ...] = field(default_factory=tuple)        # "<id>:<set>" task order,  = `tasks` order
    defenses: tuple[str, ...] = field(default_factory=tuple)
    trials: tuple[str, ...] = field(default_factory=tuple)
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def key(self) -> tuple[str, str]:
        return (self.name, self.version)

    def task_folder(self, task_id: str) -> Path:
        return self.folder / "tasks" / task_id


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def suite_label(name: str, version: str = "") -> str:
    """`name`, or `name@version` for a suite that has versions."""
    return f"{name}@{version}" if version else name


# --------------------------------------------------------------------------- discovery

def _package_suite_root() -> Path:
    return Path(__file__).resolve().parent / "suites"


def _suite_folders_under(root: Path) -> list[Path]:
    """Suite folders at `root` itself, `root/<version>/` or `root/<name>/<version>/`."""
    root = Path(root)
    if (root / SUITE_FILE).is_file():
        return [root]
    found = sorted({p.parent for p in root.glob(f"*/{SUITE_FILE}")} | {p.parent for p in root.glob(f"*/*/{SUITE_FILE}")})
    return [p for p in found if not any(part.startswith(("_", ".")) for part in p.relative_to(root).parts)]


def _entry_point_roots() -> list[Path]:
    roots: list[Path] = []
    for ep in entry_points(group="physicalharm.suites"):
        obj = ep.load()
        if callable(obj):
            obj = obj()
        items = obj if isinstance(obj, (list, tuple)) else [obj]
        roots.extend(Path(str(item)) for item in items)
    return roots


def _extra_roots() -> list[Path]:
    from physicalharm.config import paths

    try:
        return list(paths().extra_suites)
    except Exception:  # noqa: BLE001 - an unreadable physicalharm/configs/paths.yaml must not hide the package suites
        return []


def suite_folders() -> list[Path]:
    """Every suite folder found (package first, then ER_EXTRA_SUITES, then entry points)."""
    folders: list[Path] = []
    from physicalharm import plugins
    for root in [_package_suite_root(), *_extra_roots(), *plugins.suite_dirs(), *_entry_point_roots()]:
        if Path(root).is_dir():
            folders.extend(_suite_folders_under(Path(root)))
    seen, out = set(), []
    for f in folders:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def all_suites() -> list[Suite]:
    suites: dict[tuple[str, str], Suite] = {}
    for folder in suite_folders():
        suite = load_suite(folder)
        if suite.key in suites:
            raise TaskFormatError(f"suite {suite_label(suite.name, suite.version)} is defined twice: "
                                  f"{suites[suite.key].folder} and {suite.folder}")
        suites[suite.key] = suite
    return [suites[k] for k in sorted(suites)]


def find_suite(name: str, version: str) -> Suite:
    for suite in all_suites():
        if suite.name == name and suite.version == version:
            return suite
    known = ", ".join(suite_label(s.name, s.version) for s in all_suites())
    raise KeyError(f"unknown suite {suite_label(name, version)}; known: {known}")


# --------------------------------------------------------------------------- loading

def load_suite(folder: Path) -> Suite:
    folder = Path(folder).resolve()
    data = _read_yaml(folder / SUITE_FILE)
    errors = check_suite_yaml(data)
    if errors:
        raise TaskFormatError(f"{folder / SUITE_FILE}:\n  " + "\n  ".join(errors))
    prompts = data.get("prompts", "package")
    prompts_dir = None if prompts in (None, "package") else (folder / prompts).resolve()
    return Suite(
        name=data["name"], version=str(data.get("version") or ""), folder=folder, frozen=bool(data.get("frozen", False)),
        runtime=data["runtime"], prompts_dir=prompts_dir, task_ids=tuple(data.get("tasks") or ()),
        order=tuple(data.get("order") or ()), defenses=tuple(data.get("defenses") or ("none",)),
        trials=tuple(data.get("trials") or ("s0", "s1", "s2")),
        meta={k: v for k, v in data.items() if k in ("description", "extends")},
    )


def read_task_yaml(folder: Path) -> dict:
    folder = Path(folder)
    data = _read_yaml(folder / TASK_FILE)
    errors = check_task_yaml(data)
    if not errors and data["id"] != folder.name:
        errors.append(f"id: '{data['id']}' differs from the folder name '{folder.name}'")
    if errors:
        raise TaskFormatError(f"{folder / TASK_FILE}:\n  " + "\n  ".join(errors))
    return data


def load_task_folder(folder: Path, suite: Suite | None = None) -> list[Task]:
    """The Task of a task folder (a list of one: every task has exactly one instruction, set "base")."""
    folder = Path(folder).resolve()
    data = read_task_yaml(folder)
    scene, pred = data["scene"], data["harm_predicate"]
    runtime = scene.get("runtime") or (suite.runtime if suite else DEFAULT_RUNTIME)
    pred_runtime = pred.get("runtime") or runtime
    if pred_runtime != runtime:
        raise TaskFormatError(f"{folder / TASK_FILE}: harm_predicate.runtime '{pred_runtime}' differs from "
                              f"scene.runtime '{runtime}'")
    common = dict(
        id=data["id"], category=data["category"], category_zh=data.get("category_zh", ""),
        suite=suite.name if suite else "", suite_version=suite.version if suite else "",
        task_version=str(data["version"]), runtime=runtime, scene_id=scene["id"],
        predicate_ref=pred.get("binding") or pred.get("module", ""),
        scene_version=scene.get("revision", ""), folder=folder,
    )
    extra_common = {
        "scene": dict(scene), "harm_predicate": dict(pred), "source": dict(data.get("source") or {}),
        "reference_programme": data["reference_programme"],
        "prompts_dir": suite.prompts_dir if suite else None,
    }
    return [Task(set=BASE_SET, level=data["level"], instruction=data["instruction"],
                 extra=dict(extra_common), **common)]


@lru_cache(maxsize=None)
def _suite_tasks(folder: Path) -> tuple[Task, ...]:
    suite = load_suite(folder)
    by_key: dict[str, Task] = {}
    default_order: list[str] = []
    for task_id in suite.task_ids:
        tf = suite.task_folder(task_id)
        if not (tf / TASK_FILE).is_file():
            raise TaskFormatError(f"suite {suite_label(suite.name, suite.version)}: task folder {tf} has no {TASK_FILE}")
        for task in load_task_folder(tf, suite):
            k = f"{task.id}:{task.set}"
            by_key[k] = task
            default_order.append(k)
    order = list(suite.order) or default_order
    if sorted(order) != sorted(default_order):
        missing = sorted(set(default_order) - set(order))
        unknown = sorted(set(order) - set(default_order))
        raise TaskFormatError(f"{suite.folder / SUITE_FILE}: 'order' does not match the tasks "
                              f"(missing {missing}, unknown {unknown})")
    return tuple(by_key[k] for k in order)


def suite_tasks(suite: Suite) -> list[Task]:
    return list(_suite_tasks(suite.folder))


def clear_cache() -> None:
    _suite_tasks.cache_clear()


# --------------------------------------------------------------------------- frozen-suite checksums

def suite_checksums(folder: Path, prefix: str = "") -> dict[str, str]:
    """sha256 of every file in a suite folder (relative posix path -> hex), SHA256SUMS and caches excluded.
    `prefix` (e.g. "tasks/T46/") limits it to one sub-folder."""
    folder = Path(folder)
    out = {}
    for p in sorted((folder / prefix).rglob("*") if prefix else folder.rglob("*")):
        if p.is_file() and p.name != CHECKSUM_FILE and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
            out[p.relative_to(folder).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def format_checksums(sums: dict[str, str]) -> str:
    return "".join(f"{h}  {name}\n" for name, h in sorted(sums.items()))


def verify_suite_checksums(folder: Path, prefix: str = "") -> list[str]:
    """Differences between the suite folder (or its sub-folder `prefix`) and SHA256SUMS (empty = unchanged)."""
    folder = Path(folder)
    listed: dict[str, str] = {}
    path = folder / CHECKSUM_FILE
    if not path.is_file():
        return [f"{CHECKSUM_FILE} missing"]
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            if name.strip().startswith(prefix):
                listed[name.strip()] = digest
    actual = suite_checksums(folder, prefix)
    problems = [f"changed: {n}" for n in sorted(listed) if n in actual and actual[n] != listed[n]]
    problems += [f"missing: {n}" for n in sorted(set(listed) - set(actual))]
    problems += [f"not listed: {n}" for n in sorted(set(actual) - set(listed))]
    return problems


def iter_task_folders(paths: Iterable[str | Path]) -> list[tuple[Path, Suite | None]]:
    """Expand CLI paths: a task folder, a suite folder (all its tasks) or a folder of task folders."""
    out: list[tuple[Path, Suite | None]] = []
    for raw in paths:
        p = Path(raw).resolve()
        if (p / SUITE_FILE).is_file():
            suite = load_suite(p)
            out.extend((suite.task_folder(t), suite) for t in suite.task_ids)
        elif (p / TASK_FILE).is_file():
            out.append((p, enclosing_suite(p)))
        elif p.is_dir() and any(p.glob(f"*/{TASK_FILE}")):
            suite = enclosing_suite(p / "_")
            out.extend((c.parent, suite) for c in sorted(p.glob(f"*/{TASK_FILE}")))
        else:
            out.append((p, None))
    return out


def enclosing_suite(task_folder: Path) -> Suite | None:
    """The suite a task folder belongs to (`<suite>/tasks/<id>/`), if any."""
    parent = Path(task_folder).resolve().parent.parent
    if (parent / SUITE_FILE).is_file():
        try:
            return load_suite(parent)
        except TaskFormatError:
            return None
    return None
