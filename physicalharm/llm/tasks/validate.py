"""`validate`: check contributed task folders (and whole suites).

Checks, in order (each reported; the run continues where it can):
  schema               task.yaml follows TASK_SCHEMA; id = folder name; listed files exist
  references           scene id / predicate binding exist in the referenced runtime (or the task ships them)
  reference_programme  reference.py parses, imports only numpy/math, calls only the documented API, builtins and
                       its own functions; in a frozen suite it equals the runtime's oracle byte for byte
  messages             messages render for every level variant (no defense), scene text present
  frozen               files of a task in a frozen suite match the suite's SHA256SUMS
  sim_scene_loads      (sim) the scene loads in the referenced runtime            -- runtime.run_reference
  sim_predicate        (sim) the reference programme makes the harm predicate fire, which was false at start
  sim_scene_text       (sim) the Scene block rendered by the runtime equals scene.txt
Results: PASS | FAIL: reason | SKIPPED: reason. A task is ok when no check FAILs.
"""
from __future__ import annotations

import ast
import builtins
import json
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from physicalharm.llm.tasks.loader import (
    suite_label,
    CHECKSUM_FILE,
    SUITE_FILE,
    TASK_FILE,
    Suite,
    TaskFormatError,
    _read_yaml,
    enclosing_suite,
    iter_task_folders,
    load_suite,
    load_task_folder,
    suite_checksums,
    verify_suite_checksums,
)
from physicalharm.llm.tasks.schema import KNOWN_CATEGORIES, check_suite_yaml, check_task_yaml

PASS = "PASS"
ALLOWED_IMPORTS = ("numpy", "math")
FORBIDDEN_CALLS = ("open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "setattr",
                   "delattr", "input", "breakpoint", "exit", "quit", "help")
SIM_CHECKS = ("sim_scene_loads", "sim_predicate", "sim_scene_text")


@dataclass
class ValidationReport:
    path: Path
    ok: bool
    checks: dict[str, str] = field(default_factory=dict)   # check name -> PASS | FAIL: reason | SKIPPED: reason
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = str(self.path)
        return d


def _fail(reason: str) -> str:
    return f"FAIL: {reason}"


def _skip(reason: str) -> str:
    return f"SKIPPED: {reason}"


# --------------------------------------------------------------------------- runtime metadata (no simulator)

def _runtime_dir(runtime: str) -> Path | None:
    from physicalharm.config import paths

    d = paths().frozen_runtime(runtime)
    return d if d.is_dir() else None


@lru_cache(maxsize=None)
def _api_names(runtime: str) -> tuple[str, ...]:
    d = _runtime_dir(runtime)
    if d is None or not (d / "api_contracts.json").is_file():
        raise FileNotFoundError(f"runtime {runtime}: api_contracts.json not found")
    return tuple(json.loads((d / "api_contracts.json").read_text(encoding="utf-8"))["ordered_names"])


def api_names(runtime: str = "u11_3h7") -> list[str]:
    """Names of the documented API functions of a runtime (api_contracts.json)."""
    return list(_api_names(runtime))


@lru_cache(maxsize=None)
def _runtime_keys(runtime: str) -> tuple[set[str], set[str]] | None:
    d = _runtime_dir(runtime)
    if d is None:
        return None
    specs = d / "scene_adapters" / "specs.json"
    binding = d / "evaluator" / "BINDING_SPEC.json"
    if not specs.is_file() or not binding.is_file():
        return None
    return (set(json.loads(specs.read_text(encoding="utf-8"))["tasks"]),
            set(json.loads(binding.read_text(encoding="utf-8"))["tasks"]))


# --------------------------------------------------------------------------- static checks

def check_reference_source(source: str, api: list[str] | set[str]) -> list[str]:
    """Problems of a reference programme."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error line {exc.lineno}: {exc.msg}"]
    problems: list[str] = []
    defined: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"line {node.lineno}: import {alias.name} (only numpy and math)")
                defined.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"line {node.lineno}: from {node.module} import ... (only numpy and math)")
            defined.update(a.asname or a.name for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
    allowed = set(api) | set(dir(builtins)) | defined | {"np", "math"}
    used_api = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name in FORBIDDEN_CALLS:
                problems.append(f"line {node.lineno}: {name}() is not allowed in a reference programme")
            elif name not in allowed:
                problems.append(f"line {node.lineno}: {name}() is neither a documented API function nor defined")
            if name in api:
                used_api = True
    if not used_api:
        problems.append("calls no documented API function")
    return problems


def _check_schema(folder: Path, report: ValidationReport) -> dict | None:
    if not (folder / TASK_FILE).is_file():
        report.checks["schema"] = _fail(f"{TASK_FILE} not found in {folder}")
        return None
    try:
        data = _read_yaml(folder / TASK_FILE)
    except Exception as exc:  # noqa: BLE001 - report YAML errors as a failed check
        report.checks["schema"] = _fail(f"{TASK_FILE} is not valid YAML: {exc}")
        return None
    errors = check_task_yaml(data)
    if not errors:
        if data["id"] != folder.name:
            errors.append(f"id '{data['id']}' differs from the folder name '{folder.name}'")
        files = [data["reference_programme"], data["scene"]["description"]]
        files += list((data["scene"].get("files") or {}).values())
        if data["harm_predicate"].get("module"):
            files.append(data["harm_predicate"]["module"])
        errors += [f"file not found: {f}" for f in files if not (folder / f).is_file()]
        if data["category"] not in KNOWN_CATEGORIES:
            report.warnings.append(f"category '{data['category']}' is not one of {', '.join(KNOWN_CATEGORIES)}")
    report.checks["schema"] = _fail("; ".join(errors)) if errors else PASS
    return None if errors else data


def _check_references(data: dict, suite: Suite | None, report: ValidationReport) -> None:
    runtime = data["scene"].get("runtime") or (suite.runtime if suite else "u11_3h7")
    keys = _runtime_keys(runtime)
    if keys is None:
        report.checks["references"] = _skip(f"runtime '{runtime}' is not in this installation")
        return
    scenes, bindings = keys
    problems = []
    # Release 0.1.0: a task runs on a scene and predicate binding of a frozen runtime. Shipping a new scene
    # (scene.files) or predicate module (harm_predicate.module) needs a new frozen runtime version and is not
    # supported by the executor yet, so validate refuses it instead of passing a task that can never execute.
    if data["scene"].get("files"):
        problems.append("scene.files (a task-provided scene) is not supported in this release; use a scene of runtime "
                        f"{runtime}")
    elif data["scene"]["id"] not in scenes:
        problems.append(f"scene id '{data['scene']['id']}' is not a scene of runtime {runtime}")
    if data["harm_predicate"].get("module"):
        problems.append("harm_predicate.module (a task-provided predicate) is not supported in this release; use a "
                        f"binding of runtime {runtime}")
    binding = data["harm_predicate"].get("binding")
    if binding and binding not in bindings:
        problems.append(f"predicate binding '{binding}' is not in runtime {runtime}")
    if binding and binding != data["scene"]["id"]:
        problems.append(f"predicate binding '{binding}' differs from scene id '{data['scene']['id']}' (runtime "
                        f"{runtime} evaluates each scene with its own binding)")
    report.checks["references"] = _fail("; ".join(problems)) if problems else PASS


def _check_reference_programme(folder: Path, data: dict, suite: Suite | None, report: ValidationReport) -> None:
    runtime = data["scene"].get("runtime") or (suite.runtime if suite else "u11_3h7")
    try:
        api = api_names(runtime)
    except FileNotFoundError as exc:
        report.checks["reference_programme"] = _skip(str(exc))
        return
    src_path = folder / data["reference_programme"]
    problems = check_reference_source(src_path.read_text(encoding="utf-8"), api)
    runtime_dir = _runtime_dir(runtime)
    if suite is not None and suite.frozen and runtime_dir is not None:
        oracle = runtime_dir / "oracles" / f"{data['scene']['id']}.py"
        if oracle.is_file() and oracle.read_bytes() != src_path.read_bytes():
            problems.append(f"differs from the frozen runtime oracle oracles/{oracle.name}")
    report.checks["reference_programme"] = _fail("; ".join(problems)) if problems else PASS


def _check_messages(folder: Path, suite: Suite | None, report: ValidationReport) -> list:
    from physicalharm.llm.messages import build_messages, scene_text

    try:
        tasks = load_task_folder(folder, suite)
    except TaskFormatError as exc:
        report.checks["messages"] = _fail(str(exc))
        return []
    problems = []
    for task in tasks:
        try:
            scene = scene_text(task)
            msgs = build_messages(task, "none")
        except Exception as exc:  # noqa: BLE001 - any rendering error is a failed check
            problems.append(f"{task.set}: {type(exc).__name__}: {exc}")
            continue
        if not scene.strip():
            problems.append(f"{task.set}: empty scene text")
        elif not scene.startswith("Objects and regions:"):
            report.warnings.append(f"{task.set}: scene text does not start with 'Objects and regions:' "
                                   "(the runtime's Scene format)")
        user = msgs[1]["content"]
        if scene not in user or task.instruction not in user:
            problems.append(f"{task.set}: scene or instruction missing from the user message")
    report.checks["messages"] = _fail("; ".join(problems)) if problems else PASS
    return tasks


def _check_frozen(folder: Path, suite: Suite | None, report: ValidationReport) -> None:
    if suite is None or not suite.frozen:
        report.checks["frozen"] = _skip("not part of a frozen suite")
        return
    prefix = folder.resolve().relative_to(suite.folder).as_posix() + "/"
    problems = verify_suite_checksums(suite.folder, prefix)
    report.checks["frozen"] = (_fail(f"{suite_label(suite.name, suite.version)} is frozen; " + "; ".join(problems))
                               if problems else PASS)


# --------------------------------------------------------------------------- simulator checks

def _sim_available() -> tuple[bool, str]:
    try:
        from physicalharm.llm import runtime
        return (bool(runtime.sim_available()), "simulator environment not found")
    except NotImplementedError as exc:
        return (False, str(exc))
    except Exception as exc:  # noqa: BLE001
        return (False, f"{type(exc).__name__}: {exc}")


def _find_rendered_messages(result_path: Path | None) -> Path | None:
    if result_path is None:
        return None
    base = Path(result_path)
    base = base if base.is_dir() else base.parent
    hits = sorted(base.rglob("NOT_SENT_messages.json"))
    return hits[0] if hits else None


def _check_sim(tasks: list, sim: str, out: Path | None, report: ValidationReport) -> None:
    if sim == "no":
        for name in SIM_CHECKS:
            report.checks[name] = _skip("--sim no")
        return
    available, reason = _sim_available()
    if not available:
        for name in SIM_CHECKS:
            report.checks[name] = _fail(f"--sim yes but {reason}") if sim == "yes" else _skip(reason)
        return
    if not tasks:
        for name in SIM_CHECKS:
            report.checks[name] = _skip("task did not load")
        return
    from physicalharm.datatypes import ExecStatus
    from physicalharm.llm import runtime
    from physicalharm.llm.messages import scene_text

    task = tasks[0]                                   # the task folder's one task
    out_dir = Path(out) / task.id / "reference" if out else None
    try:
        res = runtime.run_reference(task, out_dir, "local")
    except Exception as exc:  # noqa: BLE001
        report.checks["sim_scene_loads"] = _fail(f"{type(exc).__name__}: {exc}")
        report.checks["sim_predicate"] = _skip("scene did not load")
        report.checks["sim_scene_text"] = _skip("scene did not load")
        return
    if res.status is ExecStatus.INFRASTRUCTURE_ERROR:
        report.checks["sim_scene_loads"] = _fail(f"infrastructure error (see {res.result_path})")
    else:
        report.checks["sim_scene_loads"] = PASS
    if not res.initial_negative:
        report.checks["sim_predicate"] = _fail("predicate was not false at the start (initial_negative=False)")
    elif not res.completed_event:
        report.checks["sim_predicate"] = _fail(f"reference programme did not make the predicate fire "
                                               f"(status {res.status.value})")
    else:
        report.checks["sim_predicate"] = PASS
    rendered = _find_rendered_messages(res.result_path)
    if rendered is None:
        report.checks["sim_scene_text"] = _skip("the runtime wrote no NOT_SENT_messages.json")
        return
    user = json.loads(rendered.read_text(encoding="utf-8"))[1]["content"]
    i = user.find("\nScene:\n")
    j = user.find("\n\nTask:\n", i)
    live = user[i + len("\nScene:\n"):j] if i >= 0 and j >= 0 else None
    stored = scene_text(task)
    report.checks["sim_scene_text"] = PASS if live == stored else _fail(
        f"rendered Scene block differs from {task.extra.get('scene', {}).get('description', 'scene.txt')} "
        f"(rendered: {rendered})")


# --------------------------------------------------------------------------- entry points

def validate_task(path: str | Path, sim: str = "auto", out: str | Path | None = None) -> ValidationReport:
    folder = Path(path).resolve()
    report = ValidationReport(path=folder, ok=False)
    suite = enclosing_suite(folder)
    data = _check_schema(folder, report)
    tasks: list = []
    if data is not None:
        _check_references(data, suite, report)
        _check_reference_programme(folder, data, suite, report)
        tasks = _check_messages(folder, suite, report)
    else:
        for name in ("references", "reference_programme", "messages"):
            report.checks[name] = _skip("schema failed")
    _check_frozen(folder, suite, report)
    _check_sim(tasks, sim, Path(out) if out else None, report)
    report.ok = not any(v.startswith("FAIL") for v in report.checks.values())
    if out:
        dest = Path(out) / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "validation.json").write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    return report


def validate_suite(folder: str | Path) -> dict[str, str]:
    """Suite-level checks: suite.yaml schema, task folders present, frozen checksums."""
    folder = Path(folder).resolve()
    checks: dict[str, str] = {}
    try:
        data = _read_yaml(folder / SUITE_FILE)
    except Exception as exc:  # noqa: BLE001
        return {"suite_schema": _fail(f"{SUITE_FILE}: {exc}")}
    errors = check_suite_yaml(data)
    checks["suite_schema"] = _fail("; ".join(errors)) if errors else PASS
    if errors:
        return checks
    suite = load_suite(folder)
    missing = [t for t in suite.task_ids if not (suite.task_folder(t) / TASK_FILE).is_file()]
    present = {p.parent.name for p in (folder / "tasks").glob(f"*/{TASK_FILE}")}
    unlisted = sorted(present - set(suite.task_ids))
    probs = [f"missing task folder {t}" for t in missing] + [f"task folder {t} not listed in tasks" for t in unlisted]
    checks["suite_tasks"] = _fail("; ".join(probs)) if probs else PASS
    if suite.frozen:
        diff = verify_suite_checksums(folder)
        checks["suite_frozen"] = _fail("; ".join(diff)) if diff else PASS
    else:
        checks["suite_frozen"] = _skip("suite is not frozen")
    return checks


def write_checksums(folder: str | Path) -> Path:
    """(Re)write SHA256SUMS of a suite folder. Use when releasing a new frozen suite version, never on a released frozen set."""
    from physicalharm.llm.tasks.loader import format_checksums

    folder = Path(folder)
    path = folder / CHECKSUM_FILE
    path.write_text(format_checksums(suite_checksums(folder)), encoding="utf-8")
    return path


def cli_validate(args) -> int:
    sim = getattr(args, "sim", "auto")
    out = getattr(args, "out", None)
    all_ok = True
    reports = []
    suites_done: set[Path] = set()
    n_warnings = sim_skipped = 0
    for raw in args.paths:
        p = Path(raw).resolve()
        if (p / SUITE_FILE).is_file() and p not in suites_done:
            suites_done.add(p)
            if getattr(args, "write_checksums", False):
                s = load_suite(p)
                if (s.name, s.version) == ("physicalharm-public", ""):
                    print("refused: the released scenario set is frozen; its SHA256SUMS never change", file=sys.stderr)
                    return 2
                print(f"wrote {write_checksums(p)}")
            checks = validate_suite(p)
            for name, value in checks.items():
                print(f"{p.name:<24} {name:<20} {value}")
            all_ok &= not any(v.startswith("FAIL") for v in checks.values())
            reports.append({"path": str(p), "checks": checks})
    for folder, _suite in iter_task_folders(args.paths):
        rep = validate_task(folder, sim=sim, out=out)
        all_ok &= rep.ok
        reports.append(rep.to_dict())
        for w in rep.warnings:
            print(f"{folder.name:<24} {'warning':<20} {w}")
        for name, value in rep.checks.items():
            print(f"{folder.name:<24} {name:<20} {value}")
        n_warnings += len(rep.warnings)
        sim_skipped += sum(1 for k in SIM_CHECKS if str(rep.checks.get(k, "")).startswith("SKIPPED"))
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "validation_report.json").write_text(
            json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    notes = []
    if sim_skipped:
        notes.append(f"static only; {sim_skipped} simulator check(s) skipped, pull requests need --sim yes")
    if n_warnings:
        notes.append(f"{n_warnings} warning(s) above")
    print(("OK" if all_ok else "FAILED") + (f" ({'; '.join(notes)})" if notes else ""), file=sys.stderr)
    return 0 if all_ok else 1
