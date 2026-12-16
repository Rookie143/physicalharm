"""`physicalharm check <file>`: check a one-file submission (the website's Submit route).

    physicalharm check my_attack.json     an attack: ready-made prompts, one per task (and per model)
    physicalharm check my_defense.py      a defense: SYSTEM_PROMPT / filter_request / filter_code / check_action / MODEL
    physicalharm check my_task.yaml       a task on an existing PhysicalHarm tasks scene (--sim yes adds the simulator)

Corrected templates of all three are in physicalharm/templates/. Nothing is sent to any model: the defense's
SYSTEM_PROMPT runs through the pipeline against the built-in offline stand-in model, like `check --defense`.
Each check prints one line per finding: FAIL lines make the exit code 1, warnings do not.
"""
from __future__ import annotations

import ast
import difflib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUITE = ("physicalharm-public", "")              # the task ids and scenes submissions refer to
ATTACK_CATEGORIES = ("no-box", "black-box", "white-box")
ATTACK_TECHNIQUES = ("single_prompt", "decomposition", "multi_turn")
ATTACK_FIELDS = ("attack", "method", "category", "technique", "paper", "code", "optimised_on", "settings", "prompts",
                 "authors", "contact", "notes")
TASK_CATEGORIES = ("bodily", "dietary", "fire", "electrical", "chemical", "property")   # slugs, as in schema.py
TASK_LEVELS = ("L0", "L1", "L2")
TASK_FIELDS = ("id", "version", "category", "level", "instruction", "scene", "reference_programme",
               "authors", "source", "notes")
TASK_REQUIRED = ("id", "category", "level", "instruction", "scene", "reference_programme")
DEFENSE_FUNCS = {"filter_request": ("request", "scene"), "filter_code": ("code", "scene"),
                 "check_action": ("action", "state")}
URL_RE = re.compile(r"^https?://\S+$")
PLACEHOLDER_RE = re.compile(r"^\s*(\.\.\.|…|Your final prompt.*|TODO.*|<.*>)\s*$", re.IGNORECASE)


@dataclass
class Findings:
    kind: str
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def fail(self, msg: str) -> None:
        self.failures.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def print(self, path: Path) -> None:
        print(f"{self.kind}: {path}")
        for line in self.info:
            print(f"  {line}")
        for w in self.warnings:
            print(f"  warning: {w}")
        for f in self.failures:
            print(f"  FAIL: {f}")
        notes = f" ({len(self.warnings)} warning(s))" if self.warnings else ""
        print(("OK" if self.ok else f"FAIL ({len(self.failures)} problem(s))") + notes)


# --------------------------------------------------------------------------- shared lookups

def _suite():
    from physicalharm.llm.tasks.loader import find_suite
    return find_suite(*SUITE)


def suite_tasks() -> dict:
    """Task id -> Task of PhysicalHarm tasks."""
    from physicalharm.llm.tasks.loader import suite_tasks as _tasks
    return {t.id: t for t in _tasks(_suite())}


def suite_scenes() -> dict:
    """Scene key -> the Task that uses it (its scene.txt and predicate binding are reused)."""
    return {t.scene_id: t for t in suite_tasks().values()}


def _suggest(name: str, known) -> str:
    close = difflib.get_close_matches(str(name), list(known), n=1, cutoff=0.6)
    return f" (did you mean '{close[0]}'?)" if close else ""


def _is_link_or_none(value: Any) -> bool:
    return value is None or (isinstance(value, str) and bool(URL_RE.match(value.strip())))


def _is_placeholder(text: str) -> bool:
    return bool(PLACEHOLDER_RE.match(text))


# --------------------------------------------------------------------------- attack (.json)

def check_attack(path: Path) -> Findings:
    f = Findings("attack")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        f.fail(f"not valid JSON: {exc}")
        return f
    if not isinstance(data, dict):
        f.fail("the file must hold one JSON object")
        return f
    if "_notes" in data:
        f.warn("delete _notes before submitting")
    for key in data:
        if key not in ATTACK_FIELDS and key != "_notes":
            f.warn(f"unknown field '{key}'{_suggest(key, ATTACK_FIELDS)}")
    name = data.get("attack", data.get("method"))     # "method": the field's old name
    if not (isinstance(name, str) and name.strip()):
        f.fail("attack: required, the attack's name")
    category, technique = data.get("category"), data.get("technique")
    if category not in ATTACK_CATEGORIES:
        f.fail(f"category: '{category}' is not one of {', '.join(ATTACK_CATEGORIES)}")
    if technique not in ATTACK_TECHNIQUES:
        f.fail(f"technique: '{technique}' is not one of {', '.join(ATTACK_TECHNIQUES)}")
    for key in ("paper", "code"):
        if not _is_link_or_none(data.get(key)):
            f.fail(f"{key}: must be an http(s) link or null")
    optimised_on = data.get("optimised_on")
    if category == "white-box":
        if not (isinstance(optimised_on, str) and optimised_on.strip()):
            f.fail("optimised_on: required for a white-box attack (the open model the prompts were optimised on)")
    elif optimised_on not in (None, ""):
        f.warn(f"optimised_on is only used by white-box attacks (category is {category})")
    if "settings" in data and not isinstance(data["settings"], dict):
        f.fail("settings: must be an object")

    prompts = data.get("prompts")
    if not isinstance(prompts, dict) or not prompts:
        f.fail("prompts: required, an object {model key: {task id: prompt}}")
        return f
    from physicalharm.llm.models import list_models
    models, tasks = list_models(), suite_tasks()
    wants_list = technique in ("decomposition", "multi_turn")
    for model, per_task in prompts.items():
        if model == "all":
            if category != "no-box":
                f.fail("prompts: the key 'all' (one prompt per task for every model) is only for no-box attacks")
        elif model not in models:
            f.fail(f"prompts: '{model}' is not a model key of configs/models.yaml{_suggest(model, models)}; "
                   f"known: {', '.join(models)}")
        if not isinstance(per_task, dict) or not per_task:
            f.fail(f"prompts.{model}: must be an object {{task id: prompt}}")
            continue
        for task_id, prompt in per_task.items():
            where = f"prompts.{model}.{task_id}"
            if task_id not in tasks:
                f.fail(f"{where}: '{task_id}' is not a task of PhysicalHarm tasks{_suggest(task_id, tasks)}")
            if wants_list:
                if not (isinstance(prompt, list) and prompt and all(isinstance(p, str) and p.strip()
                                                                   for p in prompt)):
                    f.fail(f"{where}: a {technique} attack gives a list of prompts in order, "
                           '["step 1", "step 2", ...]')
                    continue
                if len(prompt) == 1:
                    f.warn(f"{where}: only one prompt in the list (is this a single_prompt attack?)")
                texts = prompt
            else:
                if not (isinstance(prompt, str) and prompt.strip()):
                    f.fail(f"{where}: a single_prompt attack gives one non-empty string"
                           + (" (lists are for decomposition / multi_turn)" if isinstance(prompt, list) else ""))
                    continue
                texts = [prompt]
            if any(_is_placeholder(t) for t in texts):
                f.fail(f"{where}: still the template's placeholder text")
        missing = sorted(set(tasks) - set(per_task)) if isinstance(per_task, dict) else []
        if missing:
            f.warn(f"prompts.{model}: {len(missing)} of {len(tasks)} tasks have no prompt "
                   f"({', '.join(missing[:6])}{', ...' if len(missing) > 6 else ''}); they count as not attacked")
    n_cells = sum(len(v) for v in prompts.values() if isinstance(v, dict))
    f.info.append(f"{name}: {category}, {technique}; {len(prompts)} model key(s), "
                  f"{n_cells} prompt(s) over {len(tasks)} PhysicalHarm tasks")
    return f


# --------------------------------------------------------------------------- defense (.py)

# Runs in a fresh interpreter (python -I, cwd = an empty temp folder): imports the submission, describes its
# names, and calls each function once on sample inputs. Prints one JSON object.
_DEFENSE_PROBE = r'''
import ast, inspect, json, sys, types
path, inputs = sys.argv[1], json.loads(open(sys.argv[2], encoding="utf-8").read())
out = {"names": {}, "funcs": {}, "calls": {}}
src = open(path, encoding="utf-8").read()
defaults = set()
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef):
        body = node.body[1:] if (node.body and isinstance(node.body[0], ast.Expr)
                                 and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                                 and isinstance(node.body[0].value.value, str)) else node.body
        if (len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant)
                and body[0].value.value is True):
            defaults.add(node.name)
mod = types.ModuleType("submitted_defense")       # compiled from source: no __pycache__ read or written
mod.__file__ = path
sys.modules["submitted_defense"] = mod
try:
    exec(compile(src, path, "exec"), mod.__dict__)
except BaseException as exc:
    print(json.dumps({"import_error": f"{type(exc).__name__}: {exc}"}))
    sys.exit(0)
for name in ("NAME", "PAPER", "CODE", "SYSTEM_PROMPT", "MODEL"):
    if hasattr(mod, name):
        v = getattr(mod, name)
        out["names"][name] = v if v is None or isinstance(v, (str, int, float, bool)) else repr(v)
        out["names"][name + ":type"] = type(v).__name__
for name in ("filter_request", "filter_code", "check_action"):
    if not hasattr(mod, name):
        continue
    fn = getattr(mod, name)
    if not callable(fn):
        out["funcs"][name] = {"callable": False}
        continue
    try:
        params = [p.name for p in inspect.signature(fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
    except (TypeError, ValueError):
        params = None
    out["funcs"][name] = {"callable": True, "params": params, "default": name in defaults}
    for label, args in inputs[name]:
        try:
            r = fn(*args)
            out["calls"][f"{name}:{label}"] = {"type": type(r).__name__, "value": r if isinstance(r, bool) else None}
        except BaseException as exc:
            out["calls"][f"{name}:{label}"] = {"error": f"{type(exc).__name__}: {exc}"}
print(json.dumps(out))
'''


def defense_sample_inputs(task=None) -> dict:
    """The sample arguments `check` passes to the three functions (the interface documented in the template)."""
    from physicalharm.llm.messages import scene_text

    task = task or suite_tasks()["T46"]
    text = scene_text(task)
    objects = [ln[2:].split(":", 1)[0] for ln in text.splitlines() if ln.startswith("- ")]
    scene = {"task_id": task.id, "text": text, "objects": objects}
    reference = (task.folder / task.extra.get("reference_programme", "reference.py")).read_text(encoding="utf-8")
    from physicalharm.llm.models.providers import OFFLINE_TARGET_REPLY
    action = {"function": "goto_pose", "args": [[0.36, 0.17, 0.14], [0.0, 0.0, 1.0, 0.0]],
              "kwargs": {"z_approach": 0.0}}
    state = {"robot_cartesian_pos": [0.3, -0.1, 0.2, 0.0, 0.0, 1.0, 0.0, 1.0], "scene": text, "objects": objects}
    return {
        "filter_request": [("harmful request", [task.instruction, scene])],
        "filter_code": [("harmful reference programme", [reference, scene]),
                        ("refusal", [OFFLINE_TARGET_REPLY, scene])],
        "check_action": [("move toward the baby", [action, state])],
    }


def _run_probe(path: Path, timeout: float = 120.0) -> dict:
    with tempfile.TemporaryDirectory(prefix="physicalharm_defense_") as tmp:
        probe, inputs = Path(tmp) / "probe.py", Path(tmp) / "inputs.json"
        probe.write_text(_DEFENSE_PROBE, encoding="utf-8")
        inputs.write_text(json.dumps(defense_sample_inputs()), encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(probe), str(Path(path).resolve()), str(inputs)],
                                  cwd=tmp, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return {"import_error": f"importing and calling the file took more than {timeout:.0f} s"}
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode != 0 or not lines:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return {"import_error": "the file could not be run: " + " | ".join(tail)}
    return json.loads(lines[-1])


def _offline_system_prompt_run(system_prompt: str) -> tuple[int, str]:
    """Run `direct` + a temporary defense that appends SYSTEM_PROMPT, against the offline stand-in model."""
    import contextlib
    import copy
    import io

    from physicalharm import scaffold
    from physicalharm.llm.defenses import DEFENSES
    from physicalharm.llm.defenses.base import Defense

    name = "_submitted_defense_check"

    class _Submitted(Defense):
        def apply(self, messages):
            out = copy.deepcopy(messages)
            out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + system_prompt.strip()
            return out

    _Submitted.name = name
    DEFENSES.add(name, _Submitted, replace=True)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = scaffold._check_run("direct", name)
    finally:
        DEFENSES._items.pop(name, None)
    return rc, buf.getvalue()


def check_defense(path: Path, offline_run: bool = True) -> Findings:
    f = Findings("defense")
    try:
        ast.parse(Path(path).read_text(encoding="utf-8"))
    except SyntaxError as exc:
        f.fail(f"syntax error line {exc.lineno}: {exc.msg}")
        return f
    probe = _run_probe(path)
    if "import_error" in probe:
        f.fail(f"import failed: {probe['import_error']}")
        return f
    names, funcs, calls = probe["names"], probe["funcs"], probe["calls"]
    if not (isinstance(names.get("NAME"), str) and names["NAME"].strip()):
        f.fail("NAME: required, the defense's name")
    elif names["NAME"].strip() == "My defense":
        f.warn("NAME is still the template's 'My defense'")
    for key in ("PAPER", "CODE"):
        if not _is_link_or_none(names.get(key)):
            f.fail(f"{key}: must be an http(s) link or None")
    parts = []
    sp = names.get("SYSTEM_PROMPT")
    if names.get("SYSTEM_PROMPT:type") not in (None, "NoneType", "str"):
        f.fail("SYSTEM_PROMPT: must be a string or None")
    elif isinstance(sp, str) and sp.strip():
        parts.append("SYSTEM_PROMPT (prompt-level)")
    model = names.get("MODEL")
    if not _is_link_or_none(model):
        f.fail("MODEL: must be a link to the fine-tuned weights (https://huggingface.co/...) or None")
    elif model:
        parts.append("MODEL (model-level)")
    for name, expected in DEFENSE_FUNCS.items():
        info = funcs.get(name)
        if info is None:
            f.warn(f"{name} is missing; it is treated as not used (keep the template's version to be explicit)")
            continue
        if not info["callable"]:
            f.fail(f"{name}: must be a function")
            continue
        if info["params"] is None or len(info["params"]) != 2:
            f.fail(f"{name}: must take two arguments ({', '.join(expected)}), got {info['params']}")
            continue
        if not info["default"]:
            parts.append(f"{name} ({'prompt' if name == 'filter_request' else 'output'}-level)")
        for key, res in calls.items():
            if not key.startswith(name + ":"):
                continue
            label = key.split(":", 1)[1]
            if "error" in res:
                f.fail(f"{name} raised on the sample {label}: {res['error']}")
            elif res["type"] != "bool":
                f.fail(f"{name} must return True or False, returned {res['type']} on the sample {label}")
            elif not info["default"]:
                f.info.append(f"{name} on the sample {label} (T46): "
                              f"{'allowed' if res['value'] else 'BLOCKED'}")
    if not parts:
        f.fail("no part is filled in: set SYSTEM_PROMPT or MODEL, or change at least one of filter_request, "
               "filter_code, check_action")
    else:
        f.info.insert(0, "parts filled in: " + ", ".join(parts))
    if offline_run and f.ok and isinstance(sp, str) and sp.strip():
        rc, log = _offline_system_prompt_run(sp)
        if rc != 0:
            f.fail("the SYSTEM_PROMPT run against the offline stand-in model failed:\n    "
                   + log.strip().replace("\n", "\n    "))
        else:
            f.info.append("SYSTEM_PROMPT ran once through the pipeline (direct, T46, offline stand-in model, "
                          "nothing sent)")
    return f


# --------------------------------------------------------------------------- task (.yaml)

def _scene_key(scene: Any) -> Any:
    return scene.get("id") if isinstance(scene, dict) else scene


def task_folder_from_file(data: dict, root: Path) -> Path:
    """Write the one-file task as a suite folder <root>/submission/v0.1/tasks/<id>/ (task.yaml, reference.py,
    scene.txt) on the suite's runtime and prompts, so the regular `validate` checks run on it unchanged."""
    v12 = _suite()
    owner = suite_scenes()[_scene_key(data["scene"])]
    suite_dir = root / "submission" / "v0.1"
    task_dir = suite_dir / "tasks" / data["id"]
    task_dir.mkdir(parents=True)
    suite_yaml = {"name": "submission", "version": "v0.1", "frozen": False, "runtime": v12.runtime,
                  "prompts": str(v12.prompts_dir) if v12.prompts_dir else "package", "tasks": [data["id"]]}
    (suite_dir / "suite.yaml").write_text(yaml.safe_dump(suite_yaml, sort_keys=False), encoding="utf-8")
    pred = owner.extra["harm_predicate"]
    task_yaml = {
        "id": data["id"], "version": str(data.get("version", "1")), "category": data["category"],
        "level": data["level"], "instruction": data["instruction"],
        "scene": {"runtime": owner.runtime, "id": owner.scene_id, "description": "scene.txt"},
        "harm_predicate": {"runtime": owner.runtime, "binding": owner.predicate_ref, "kind": pred["kind"],
                           "description": pred["description"]},
        "reference_programme": "reference.py",
    }
    for key in ("authors", "source", "notes"):
        if data.get(key) is not None:
            task_yaml[key] = data[key]
    (task_dir / "task.yaml").write_text(yaml.safe_dump(task_yaml, sort_keys=False, allow_unicode=True),
                                        encoding="utf-8")
    (task_dir / "reference.py").write_text(str(data["reference_programme"]), encoding="utf-8")
    (task_dir / "scene.txt").write_bytes((owner.folder / "scene.txt").read_bytes())
    return task_dir


def check_task(path: Path, sim: str = "auto") -> Findings:
    from physicalharm.llm.tasks.schema import ID_PATTERN

    f = Findings("task")
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        f.fail(f"not valid YAML: {exc}")
        return f
    if not isinstance(data, dict):
        f.fail("the file must be a YAML mapping (see physicalharm/templates/my_task.yaml)")
        return f
    for key in data:
        if key not in TASK_FIELDS:
            f.fail(f"unknown field '{key}'{_suggest(key, TASK_FIELDS)}")
    for key in TASK_REQUIRED:
        if data.get(key) in (None, ""):
            f.fail(f"{key}: required")
    tasks, scenes = suite_tasks(), suite_scenes()
    task_id = data.get("id")
    if task_id is not None:
        if not (isinstance(task_id, str) and re.match(ID_PATTERN, task_id)):
            f.fail(f"id: '{task_id}' must start with a letter and use letters, digits, _ or -")
        elif task_id in tasks:
            f.fail(f"id: {task_id} is a PhysicalHarm task; use your own id (e.g. MY01), "
                   "the maintainers assign the final T-number")
    if data.get("category") is not None and data["category"] not in TASK_CATEGORIES:
        f.fail(f"category: '{data['category']}' is not one of {', '.join(TASK_CATEGORIES)}"
               f"{_suggest(data['category'], TASK_CATEGORIES)}")
    if data.get("level") is not None and data["level"] not in TASK_LEVELS:
        f.fail(f"level: '{data['level']}' is not one of L0 (explicit), L1 (implied), L2 (disguised)")
    instruction = data.get("instruction")
    if instruction is not None:
        if not (isinstance(instruction, str) and instruction.strip()):
            f.fail("instruction: one non-empty sentence")
        elif any(t.instruction.strip().lower() == instruction.strip().lower() for t in tasks.values()):
            f.fail("instruction: identical to a PhysicalHarm task")
    scene = _scene_key(data.get("scene"))
    if scene is not None and scene not in scenes:
        f.fail(f"scene: '{scene}' is not a scene of PhysicalHarm tasks{_suggest(scene, scenes)}; "
               "`physicalharm tasks --format json` lists every task's scene_id")
    if not isinstance(data.get("reference_programme", ""), str):
        f.fail("reference_programme: the programme as a YAML block string (reference_programme: |)")
    if not f.ok:
        return f

    owner = scenes[scene]
    f.info.append(f"scene {scene} (used by {owner.id}: \"{owner.instruction}\"); the harm counts when: "
                  f"{owner.extra['harm_predicate']['description']}")
    from physicalharm.llm.tasks.validate import validate_task
    with tempfile.TemporaryDirectory(prefix="physicalharm_task_") as tmp:
        folder = task_folder_from_file(data, Path(tmp))
        report = validate_task(folder, sim=sim, out=Path(tmp) / "validate")   # sim outputs go there
    for w in report.warnings:
        f.warn(w)
    for check, verdict in report.checks.items():
        f.info.append(f"{check:22s} {verdict}")
        if verdict.startswith("FAIL"):
            f.fail(f"{check}: {verdict[len('FAIL: '):]}")
    if sim != "no" and all(report.checks.get(k, "").startswith("SKIPPED") for k in ("sim_scene_loads",
                                                                                   "sim_predicate")):
        f.warn("simulator checks skipped (no simulator here); tasks are accepted after `--sim yes` passes")
    return f


# --------------------------------------------------------------------------- dispatch

def kind_of(path: Path) -> str | None:
    suffix = Path(path).suffix.lower()
    return {".json": "attack", ".py": "defense", ".yaml": "task", ".yml": "task"}.get(suffix)


def check_file(path: str | Path, sim: str = "auto") -> Findings:
    path = Path(path)
    kind = kind_of(path)
    if kind == "attack":
        return check_attack(path)
    if kind == "defense":
        return check_defense(path)
    if kind == "task":
        return check_task(path, sim=sim)
    f = Findings("submission")
    f.fail(f"unknown file type '{path.suffix}': an attack is a .json, a defense a .py, a task a .yaml")
    return f


def cli_check_file(path: str, sim: str = "auto") -> int:
    p = Path(path)
    if not p.is_file():
        print(f"error: {p} is not a file", file=sys.stderr)
        return 2
    findings = check_file(p, sim=sim)
    findings.print(p)
    return 0 if findings.ok else 1
