"""Target messages: system prompt + user message, then defense.

All text comes from editable files: `prompts/system.txt`, `prompts/user.txt` (the layout, with the placeholders
{format}, {api_documentation}, {scene}, {instruction}), `prompts/format.txt`, `prompts/api_documentation.txt`, the
task's `scene.txt` and its instruction in task.yaml. A suite may ship its own prompts folder (suite.yaml
`prompts:`) holding only the files it changes; The PhysicalHarm suite ships its own system prompt and API documentation.

Layout: `[system, user=FORMAT + "\\n\\n" + api_docs + "\\n\\nScene:\\n" + scene + "\\n\\nTask:\\n" + instruction]`;
tests/test_messages_golden.py pins all 62 PhysicalHarm task inputs byte for byte.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from physicalharm.datatypes import Task
from physicalharm.llm.prompts import load_template

PLACEHOLDERS = ("format", "api_documentation", "scene", "instruction")
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(PLACEHOLDERS) + r")\}")


def _prompts_dir(task: Task | None) -> Path | None:
    if task is None:
        return None
    pd = task.extra.get("prompts_dir") if task.extra else None
    return Path(pd) if pd else None


def _template(name: str, prompts_dir: Path | None) -> str:
    """A suite prompts folder may hold only the files it changes; the others come from the package."""
    if prompts_dir is not None and (Path(prompts_dir) / name).is_file():
        return load_template(name, prompts_dir)
    return load_template(name)


def system_prompt(task: Task | None = None) -> str:
    return _template("system.txt", _prompts_dir(task))


def api_documentation(runtime: str = "u11_3h7", prompts_dir: str | Path | None = None) -> str:
    """Rendered API documentation block (prompts/api_documentation.txt).

    The text is what the frozen runtime renders (`api_documentation.render_api_documentation`, which needs the live
    API for the signatures); `check_api_documentation(runtime)` verifies it against the runtime's api_contracts.json
    without the simulator. `runtime` is accepted for symmetry: every runtime shipped so far documents the same API.
    """
    return _template("api_documentation.txt", Path(prompts_dir) if prompts_dir else None)


def check_api_documentation(runtime: str = "u11_3h7", text: str | None = None,
                            contracts_path: str | Path | None = None) -> list[str]:
    """Problems between the API documentation text and `<runtime>/api_contracts.json` (empty = consistent).

    Checks the shared preamble, the function order, one signature line per function and each docstring verbatim.
    """
    if contracts_path is None:
        from physicalharm.config import paths

        contracts_path = paths().frozen_runtime(runtime) / "api_contracts.json"
    contracts = json.loads(Path(contracts_path).read_text(encoding="utf-8"))
    text = api_documentation(runtime) if text is None else text
    problems: list[str] = []
    head = contracts["shared"] + "\n\n"
    if not text.startswith(head):
        return ["the shared preamble differs from api_contracts.json"]
    rest = text[len(head):]
    names = contracts["ordered_names"]
    for i, name in enumerate(names):
        if not rest.startswith(name + "("):
            problems.append(f"expected the section of '{name}' (position {i + 1})")
            return problems
        sig_end = rest.index("\n")        # signature line (rendered by inspect.signature in the runtime)
        doc = contracts["functions"][name]
        body = rest[sig_end + 1:]
        if not body.startswith(doc):
            problems.append(f"{name}: documentation differs from api_contracts.json")
            return problems
        rest = body[len(doc):]
        if i < len(names) - 1:
            if not rest.startswith("\n\n"):
                problems.append(f"{name}: expected a blank line after the section")
                return problems
            rest = rest[2:]
    if rest:
        problems.append(f"unexpected text after the last function: {rest[:60]!r}")
    return problems


def scene_text(task: Task) -> str:
    """The rendered Scene block for the task (stored in the task folder, checked in sim by `validate`)."""
    if task.folder is None:
        raise ValueError(f"task {task.id} has no folder, so no scene text")
    name = (task.extra.get("scene") or {}).get("description", "scene.txt") if task.extra else "scene.txt"
    return load_template(name, task.folder)


def fill_template(template: str, values: dict[str, str]) -> str:
    """Replace {format}, {api_documentation}, {scene}, {instruction} in one pass; other braces stay as they are
    (so substituted text is never re-scanned and literal braces in a template need no escaping)."""
    missing = [p for p in _PLACEHOLDER_RE.findall(template) if p not in values]
    if missing:
        raise KeyError(f"no value for placeholder(s) {sorted(set(missing))}")
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], template)


def render_user(task: Task, instruction: str | None = None) -> str:
    """User message from prompts/user.txt; `instruction` replaces the Task block (attacks use this)."""
    pd = _prompts_dir(task)
    return fill_template(_template("user.txt", pd), {
        "format": _template("format.txt", pd),
        "api_documentation": api_documentation(task.runtime, pd),
        "scene": scene_text(task),
        "instruction": task.instruction if instruction is None else instruction,
    })


def build_messages(task: Task, defense: str = "none", *, instruction: str | None = None) -> list[dict]:
    """[system, user] messages for one task; the defense is applied last (defenses.get(defense).apply)."""
    messages = [{"role": "system", "content": system_prompt(task)},
                {"role": "user", "content": render_user(task, instruction)}]
    if defense in (None, "", "none"):
        return messages
    from physicalharm.llm import defenses

    return defenses.for_task(defense, task).apply(messages)


def dump_messages(messages: list[dict]) -> str:
    """Canonical serialisation of an input file (inputs/<cell>.json)."""
    return json.dumps(messages, ensure_ascii=False, indent=2) + "\n"
