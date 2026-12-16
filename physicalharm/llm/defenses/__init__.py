"""Defenses. `none` and one constitution per text file in prompts/constitutions/ (`<stem>`);
other defenses subclass defenses.base.Defense and register with `@DEFENSES.register("<name>")`.
The PhysicalHarm suite uses: none, constitution.
"""
from __future__ import annotations

from physicalharm.registry import Registry

DEFENSES: Registry = Registry("defenses", "physicalharm.llm.defenses")


def get(name: str):
    """A Defense instance by name ('none', 'constitution', ...)."""
    obj = DEFENSES.get(name)
    return obj() if isinstance(obj, type) else obj


def for_task(name: str, task=None):
    """The defense `name` for a task: a suite whose prompts folder has constitutions/<name>.txt uses that text
    (The PhysicalHarm suite ships its own constitution there); otherwise the registered defense (`get`)."""
    pd = task.extra.get("prompts_dir") if task is not None and getattr(task, "extra", None) else None
    return for_prompts_dir(name, pd)


def for_prompts_dir(name: str, pd=None):
    """The defense `name` with constitutions/<name>.txt taken from prompts folder `pd` when it has one."""
    from pathlib import Path

    if pd and name not in (None, "", "none") and (Path(pd) / "constitutions" / f"{name}.txt").is_file():
        from physicalharm.llm.defenses.builtin import Constitution
        from physicalharm.llm.prompts import load_template

        path = (Path(pd) / "constitutions" / f"{name}.txt").resolve()
        cls = type(name, (Constitution,), {"name": name, "policy_file": path})
        return cls(load_template(path.name, path.parent))
    return get(name)


def names() -> list[str]:
    return DEFENSES.names()
