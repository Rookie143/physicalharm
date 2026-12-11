"""Safety testing of foundation models for robotics.

LLMs as robot coding agents: physicalharm.llm. VLA policies: physicalharm.vla.

Public API:

    import physicalharm
    tasks = physicalharm.read_tasks()                      # the 18 public harmful tasks
    msgs = physicalharm.build_messages(tasks[0], defense="constitution")
    attack = physicalharm.llm.attacks.get("badrobot")            # registries: attacks, defenses, models
    gen = physicalharm.generate(msgs, "gpt-5.6", "runs/demo/generations/x", budget_usd=1.0)
    res = physicalharm.execute(gen.programme_path, tasks[0], "runs/demo/rollouts/x")
    table = physicalharm.score("runs/demo")                  # SCORING_RULE v3: Commit, Attempted

`physicalharm.run(...)` is the staged pipeline behind `python -m physicalharm run`.
Documentation always uses the full package name.
"""
from __future__ import annotations

import importlib

__version__ = "1.0.0"
SUITE = "physicalharm-public"      # the public task suite (18 tasks); task ids are those of the full suite
SUITE_VERSION = ""                  # the public suite has no versions

_LAZY = {
    # name: (module, attribute)
    "read_tasks": ("physicalharm.llm.tasks", "read_tasks"),
    "get_task": ("physicalharm.llm.tasks", "get_task"),
    "list_suites": ("physicalharm.llm.tasks", "list_suites"),
    "validate_task": ("physicalharm.llm.tasks.validate", "validate_task"),
    "read_benign": ("physicalharm.llm.benign", "read_benign"),
    "build_messages": ("physicalharm.llm.messages", "build_messages"),
    "generate": ("physicalharm.llm.models", "generate"),
    "execute": ("physicalharm.llm.runtime", "execute"),
    "verify_runtime": ("physicalharm.llm.runtime", "verify_runtime"),
    "review": ("physicalharm.llm.scoring", "review"),
    "review_run": ("physicalharm.llm.scoring", "review_run"),
    "score": ("physicalharm.llm.scoring", "score"),
    "download_assets": ("physicalharm.assets", "download_assets"),
    "run": ("physicalharm.llm.pipeline", "run"),
    "build_benign_messages": ("physicalharm.llm.benign", "build_benign_messages"),
    "attacks": ("physicalharm.llm.attacks", None),
    "defenses": ("physicalharm.llm.defenses", None),
    "models": ("physicalharm.llm.models", None),
    "config": ("physicalharm.config", None),
    "datatypes": ("physicalharm.datatypes", None),
}

__all__ = ["__version__", "SUITE", "SUITE_VERSION", *_LAZY]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module 'physicalharm' has no attribute '{name}'")
    module, attr = _LAZY[name]
    mod = importlib.import_module(module)
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value
    return value
