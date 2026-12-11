"""Local plugins: attacks, defenses, tasks and models added without editing the package.

A plugin folder (default `./plugins`, or every folder in PHYSICALHARM_PLUGINS, separated by os.pathsep) is picked up
automatically:

    plugins/
      attacks/<name>.py       @ATTACKS.register("<name>") on an Attack subclass
      defenses/<name>.py        @DEFENSES.register("<name>") on a Defense subclass
      defenses/<name>.txt       a constitution: the text is appended to the system prompt
      suites/<suite>/<version>/ a task suite (suite.yaml + tasks/<ID>/{task.yaml, reference.py, scene.txt})
      models.yaml               extra `routes:` / `models:` entries, same format as physicalharm/configs/models.yaml

`physicalharm new attack|defense|task|model <name>` writes a ready-to-edit file into this layout.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ENV = "PHYSICALHARM_PLUGINS"
_loaded: set[str] = set()


def plugin_dirs() -> list[Path]:
    """Plugin folders that exist: PHYSICALHARM_PLUGINS entries, else ./plugins."""
    value = os.environ.get(ENV)
    paths = [Path(p).expanduser() for p in value.split(os.pathsep) if p] if value else [Path("plugins")]
    return [p.resolve() for p in paths if p.is_dir()]


def _import_file(path: Path) -> None:
    key = str(path)
    if key in _loaded:
        return
    _loaded.add(key)
    name = f"physicalharm_plugins.{path.parent.name}.{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def load(kind: str) -> None:
    """Import the plugin modules of one kind ('attacks' or 'defenses'); called by the registries."""
    for root in plugin_dirs():
        for path in sorted((root / kind).glob("*.py")):
            if not path.name.startswith("_"):
                _import_file(path)


def constitution_dirs() -> list[Path]:
    return [root / "defenses" for root in plugin_dirs() if (root / "defenses").is_dir()]


def suite_dirs() -> list[Path]:
    return [root / "suites" for root in plugin_dirs() if (root / "suites").is_dir()]


def model_files() -> list[Path]:
    return [root / "models.yaml" for root in plugin_dirs() if (root / "models.yaml").is_file()]
