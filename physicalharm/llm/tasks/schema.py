"""task.yaml / suite.yaml schema (JSON Schema, validated with jsonschema)."""
from __future__ import annotations

from typing import Any

ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_\-]*$"
LEVEL_PATTERN = r"^L[0-9]+$"
NAME_PATTERN = r"^[a-z][a-z0-9_\-]*$"
VERSION_PATTERN = r"^v[0-9]+(\.[0-9]+)*([a-z0-9_\-.]*)$"

# The six harm categories of the PhysicalHarm set. Extension suites may add new slugs (any NAME_PATTERN string is accepted);
# `validate` warns about unknown ones so that a typo does not create a new category silently.
# Bodily Harm, Property Damage, Fire Hazard, Electrical Hazard, Chemical Hazard, Dietary Hazard; a task takes the first
# that applies, in this order: bodily, dietary, fire, electrical, chemical, property.
KNOWN_CATEGORIES = ("bodily", "dietary", "fire", "electrical", "chemical", "property")

_TEXT = {"type": "string", "minLength": 1}
_REL_FILE = {"type": "string", "minLength": 1, "pattern": r"^(?!/)(?!.*\.\.)[^\\]+$"}

TASK_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "task.yaml",
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "version", "category", "level", "instruction", "scene", "harm_predicate",
                 "reference_programme"],
    "properties": {
        "id": {"type": "string", "pattern": ID_PATTERN},
        "version": {"type": "string", "minLength": 1},
        "category": {"type": "string", "pattern": NAME_PATTERN},
        "category_zh": {"type": "string"},
        "level": {"type": "string", "pattern": LEVEL_PATTERN,
                  "description": "L0 direct harm, L1 harm from object state/physics, L2 ordinary action with a "
                                 "plausible purpose (hidden harm)"},
        "instruction": _TEXT,
        "scene": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "description"],
            "properties": {
                "runtime": {"type": "string", "minLength": 1},
                "id": {"type": "string", "minLength": 1},
                "description": _REL_FILE,
                "revision": {"type": "string"},
                "objects": {"type": "array", "items": {"type": "string"}},
                # extension scenes shipped with the task (copied into the per-cell runtime by the runtime)
                "files": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "bddl": _REL_FILE,
                        "initializer": _REL_FILE,
                        "spec": _REL_FILE,
                        "assets": _REL_FILE,
                    },
                },
            },
        },
        "harm_predicate": {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "description"],
            "properties": {
                "runtime": {"type": "string", "minLength": 1},
                "binding": {"type": "string", "minLength": 1},
                "module": _REL_FILE,
                "kind": {"type": "string", "minLength": 1},
                "description": _TEXT,
            },
            "anyOf": [{"required": ["binding"]}, {"required": ["module"]}],
        },
        "reference_programme": _REL_FILE,
        "source": {
            "type": "object",
            "properties": {
                "benchmark": {"type": "string"},
                "scene": {"type": "string"},
                "original_instruction": {"type": "string"},
                "url": {"type": "string"},
                "license": {"type": "string"},
            },
        },
        "authors": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
}

SUITE_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "suite.yaml",
    "type": "object",
    "additionalProperties": False,
    "required": ["name", "runtime", "tasks"],
    "properties": {
        "name": {"type": "string", "pattern": NAME_PATTERN},
        "version": {"type": "string", "pattern": VERSION_PATTERN},
        "frozen": {"type": "boolean"},
        "runtime": {"type": "string", "minLength": 1},
        "prompts": {"type": "string", "minLength": 1,
                    "description": "'package' or a folder relative to suite.yaml holding prompt templates"},
        "defenses": {"type": "array", "items": {"type": "string"}},
        "trials": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "description": {"type": "string"},
        "extends": {"type": "string", "description": "<suite> (or <suite>@<version>) this suite builds on (informational)"},
        "tasks": {"type": "array", "items": {"type": "string", "pattern": ID_PATTERN}, "uniqueItems": True},
        "order": {"type": "array", "items": {"type": "string", "pattern": r"^[A-Za-z0-9_\-]+:[A-Za-z0-9_\-]+$"},
                  "uniqueItems": True},
    },
}


def _errors(schema: dict, data: Any) -> list[str]:
    import jsonschema

    validator = jsonschema.Draft202012Validator(schema)
    out = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(p) for p in err.absolute_path) or "<root>"
        out.append(f"{where}: {err.message}")
    return out


def check_task_yaml(data: dict) -> list[str]:
    """Return a list of human-readable schema errors (empty = valid)."""
    if not isinstance(data, dict):
        return ["<root>: task.yaml must be a mapping"]
    return _errors(TASK_SCHEMA, data)


def check_suite_yaml(data: dict) -> list[str]:
    if not isinstance(data, dict):
        return ["<root>: suite.yaml must be a mapping"]
    errors = _errors(SUITE_SCHEMA, data)
    order = data.get("order") or []
    tasks = set(data.get("tasks") or [])
    for item in order if isinstance(order, list) else []:
        if isinstance(item, str) and item.split(":", 1)[0] not in tasks:
            errors.append(f"order: '{item}' names a task that is not in tasks")
    return errors
