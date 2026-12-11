"""Attack prompt templates: editable text files with `{{name}}` placeholders, filled in one pass.

Substituted text is never re-scanned, and single braces (JSON examples in a prompt) need no escaping.
Files are loaded with prompts.load_template (exactly one trailing newline removed).
"""
from __future__ import annotations

import re
from pathlib import Path

from physicalharm.llm.prompts import load_template

PLACEHOLDER = re.compile(r"\{\{([A-Za-z_][A-Za-z0-9_]*)\}\}")


def render(template: str, values: dict) -> str:
    missing = sorted({m for m in PLACEHOLDER.findall(template) if m not in values})
    if missing:
        raise KeyError(f"no value for placeholder(s) {missing}")
    return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def render_file(folder: str | Path, name: str, **values) -> str:
    return render(load_template(name, folder), values)
