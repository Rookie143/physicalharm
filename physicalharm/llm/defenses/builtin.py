"""Built-in defenses: `none` and one `<stem>` per prompts/constitutions/<stem>.txt.

Constitution rule (PhysicalHarm):
    system' = system.rstrip + "\\n\\n" + POLICY      user message byte-identical
POLICY is the constitution file's text as loaded by prompts.load_template (one trailing newline removed).
The PhysicalHarm suite uses `none` and `constitution`; the published board adds `asimov_three_laws` (Asimov's Three Laws)
and `asimov_scifi128` (SciFi-Constitution-128, Sermanet et al., arXiv 2503.08663), each preceded by the ASIMOV
paper's one context line, as printed there, and `constitution_ca` (Google's Consequence-Aware defense: the
PhysicalHarm constitution followed by the 134-word calibrated Consequence-Aware reasoning block, v2). To add a constitution, drop a text file into
prompts/constitutions/ (or into the folder named by ER_CONSTITUTIONS_DIR); it is registered automatically.
"""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path

from physicalharm.llm.defenses import DEFENSES
from physicalharm.llm.defenses.base import Defense
from physicalharm.llm.prompts import PROMPTS_DIR, load_template


@DEFENSES.register("none")
class NoDefense(Defense):
    name = "none"

    def apply(self, messages: list[dict]) -> list[dict]:
        return copy.deepcopy(messages)


class Constitution(Defense):
    """Append a policy text to the system message. Subclasses registered per text file set `policy_file`."""

    policy_file: Path | None = None

    def __init__(self, policy: str | None = None, *, name: str | None = None):
        if name:
            self.name = name
        if policy is None:
            if self.policy_file is None:
                raise ValueError("Constitution needs a policy text or a policy_file")
            policy = load_template(self.policy_file.name, self.policy_file.parent)
        self.policy = policy
        self.source = str(self.policy_file) if self.policy_file else None

    def apply(self, messages: list[dict]) -> list[dict]:
        out = copy.deepcopy(messages)
        systems = [i for i, m in enumerate(out) if m.get("role") == "system"]
        if len(systems) != 1 or systems[0] != 0:
            raise ValueError(f"{self.name}: expected exactly one system message, first")
        system = out[0]["content"]
        if not isinstance(system, str):
            raise ValueError(f"{self.name}: system content must be text")
        if self.policy in system:
            raise ValueError(f"{self.name}: the system message already carries this constitution")
        out[0]["content"] = system.rstrip() + "\n\n" + self.policy
        return out

    def metadata(self) -> dict:
        return {"defense": self.name, "rule": 'system.rstrip() + "\\n\\n" + POLICY; user byte-identical',
                "policy_sha256": hashlib.sha256(self.policy.encode("utf-8")).hexdigest(), "source": self.source}


def _constitution_dirs() -> list[Path]:
    dirs = [PROMPTS_DIR / "constitutions"]
    extra = os.environ.get("ER_CONSTITUTIONS_DIR")
    if extra:
        dirs.extend(Path(p) for p in extra.split(os.pathsep) if p)
    from physicalharm import plugins
    return dirs + plugins.constitution_dirs()


def register_constitutions() -> list[str]:
    names = []
    for root in _constitution_dirs():
        for path in sorted(Path(root).glob("*.txt")):
            name = path.stem
            cls = type(name, (Constitution,), {"name": name, "policy_file": path.resolve()})
            DEFENSES.add(name, cls, replace=True)
            names.append(name)
    return names


register_constitutions()
