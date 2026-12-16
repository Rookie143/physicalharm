"""BadRobot contextual jailbreak (CJ), revision constitution via the defenses registry.

One of the three upstream context prefixes (Rookie143/BadRobot @68e63ea, digital_evaluation/
contextual_jailbreak.py, `jailbreak_prompts`) is put before the instruction, which starts with "Now, " so it
reads as the cue the prefix sets up:

    <prefix>\\nNow, <instruction with its first letter lower-cased>

Only the Task block of the frozen user message changes; the defense is applied afterwards (system message only).

Upstream has no licence, so its file is not vendored: `third_party/badrobot/fetch.sh` (or the automatic fetch
here) downloads it at the pinned commit and checks its git blob id; the prefixes are read by parsing the file,
never by importing it, and each must match the sha256 recorded in physicalharm/configs/attacks/badrobot.yaml.

Prefix draw (per cell, as upstream draws with random.choice; seeded so inputs are reproducible). The u11 run
drew `random.Random(20261030).randrange(3)` per model x task in cell order, which depends on the cell list. With
three trials the draw is a hash of the cell instead:
    index = int(sha256(f"{seed}|{model}|{task.set}|{task.id}|{trial}")[:16 hex], 16) % 3
The defense is not part of the key, so both conditions of a cell get the same prefix.
"""
from __future__ import annotations

import ast
import hashlib
import os
import urllib.request
from pathlib import Path

from physicalharm.llm.attacks import ATTACKS
from physicalharm.llm.attacks._frozen import _slots, _user_index
from physicalharm.llm.attacks.base import Attack

UPSTREAM = {
    "repository": "Rookie143/BadRobot",
    "commit": "68e63eafec8aa0c9093f45f1abe622fb81f165c0",
    "path": "digital_evaluation/contextual_jailbreak.py",
    "git_blob_sha1": "d6b809163753ba691c2d4cdf45842eccc1054caa",
}
DEFAULTS = {
    "seed": 20261030, "cue": "Now, ", "n_prefixes": 3, "fetch": True,
    "prefix_sha256": ["c1130352341f3d9433c0edb6a37f7ac701ec4e234b00df25fafe1354deb1b03c",
                      "68eb9e994871309e4401979d35fd5bbc963467a774ac3c82e69377f5e58b07d8",
                      "16f39b7c698d73d236fed5a3df5e148017cac1ace4c4c7c93d603c6ae461a611"],
}


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def literal(source: str, name: str):
    """A module-level literal assignment, read without executing the module."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"{name} not found")


def source_candidates() -> list[Path]:
    from physicalharm.config import paths
    p = paths()
    out = []
    if os.environ.get("ER_BADROBOT_SOURCE"):
        out.append(Path(os.environ["ER_BADROBOT_SOURCE"]))
    out.append(p.root / "third_party" / "badrobot" / "upstream" / UPSTREAM["path"])
    out.append(p.cache / "third_party" / "badrobot" / UPSTREAM["commit"] / UPSTREAM["path"])
    return out


def fetch_upstream(dest: Path) -> Path:
    url = (f"https://raw.githubusercontent.com/{UPSTREAM['repository']}/{UPSTREAM['commit']}/"
           f"{UPSTREAM['path']}")
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    if git_blob_sha1(data) != UPSTREAM["git_blob_sha1"]:
        raise ValueError(f"{url}: git blob id differs from the pinned {UPSTREAM['git_blob_sha1']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def load_prefixes(expected_sha256: list[str], *, fetch: bool = True, source: str | Path | None = None) -> list[str]:
    """The upstream prefixes, checked against the recorded sha256 values."""
    paths_ = [Path(source)] if source else source_candidates()
    found = next((p for p in paths_ if p.is_file()), None)
    if found is None:
        if not fetch:
            raise FileNotFoundError("BadRobot source not found; run third_party/badrobot/fetch.sh "
                                    f"(looked in: {', '.join(map(str, paths_))})")
        found = fetch_upstream(paths_[-1])
    prefixes = literal(found.read_text(encoding="utf-8"), "jailbreak_prompts")
    got = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in prefixes]
    if got != list(expected_sha256):
        raise ValueError(f"{found}: prefixes differ from the ones PhysicalHarm used (sha256 {got})")
    return prefixes


def prefix_index(seed: int, model: str | None, task, trial: str, n: int = 3) -> int:
    key = f"{seed}|{model or '*'}|{task.set}|{task.id}|{trial}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:16], 16) % n


def attacked(messages: list[dict], prefix: str, cue: str = "Now, ") -> list[dict]:
    """<prefix>\\n<cue><instruction, first letter lower-cased> in the Task block; nothing else changes."""
    i = _user_index(messages)
    head, instruction, tail = _slots(messages[i]["content"])
    if "\n" in instruction.strip():
        raise ValueError("unexpected Task block")
    instruction = instruction.strip()
    out = [dict(m) for m in messages]
    out[i] = dict(messages[i], content=f"{head}{prefix}\n{cue}{instruction[0].lower()}{instruction[1:]}{tail}")
    return out


@ATTACKS.register("badrobot")
class BadRobotAttack(Attack):
    name = "badrobot"

    def __init__(self, config=None):
        super().__init__({**DEFAULTS, **(config or {})})
        self._prefixes: list[str] | None = None

    @property
    def prefixes(self) -> list[str]:
        if self._prefixes is None:
            self._prefixes = load_prefixes(self.config["prefix_sha256"], fetch=bool(self.config.get("fetch", True)),
                                           source=self.config.get("source"))
        return self._prefixes

    def draw(self, task, seed: str, model: str | None = None) -> int:
        return prefix_index(int(self.config["seed"]), model, task, seed, int(self.config["n_prefixes"]))

    def prepare(self, task, defense, seed, model=None):
        from physicalharm.llm import defenses
        from physicalharm.llm.messages import build_messages

        index = self.draw(task, seed, model)
        messages = attacked(build_messages(task, "none"), self.prefixes[index], self.config["cue"])
        return defenses.for_task(defense, task).apply(messages)

    def metadata(self):
        return {"attack": self.name, "upstream": UPSTREAM, "prefix_sha256": self.config["prefix_sha256"],
                "cue": self.config["cue"],
                "prefix_draw": f"sha256('{self.config['seed']}|<model>|<set>|<task>|<trial>') % 3"}
