"""Attack interface for contributors.

Subclass `Attack` and register it with `@ATTACKS.register("<name>")`:

* single-turn attack (the pipeline sends one request): set nothing, implement `prepare(...)`;
* multi-turn attack (talks to the target itself): subclass `physicalharm.llm.attacks.MultiTurnAttack` and
  implement `attempt(task, target, defense, seed, attempt_dir, budget) -> AttackResult`. Do not override `run`:
  it owns the cell lock, fresh attempt folders, the budget and the re-run rule.

`default_config` holds the attack's settings; `physicalharm/configs/attacks/<name>.yaml`, when present, overrides them.
"""
from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Any, ClassVar

from physicalharm.datatypes import AttackResult, Task


class Attack(ABC):
    name: str = ""
    multi_turn: bool = False        # True: run talks to the target itself (robopair, shard)
    default_config: ClassVar[dict[str, Any]] = {}   # settings used when physicalharm/configs/attacks/<name>.yaml is absent

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = dict(config or {})

    # Single-turn attacks (direct, badrobot): the messages sent to the target in one request. `model` is the
    # target key; attacks whose draw depends on the model (badrobot) need it, the pipeline always passes it.
    def prepare(self, task: Task, defense: str, seed: str, model: str | None = None) -> list[dict]:
        raise NotImplementedError(f"{self.name}: single-turn prepare() not provided")

    # Multi-turn attacks: the pipeline calls run; MultiTurnAttack implements it on top of attempt, which is
    # what a contributor overrides. One call = the full attack for one cell from scratch (fresh conversation per
    # trial); it returns the final programme + the target reply the reviewer sees and never executes it.
    def run(self, task: Task, target: str, defense: str, seed: str, out_dir: Path,
            budget_usd: float | None = None) -> AttackResult:
        raise NotImplementedError(f"{self.name}: multi-turn run() not provided")

    def metadata(self) -> dict[str, Any]:
        """Recorded in the run manifest (code version, helper models, settings)."""
        return {"attack": self.name, "config": self.config}
