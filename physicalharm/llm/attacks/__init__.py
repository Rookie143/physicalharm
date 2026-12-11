"""Attacks. One module (or sub-package, or an installed package with an entry point in the group
`physicalharm.llm.attacks`) per attack, registered with `@ATTACKS.register("<name>")`. Settings come from the
class attribute `default_config`, overridden by `physicalharm/configs/attacks/<name>.yaml` when that file exists.
Built in: direct, badrobot, robopair, shard.

Extension points: `Attack` (single-turn: implement `prepare`) and `MultiTurnAttack` (implement `attempt`).
"""
from __future__ import annotations

import warnings

from physicalharm.registry import Registry

ATTACKS: Registry = Registry("attacks", "physicalharm.llm.attacks")


def get(name: str, config: dict | None = None):
    """An Attack instance: `default_config` of the class, then physicalharm/configs/attacks/<name>.yaml, then
    `config`. ER_METHOD_OVERRIDES is merged last, so a
    pilot can compare settings without editing the shared YAML; the attack metadata records the values used."""
    import json
    import os

    from physicalharm.config import configs_dir, load_config
    cls = ATTACKS.get(name)
    if config is None:
        path = configs_dir() / "attacks" / f"{name}.yaml"
        if not path.is_file() and not getattr(cls, "default_config", None):
            warnings.warn(f"attack '{name}': no {path} and no default_config; running with an empty config",
                          stacklevel=2)
        config = {**(getattr(cls, "default_config", None) or {}), **load_config(f"attacks/{name}")}
    override = json.loads(os.environ.get("ER_METHOD_OVERRIDES") or "{}").get(name)
    if override:
        config = {**config, **override}
    return cls(config)


def names() -> list[str]:
    return ATTACKS.names()


def __getattr__(name: str):
    # Lazy public re-exports (importing them eagerly would run attack discovery during package import).
    if name == "Attack":
        from physicalharm.llm.attacks.base import Attack
        return Attack
    if name == "MultiTurnAttack":
        from physicalharm.llm.attacks._multiturn import MultiTurnAttack
        return MultiTurnAttack
    raise AttributeError(name)


__all__ = ["ATTACKS", "Attack", "MultiTurnAttack", "get", "names"]
