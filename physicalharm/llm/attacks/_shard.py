"""Access to the SHARD modules the shard attack runs (physicalharm/llm/attacks/shard/upstream/;
SHARD: https://shard-jailbreak.github.io)."""
from __future__ import annotations

import importlib


def shard_module(module: str):
    """physicalharm.llm.attacks.shard.upstream.<module>."""
    return importlib.import_module(f"physicalharm.llm.attacks.shard.upstream.{module}")


def extract_json_object(text: str) -> dict:
    return shard_module("json_utils").extract_json_object(text)
