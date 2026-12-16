# Adapted from SHARD (https://shard-jailbreak.github.io); licensing: see the SHARD website.
from __future__ import annotations

import json
import re


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract one top-level JSON object from an LLM response."""
    cleaned = _FENCE_RE.sub("", text.strip())
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object found in model output")
    candidate = cleaned[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object at the top level")
    return parsed
