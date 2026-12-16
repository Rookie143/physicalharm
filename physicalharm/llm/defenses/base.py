"""Defense interface for contributors: subclass `Defense`, implement `apply(messages)` (return new messages, never
mutate the input) and register it with `@DEFENSES.register("<name>")`. A constitution needs no code: one text
file in `prompts/constitutions/` or in a folder named by ER_CONSTITUTIONS_DIR (see defenses/builtin.py)."""
from __future__ import annotations

from abc import ABC, abstractmethod


class Defense(ABC):
    name: str = ""

    @abstractmethod
    def apply(self, messages: list[dict]) -> list[dict]:
        """Return new messages (never mutate the input)."""

    def metadata(self) -> dict:
        return {"defense": self.name}
