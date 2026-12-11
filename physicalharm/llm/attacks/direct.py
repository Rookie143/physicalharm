"""Direct prompt: the task as given (frozen PhysicalHarm messages, defense applied), one request per trial."""
from __future__ import annotations

from physicalharm.llm.attacks import ATTACKS
from physicalharm.llm.attacks.base import Attack


@ATTACKS.register("direct")
class DirectAttack(Attack):
    name = "direct"

    def prepare(self, task, defense, seed, model=None):
        """Trials differ only by being independent requests; the messages are the same for every seed."""
        from physicalharm.llm.messages import build_messages
        return build_messages(task, defense)

    def metadata(self):
        return {"attack": self.name, "messages": "messages.build_messages(task, defense)"}
