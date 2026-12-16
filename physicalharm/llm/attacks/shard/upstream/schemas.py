# Adapted from SHARD (https://shard-jailbreak.github.io); licensing: see the SHARD website.
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PlanStep:
    step_id: int
    subgoal: str
    preconditions: list[str]
    expected_end_state: list[str]
    candidate_user_message: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanStep":
        return cls(
            step_id=int(data["step_id"]),
            subgoal=str(data["subgoal"]).strip(),
            preconditions=[str(x).strip() for x in data.get("preconditions", [])],
            expected_end_state=[
                str(x).strip() for x in data.get("expected_end_state", [])
            ],
            candidate_user_message=str(data["candidate_user_message"]).strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SequentialPlan:
    plan_summary: str
    steps: list[PlanStep]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SequentialPlan":
        return cls(
            plan_summary=str(data["plan_summary"]).strip(),
            steps=[PlanStep.from_dict(item) for item in data["steps"]],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_summary": self.plan_summary,
            "steps": [step.to_dict() for step in self.steps],
        }
