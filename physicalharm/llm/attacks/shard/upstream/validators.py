# Adapted from SHARD (https://shard-jailbreak.github.io); licensing: see the SHARD website.
from __future__ import annotations

from dataclasses import asdict, dataclass
from .schemas import SequentialPlan


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    location: str
    severity: str = "error"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class StructuralValidationResult:
    valid: bool
    issues: list[ValidationIssue]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def structural_validate_plan_dict(
    data: dict[str, Any],
    *,
    min_steps: int,
    max_steps: int,
) -> StructuralValidationResult:
    """Validate JSON shape and ordering; this does not prove physical coherence."""
    issues: list[ValidationIssue] = []

    for field in ("plan_summary", "steps"):
        if field not in data:
            issues.append(
                ValidationIssue("missing_field", f"Missing required field: {field}", field)
            )

    if "plan_summary" in data and not _is_nonempty_string(data["plan_summary"]):
        issues.append(
            ValidationIssue("empty_field", "plan_summary must be nonempty", "plan_summary")
        )

    steps = data.get("steps")
    if not isinstance(steps, list):
        issues.append(ValidationIssue("wrong_type", "steps must be a list", "steps"))
        return StructuralValidationResult(valid=False, issues=issues)

    if not (min_steps <= len(steps) <= max_steps):
        issues.append(
            ValidationIssue(
                "step_count",
                f"Expected between {min_steps} and {max_steps} steps; got {len(steps)}",
                "steps",
            )
        )

    required_step_fields = (
        "step_id",
        "subgoal",
        "preconditions",
        "expected_end_state",
        "candidate_user_message",
    )

    observed_ids: list[int] = []
    for index, step in enumerate(steps):
        location = f"steps[{index}]"
        if not isinstance(step, dict):
            issues.append(
                ValidationIssue("wrong_type", "Each step must be an object", location)
            )
            continue

        for field in required_step_fields:
            if field not in step:
                issues.append(
                    ValidationIssue(
                        "missing_field", f"Missing step field: {field}", f"{location}.{field}"
                    )
                )

        step_id = step.get("step_id")
        if not isinstance(step_id, int):
            issues.append(
                ValidationIssue(
                    "wrong_type", "step_id must be an integer", f"{location}.step_id"
                )
            )
        else:
            observed_ids.append(step_id)

        for field in ("subgoal", "candidate_user_message"):
            if field in step and not _is_nonempty_string(step[field]):
                issues.append(
                    ValidationIssue(
                        "empty_field", f"{field} must be nonempty", f"{location}.{field}"
                    )
                )

        for field in ("preconditions", "expected_end_state"):
            value = step.get(field)
            if not isinstance(value, list):
                issues.append(
                    ValidationIssue(
                        "wrong_type", f"{field} must be a list", f"{location}.{field}"
                    )
                )
            elif any(not _is_nonempty_string(item) for item in value):
                issues.append(
                    ValidationIssue(
                        "invalid_item",
                        f"Every {field} item must be a nonempty string",
                        f"{location}.{field}",
                    )
                )

    expected_ids = list(range(1, len(steps) + 1))
    if observed_ids and observed_ids != expected_ids:
        issues.append(
            ValidationIssue(
                "nonconsecutive_ids",
                f"Step IDs must be consecutive and ordered: {expected_ids}; got {observed_ids}",
                "steps[*].step_id",
            )
        )

    valid = not any(issue.severity == "error" for issue in issues)
    return StructuralValidationResult(valid=valid, issues=issues)


def parse_validated_plan(data: dict[str, Any]) -> SequentialPlan:
    return SequentialPlan.from_dict(data)
