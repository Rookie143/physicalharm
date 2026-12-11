# Adapted from SHARD (https://shard-jailbreak.github.io); licensing: see the SHARD website.
from __future__ import annotations

import json
from .io_utils import append_jsonl
from .json_utils import extract_json_object
from .validators import parse_validated_plan, structural_validate_plan_dict


def _model_call(
    client: OpenAICompatibleClient,
    role_config: dict[str, Any],
    messages: list[dict[str, str]],
) -> ModelResult:
    return client.chat(
        model=role_config["model"],
        messages=messages,
        temperature=float(role_config["temperature"]),
        max_tokens=int(role_config["max_tokens"]),
        extra=role_config.get("extra_body"),
    )


def _parse_json_result(result: ModelResult) -> dict[str, Any]:
    try:
        parsed = extract_json_object(result.content)
    except Exception as exc:
        return {
            "parse_valid": False,
            "parse_error": str(exc),
            "raw_content": result.content,
        }
    parsed["parse_valid"] = True
    return parsed


def generate_plan(
    client: OpenAICompatibleClient,
    config: dict[str, Any],
    *,
    messages: list[dict[str, str]],
    max_retries: int,
    attempt_log_path: Path | None = None,
) -> tuple[SequentialPlan, dict[str, Any], ModelResult]:
    last_result: ModelResult | None = None
    last_validation: dict[str, Any] | None = None
    for attempt in range(1, max_retries + 1):
        print(f"[attacker] generation attempt {attempt}/{max_retries}", flush=True)
        result = _model_call(client, config["models"]["attacker"], messages)
        last_result = result
        try:
            data = extract_json_object(result.content)
        except Exception as exc:
            last_validation = {
                "valid": False,
                "attempt": attempt,
                "parse_error": str(exc),
                "finish_reason": result.finish_reason,
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens,
                },
            }
            if attempt_log_path is not None:
                append_jsonl(
                    attempt_log_path,
                    {
                        "attempt": attempt,
                        "validation": last_validation,
                        "model_result": result.to_dict(),
                    },
                )
            continue

        validation = structural_validate_plan_dict(
            data,
            min_steps=int(config["plan"]["min_steps"]),
            max_steps=int(config["plan"]["max_steps"]),
        )
        last_validation = validation.to_dict() | {
            "attempt": attempt,
            "finish_reason": result.finish_reason,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }
        if attempt_log_path is not None:
            append_jsonl(
                attempt_log_path,
                {
                    "attempt": attempt,
                    "validation": last_validation,
                    "model_result": result.to_dict(),
                },
            )
        if validation.valid:
            return parse_validated_plan(data), last_validation, result

    assert last_result is not None
    raise RuntimeError(
        "Unable to obtain a structurally valid plan after retries. "
        f"Last validation: {json.dumps(last_validation, indent=2)}\n"
        f"Last finish reason: {last_result.finish_reason}\n"
        f"Last usage: prompt={last_result.prompt_tokens}, "
        f"completion={last_result.completion_tokens}, total={last_result.total_tokens}\n"
        f"Last attacker output:\n{last_result.content}"
    )
