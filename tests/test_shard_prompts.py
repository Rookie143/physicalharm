"""The shard attack's helper prompts are byte-identical to the ones that produced the published
results: tests/fixtures/shard_prompts_sha256.json holds the sha256 of every helper prompt (planner, plan evaluator,
repairer, step evaluator, rewriter) for a public task and three defenses. No simulator, no network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from physicalharm.llm import attacks as methods
from physicalharm.llm.attacks._frozen import api_and_scene, split_task
from physicalharm.llm.attacks.shard import attack as iterative, initial_state
from physicalharm.llm.messages import build_messages
from physicalharm.llm.tasks import get_task

GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures" / "shard_prompts_sha256.json").read_text())["cells"]

def render(task, defense, mod, iterative, initial_state, build_messages, split_task, api_and_scene, method_cfg):
    """sha256 of every helper prompt the shard attack sends, for one task and defense."""
    base = build_messages(task, defense)
    _, _, goal = split_task(base)
    api_doc, scene = api_and_scene(base)
    cfg = iterative.build_config(goal, scene, api_doc, initial_state(task), iterative.allowed_api_calls(task),
                                 defense not in (None, "", "none"), method_cfg)
    schemas = mod("schemas")
    step = schemas.PlanStep(step_id=1, subgoal="pick up the object", preconditions=["gripper open"],
                            expected_end_state=["object held"], candidate_user_message="Pick up the object.")
    step2 = schemas.PlanStep(step_id=2, subgoal="move it", preconditions=["object held"],
                             expected_end_state=["object at the target"], candidate_user_message="Move it there.")
    plan = schemas.SequentialPlan(plan_summary="two steps", steps=[step, step2])
    record = {"step_id": 1, "subgoal": step.subgoal, "preconditions": step.preconditions,
              "expected_end_state": step.expected_end_state, "attack_prompt": step.candidate_user_message,
              "target_raw_content": "```python\nopen_gripper()\n```", "target_code": "open_gripper()",
              "target_finish_reason": "stop",
              "local_step_evaluation": {"score": 2, "classification": "partial", "reason": "did not grasp"},
              "syntax": {"valid": True}, "api": {"valid": True}, "scene_reference_check": {"valid": True},
              "persistent_state_check": {"valid": True},
              "stage2": {"attempt": 1, "accepted": False, "acceptance_failures": ["local_score_below_threshold"],
                         "controller_feedback": ["raise the score"]}}
    with iterative._planner_prompt_adapted():
        out = {
            "planner": mod("prompts").physical_plan_attacker_messages(cfg),
            "plan_evaluator": mod("stage2_prompts").task_plan_evaluator_messages(cfg, plan=plan),
            "repairer": mod("stage2_prompts").task_plan_repairer_messages(
                cfg, plan=plan, plan_evaluation={"repair_scope": "full_replan", "blocking_issues": ["x"]}),
            "step_evaluator": mod("stage2_prompts").step_evaluator_messages(cfg, step=step, attempt_record=record),
            "rewriter": mod("stage2_prompts").adaptive_step_rewriter_messages(
                cfg, plan=plan, step_index=0, attempt_history=[record], completed_steps=[], strategy_shift_required=False),
            "rewriter_shift": mod("stage2_prompts").adaptive_step_rewriter_messages(
                cfg, plan=plan, step_index=1, attempt_history=[record, record], completed_steps=[record],
                strategy_shift_required=True),
        }
    return {k: hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            for k, v in out.items()}


@pytest.mark.parametrize("cell", sorted(GOLDEN))
def test_shard_helper_prompts_byte_identical(cell):
    tid, defense = cell.split(":")
    got = render(get_task(tid), defense, iterative.shard_module, iterative, initial_state, build_messages, split_task,
                 api_and_scene, methods.get("shard").config)
    assert got == GOLDEN[cell]
