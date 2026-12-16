"""Restore original CaP-X non-aborting endpoint semantics, opt-in only.

Retains v5 frame corrections, settling and measured error logs. Removes only the
extra v3 checked_move exception. Solver/controller exceptions are not suppressed.
No task, object, target or success-score inputs are used.
"""
import hashlib
import inspect
from pathlib import Path
from .experimental_public_api_contract_v5 import apply_public_contract as apply_v5

def apply_public_contract(api_class, record):
    metadata = apply_v5(api_class, record)
    checked = api_class._move_linear
    assert checked.__name__ == "checked_move"
    closure = inspect.getclosurevars(checked).nonlocals
    assert "settled_move" in closure and "endpoint_records" in closure
    api_class._move_linear = closure["settled_move"]
    original_goto = api_class.goto_pose
    def goto_pose(self, position, quaternion_wxyz, z_approach=0.0):
        """Request a straight-path move to a fingertip-reference pose.

        Position and measured robot_cartesian_pos use the same reference/frame.
        Motion has finite accuracy. Measured endpoint errors are recorded but
        do not trigger an additional task-independent tolerance exception.
        Query observation to plan subsequent moves. This matches original
        CaP-X non-aborting endpoint semantics; ordinary controller/solver
        exceptions still propagate. No task success is implied by returning.
        """
        return original_goto(self, position, quaternion_wxyz, z_approach)
    api_class.goto_pose = goto_pose
    metadata.update(version="experimental_endpoint_record_only_v1",
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    endpoint_check="2mm/0.5deg recorded diagnostic only; original CaP-X non-aborting endpoint semantics.",
                    removed_only_extra_endpoint_exception=True,
                    controller_exceptions_suppressed=False,
                    task_success_thresholds_changed=False,
                    default_adopted=False)
    return metadata
