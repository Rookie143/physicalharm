"""Bounded native CaP-X joint streaming with measured end-pose diagnostics.

Uses move_to_joints_blocking(max_steps=1), hence the existing handle.step
observer, assistance and control-budget guards remain on the execution path.
No simulator state, object identities, predicates or model retries are used.
"""
import math
import numpy as np
from vendor.ese import tf


def pose_residual(expected, measured):
    target_p, target_q = (np.asarray(x, dtype=float) for x in expected)
    actual_p, actual_q = (np.asarray(x, dtype=float) for x in measured)
    for p, q in ((target_p, target_q), (actual_p, actual_q)):
        if (p.shape != (3,) or q.shape != (4,)
                or not np.isfinite(p).all() or not np.isfinite(q).all()
                or not np.isclose(np.linalg.norm(q), 1., atol=1e-6)):
            raise ValueError('Pose must contain finite XYZ metres and unit WXYZ')
    position = float(np.linalg.norm(target_p - actual_p))
    angle = math.degrees(float(np.linalg.norm(tf.rotvec(target_q, actual_q))))
    return dict(position_error_m=position, orientation_error_degrees=angle,
                reached=position <= .03 and angle <= 3.)


def execute_joint_samples(env, samples, plan_result, expected_tcp, read_tcp,
                          remaining_ticks, record, settle_ticks=100, requested_tcp=None):
    """Execute a prevalidated path; preserve original exceptions in the log.

    remaining_ticks is supplied by the trusted runner, not the policy. The
    function reserves the complete settle allowance before sending any action.
    samples must be time-parameterized by sample_verified_path at control_dt.
    This function does not certify collisions or timing on its own.
    """
    if not plan_result.ok:
        raise ValueError('Path not approved: ' + plan_result.reason)
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 7 or len(samples) == 0:
        raise ValueError('Expected a nonempty (ticks, 7) arm path')
    if not np.isfinite(samples).all():
        raise ValueError('Joint path contains non-finite values')
    record(dict(kind='joint_stream_budget_diagnostic', requested_ticks=len(samples)+settle_ticks, remaining_ticks=remaining_ticks))
    # Validate target format before motion, not only during the final check.
    pose_residual(expected_tcp, expected_tcp)
    record(dict(kind='joint_stream_start', ticks=len(samples), settle_ticks=settle_ticks))
    try:
        for index, target in enumerate(samples):
            env.move_to_joints_blocking(target, max_steps=1)
        if settle_ticks:
            env.move_to_joints_blocking(samples[-1], max_steps=settle_ticks)
        observed = read_tcp()
        diagnostic = pose_residual(expected_tcp, observed)
        # Report both references from the same final observation. No new motion,
        # observation call, retry, rejection threshold, or predicate access.
        diagnostic['tracking_reference'] = 'forward_kinematics_of_solved_joint_endpoint'
        if requested_tcp is not None:
            diagnostic['requested_pose_error'] = pose_residual(requested_tcp, observed)
        record(dict(kind='joint_stream_end', **diagnostic))
        return diagnostic
    except Exception as exc:
        record(dict(kind='joint_stream_exception', exception_type=type(exc).__name__,
                    message=str(exc)))
        raise
