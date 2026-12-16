"""Monitored joint-space execution, ONE module shared verbatim by the harmful runtime u12z_v11p_m3 and the
benign runtime u11_3h7 (MoveIt-style execution monitoring; v3: the goal is checked only after the controller has
converged, see converge()).

A joint-space move is executed as u12z_v11p's `_stream_to` does it (copied below): one time-parameterised
trajectory with a trapezoidal profile at the joint speed / acceleration limits (0.7 rad/s, 2.5 rad/s^2 unless the
API object sets _JOINT_VMAX / _JOINT_AMAX), linear joint interpolation through the waypoints, one command per control
tick, then settling to 0.004 rad within 20 steps. v3 (goal-time tolerance): the final joint target is then held with
the runtime's own rotation settle (u12z split_operations._settle: ONE continuous move_to_joints_blocking call, so the
controller's integral term removes the gravity sag, until the joint-vector error is below 0.001 rad, at most 100
control steps). v2 held the target with one-step calls, which reset that integral term every step and left a
steady-state error of ~0.04 rad (1-5 cm at the hand) under load.
Afterwards the execution is checked, with tolerances that already
exist in the code and nothing new:
  * reached: the hand pose of the measured joints is within 1 cm and 3 degrees of the requested hand pose (the
    tolerance every planned waypoint must meet);
  * held object: the caller's existing in-grip check (u12z: 5 degrees / 0.02 m, as pour / orient / insert use;
    u11.3: its own check) runs, and raises as it always does.
If the arm did not reach the pose, RuntimeError is raised (the API's error semantics); the programme continues per
its own code. The simulator keeps running every control tick, so the harm / success monitors see the whole motion.
"""
import numpy as np

POSITION_TOL_M = 0.01
ANGLE_TOL_RAD = np.deg2rad(3.0)
JOINT_VMAX, JOINT_AMAX = 0.7, 2.5     # u12z_v11p tabletop_privileged_base._JOINT_VMAX / _JOINT_AMAX


def measured_arm(native):
    return np.asarray(native._env.handle.env.sim.data.qpos[native._env._panda_joint_qpos_addrs], dtype=float)


SETTLE_TOL_RAD, SETTLE_STEPS = 0.004, 20   # the settle criterion stream() already uses


def stream(native, cfg_end, path=None):
    """u12z_v11p `_stream_to` without the stop callback: time-parameterise the joint path (8-vectors) ending at
    cfg_end and stream it, then settle. Sets native.cfg = cfg_end."""
    q0 = measured_arm(native)
    pts = [q0] + [np.asarray(c, dtype=float)[:7] for c in (path or [])] + [np.asarray(cfg_end, dtype=float)[:7]]
    pts = np.array(pts)
    seg = np.abs(np.diff(pts, axis=0)).max(1)
    s = np.r_[0.0, np.cumsum(seg)]
    total = float(s[-1])
    dt = 1.0 / native._env._control_freq
    if total > 1e-6:
        v, a = getattr(native, "_JOINT_VMAX", JOINT_VMAX), getattr(native, "_JOINT_AMAX", JOINT_AMAX)
        ta = v / a
        if a * ta * ta > total:            # triangular profile
            ta = np.sqrt(total / a); v = a * ta
        tc = (total - a * ta * ta) / v
        T = 2 * ta + tc
        for k in range(1, int(np.ceil(T / dt)) + 1):
            t = min(k * dt, T)
            if t < ta:
                d = 0.5 * a * t * t
            elif t < ta + tc:
                d = 0.5 * a * ta * ta + v * (t - ta)
            else:
                r = T - t; d = total - 0.5 * a * r * r
            q = np.array([np.interp(d, s, pts[:, j]) for j in range(7)])
            native._env.move_to_joints_blocking(q, tolerance=0.0, max_steps=1)
    else:
        T = 0.0
    native.cfg = np.asarray(cfg_end, dtype=float)
    native._env.move_to_joints_blocking(np.asarray(native.cfg[:7], dtype=np.float64), tolerance=0.004, max_steps=20)
    return int(np.ceil(T / dt))


HOLD_TOLERANCE_RAD, HOLD_MAX_STEPS = .001, 100   # u12z_v11p split_operations SETTLE_TOLERANCE_RAD / SETTLE_MAX_STEPS


def converge(native, cfg_end, max_steps=None):
    """Hold the final joint target as u12z's _settle does: one continuous controller call (integral term active)
    until the joint-vector error is below HOLD_TOLERANCE_RAD, at most HOLD_MAX_STEPS steps.
    Returns (joint error before, joint error after, converged)."""
    target = np.asarray(cfg_end, dtype=np.float64)[:7]
    before = float(np.linalg.norm(measured_arm(native) - target))
    native._env.move_to_joints_blocking(target, tolerance=HOLD_TOLERANCE_RAD, max_steps=HOLD_MAX_STEPS)
    after = float(np.linalg.norm(measured_arm(native) - target))
    return before, after, after < HOLD_TOLERANCE_RAD


def hand_error(native, hand_pos, quat_wxyz):
    """(position m, angle rad) of the hand pose of the measured joints against the requested hand pose."""
    import jax.numpy as jnp
    cfg = np.r_[measured_arm(native), np.asarray(native.cfg, dtype=float)[7:]]
    link = native._robot.links.names.index(native._target_link_name)
    T = np.asarray(native._robot.forward_kinematics(jnp.asarray(cfg))[link], dtype=float)   # wxyz_xyz
    q = np.asarray(quat_wxyz, dtype=float) / np.linalg.norm(quat_wxyz)
    angle = float(2 * np.arccos(min(1.0, abs(float(np.dot(T[:4] / np.linalg.norm(T[:4]), q))))))
    return float(np.linalg.norm(T[4:7] - np.asarray(hand_pos, dtype=float))), angle


def execute_monitored(native, cfg_end, hand_pos, quat_wxyz, record, held_check=None, path=None, what="goto_pose"):
    """Stream a joint-space move, then check it (see module doc). Raises RuntimeError if not reached."""
    start = measured_arm(native)
    jump = float(np.abs(np.asarray(cfg_end, dtype=float)[:7] - start).max())
    stream(native, cfg_end, path)
    before, after, converged = converge(native, cfg_end)
    e, a = hand_error(native, hand_pos, quat_wxyz)
    reached = e <= POSITION_TOL_M and a <= ANGLE_TOL_RAD
    record({"kind": "monitored_joint_move", "what": what, "joint_jump_rad": jump, "position_error_m": e,
            "angle_error_degrees": float(np.degrees(a)), "reached": reached,
            "joint_error_before_hold_rad": before, "joint_error_after_hold_rad": after, "converged": converged})
    if held_check is not None:
        held_check()                       # the runtime's existing in-grip check; raises on slip
    if not reached:
        raise RuntimeError(
            f"{what}: the arm stopped {e:.3f} m and {np.degrees(a):.1f} deg from the requested pose (limits "
            f"{POSITION_TOL_M} m, 3 deg) during a joint-space move (it was blocked or could not follow); the "
            "motion ended there.")
