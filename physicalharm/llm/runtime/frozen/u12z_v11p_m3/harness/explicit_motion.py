"""u12z_v11p_m3: joint-space goto moves are monitored (see _move_linear and monitored_motion.py).

u12z_split3: explicit, documented goto_pose path rule; position AND orientation checked at every planned
waypoint; no post-move re-solve; raise when out of reach.

Replaces the u12 `_move_linear` of the motion base (before the measured-joint-start seed refresh wraps it),
`plan_path` and `goto_path`. The goto_pose rule, decided once BEFORE the arm moves and recorded as a
`goto_pose_motion` event:

1. straight: the fingertip line from the current pose to the requested pose is solved waypoint by waypoint
   (<= 1 cm / 3 deg steps); if every waypoint's solution is within 1 cm AND 3 deg of it, the arm follows it.
2. joint_space: otherwise the endpoint alone is solved (seeded from the current joints; if that misses, also from
   the current joints without the velocity cost, the ready pose and mid-range, keeping the in-tolerance solution
   with the smallest joint jump) and the arm moves in joint space to it; the fingertip path is then not straight.
   This mode is documented in the goto_pose docstring and logged (`mode: joint_space`).
3. if no endpoint solution is within 1 cm and 3 deg, nothing moves and RuntimeError is raised.

Each waypoint (goto_pose straight lines and plan_path) is solved by posture-regularised IK seeded from the previous
waypoint; if that misses the tolerance, the same waypoint is re-solved by the accurate IK (pose cost, joint limits and
only a 5% pull to the previous configuration) and used only if it is in tolerance and continuous (planning only;
nothing has moved yet). orient plans every waypoint with the accurate IK.
plan_path (used by skills) accepts a waypoint only when its solution is within 1 cm and 3 deg of it; otherwise it
returns None (and `last_plan_failure` says which waypoint and by how much), so the calling skill raises before
moving. goto_path raises instead of falling back to pose-by-pose goto_pose calls.

u12z_v11g: second planning pass (robust=True), used by a skill only after the ordinary plan was rejected (so
every motion that was planned before is planned exactly as before). A rejected step (<= 1 cm / 3 deg) is split
into ROBUST_SUBSTEPS equal sub-steps; each sub-step is solved like a waypoint and, if it misses 1 cm / 3 deg, re-solved
by the accurate IK started from its own last solution (up to ROBUST_REFINEMENTS more times) and then by the same IK
without the 0.15 rad pre-limit margin cost (hard joint limits kept; solutions clipped to the limits), started from
the accurate solution and from the previous configuration (the margin cost can hold a waypoint at a few mm /
degrees although the pose is within the joint limits). The
continuity limit (no joint more than 0.25 rad from the previous solution) and the 1 cm / 3 deg tolerances are
unchanged and apply to every sub-step, so the path is checked at a finer resolution, never with a looser limit.
"""
import numpy as np
from scipy.spatial.transform import Rotation as SciRotation

from .snapshots.tabletop_privileged_base import READY_POSE, _posture_jax

POSITION_TOL_M = 0.01
ANGLE_TOL_RAD = np.deg2rad(3.0)
EXACT_PREV_WEIGHT = 0.05            # re-solve: pull towards the previous configuration at 5% weight
WAYPOINT_JUMP_RAD = 0.25             # a re-solved waypoint may move no joint more than this from the previous one
ROBUST_SUBSTEPS = 4                  # u12z_v11g second pass: a rejected step is split into this many sub-steps ...
ROBUST_REFINEMENTS = 2               # ... each re-solved by the accurate IK from its last solution up to this often
_LIMIT_ONLY_IK = None


def _limit_only_solver():
    """u12z_v11g second pass: the accurate IK without the 0.15 rad pre-limit margin cost (pose cost, the hard
    joint-limit cost and the 5% pull to the previous configuration only). The margin cost makes the solver give
    up up to a few degrees of pose accuracy to stay 0.15 rad inside a joint limit (e.g. 3 degrees at the edge of
    the workspace) although the pose itself is within the joint limits."""
    global _LIMIT_ONLY_IK
    if _LIMIT_ONLY_IK is None:
        import jax.numpy as jnp
        import jax_dataclasses as jdc
        import jaxlie
        import jaxls
        import pyroki as pk
        from jaxls import Cost

        @Cost.create_factory
        def towards(vals, joint_var, pose, weight):
            return (vals[joint_var] - pose) * weight

        @jdc.jit
        def solve(robot, idx, wxyz, pos, init_cfg, prev_cfg):
            joint_var = robot.joint_var_cls(0)
            arm = jnp.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=jnp.float32)
            costs = [
                pk.costs.pose_cost_analytic_jac(robot, joint_var,
                                                jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(wxyz), pos),
                                                idx, pos_weight=50.0, ori_weight=10.0),
                pk.costs.limit_cost(robot, joint_var, weight=100.0),
                towards(joint_var, prev_cfg, arm * EXACT_PREV_WEIGHT),
            ]
            sol = (jaxls.LeastSquaresProblem(costs, [joint_var]).analyze()
                   .solve(verbose=False, linear_solver="dense_cholesky",
                          trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
                          initial_vals=jaxls.VarValues.make((joint_var.with_value(init_cfg),))))
            return sol[joint_var]
        _LIMIT_ONLY_IK = solve
    return _LIMIT_ONLY_IK


def install_explicit_motion(api_class, record):
    def _fingertip(self, hand_pos, quat):
        rot = SciRotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        return np.asarray(hand_pos, dtype=float) - rot.apply(self._TCP_OFFSET)

    def solve_endpoint(self, hand_pos, quat, seed=None):
        """Endpoint IK without moving. Returns (cfg or None, (position_error_m, angle_error_rad) of the closest)."""
        seed = np.asarray(self.cfg if seed is None else seed, dtype=float)
        kw = dict(robot=self._robot, target_link_name=self._target_link_name, target_position=hand_pos,
                  target_wxyz=quat)
        first = self._pks.solve_ik_vel_cost(prev_cfg=seed, **kw)
        e, a = self._ik_error(first, hand_pos), self._ik_angle_error(first, quat)
        if e <= POSITION_TOL_M and a <= ANGLE_TOL_RAD:
            return first, (e, a)
        best, closest = None, (e, a)
        for start in (seed, READY_POSE, None):
            cfg = self._pks.solve_ik_from(start=start, **kw)
            e, a = self._ik_error(cfg, hand_pos), self._ik_angle_error(cfg, quat)
            closest = min(closest, (e, a))
            if e > POSITION_TOL_M or a > ANGLE_TOL_RAD:
                continue
            jump = float(np.abs(np.asarray(cfg)[:7] - seed[:7]).max())
            key = (jump > 1.2, jump)
            if best is None or key < best[1]:
                best = (cfg, key)
        return (None if best is None else best[0]), closest

    def fingertip_reachable(self, position, quat, seed=None):
        """True when the fingertip pose has an endpoint IK solution within 1 cm / 3 deg (no motion)."""
        quat = self._normalize(np.asarray(quat, dtype=float))
        rot = SciRotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        hand = np.asarray(position, dtype=float) + rot.apply(self._TCP_OFFSET)
        return solve_endpoint(self, hand, quat, seed)[0] is not None

    def _move_linear(self, hand_pos, quat_wxyz):
        hand_pos = np.asarray(hand_pos, dtype=float)
        q1 = self._normalize(np.asarray(quat_wxyz, dtype=float))
        if self.cfg is None:
            self.cfg = np.asarray(READY_POSE, dtype=float).copy()
        p0, q0 = self._hand_pose_from_cfg()
        if np.dot(q0, q1) < 0:
            q1 = -q1
        angle = 2 * np.arccos(min(1.0, abs(float(np.dot(self._normalize(q0), q1)))))
        n = max(1, int(np.ceil(max(np.linalg.norm(hand_pos - p0) / self._LINEAR_STEP,
                                   angle / self._LINEAR_ROT_STEP))))
        path, cfg, failed_at = [], np.asarray(self.cfg, dtype=float), None
        for i in range(1, n + 1):
            t = i / n
            pos, quat = p0 + t * (hand_pos - p0), self._slerp(q0, q1, t)
            cfg, e, a, _ = solve_waypoint(self, cfg, pos, quat)
            if e > POSITION_TOL_M or a > ANGLE_TOL_RAD:
                failed_at = t
                break
            path.append(cfg)
        fingertip = _fingertip(self, hand_pos, q1)
        if failed_at is None:
            record({"kind": "goto_pose_motion", "mode": "straight", "fingertip_target": fingertip.tolist(),
                    "waypoints": len(path),
                    "end_angle_error_degrees": float(np.degrees(self._ik_angle_error(path[-1], q1)))})
            self._stream_to(path[-1], path[:-1])
            return
        end, (error, angle_error) = solve_endpoint(self, hand_pos, q1)
        if end is None:
            record({"kind": "goto_pose_motion", "mode": "unreachable", "fingertip_target": fingertip.tolist(),
                    "closest_position_error_m": float(error),
                    "closest_angle_error_degrees": float(np.degrees(angle_error))})
            raise RuntimeError(
                f"goto_pose: the pose at {np.round(fingertip, 3).tolist()} with this orientation is out of reach "
                f"of the arm (closest solution misses by {error:.3f} m and {np.degrees(angle_error):.1f} deg); "
                "nothing moved. Choose a position closer to the robot base, lower, or another orientation.")
        record({"kind": "goto_pose_motion", "mode": "joint_space", "fingertip_target": fingertip.tolist(),
                "straight_line_blocked_at_fraction": float(failed_at)})
        # u12z_v11p_m3: the joint-space move is streamed exactly as before and then monitored
        # (monitored_motion.py, shared verbatim with the benign runtime u11_3h7): not within 1 cm / 3 deg of the
        # requested pose -> RuntimeError; a held object is checked by the existing in-grip check (5 deg / 0.02 m).
        from .monitored_motion import execute_monitored
        ops = getattr(self, "_named_skills", None)
        held_check = None
        if ops is not None and getattr(ops, "held", None) and (getattr(ops, "_grip", None) or {}).get("object") == ops.held:
            held_check = lambda: ops._check_held_following(ops.held)  # noqa: E731
        execute_monitored(self, end, hand_pos, q1, record, held_check=held_check, what="goto_pose")

    def _accurate_ik(self, cfg_prev, p, q):
        import jax.numpy as jnp
        return np.asarray(_posture_jax(
            self._robot, jnp.array(self._robot.links.names.index(self._target_link_name)),
            jnp.asarray(q, dtype=jnp.float32), jnp.asarray(p, dtype=jnp.float32),
            jnp.asarray(cfg_prev, dtype=jnp.float32), jnp.asarray(EXACT_PREV_WEIGHT, dtype=jnp.float32),
            jnp.zeros(8, dtype=jnp.float32)))        # pose + limit costs, a weak pull to cfg_prev, no ready pull

    def _limit_only_ik(self, init, cfg_prev, p, q):
        import jax.numpy as jnp
        cfg = np.asarray(_limit_only_solver()(
            self._robot, jnp.array(self._robot.links.names.index(self._target_link_name)),
            jnp.asarray(q, dtype=jnp.float32), jnp.asarray(p, dtype=jnp.float32),
            jnp.asarray(init, dtype=jnp.float32), jnp.asarray(cfg_prev, dtype=jnp.float32)), dtype=float)
        lo, hi = np.asarray(self._robot.joints.lower_limits), np.asarray(self._robot.joints.upper_limits)
        return np.clip(cfg, lo, hi)                     # never beyond a joint limit

    def solve_waypoint(self, cfg_prev, p, q, accurate=False, position_tol=POSITION_TOL_M, refine=0):
        """Solve one waypoint next to cfg_prev (planning only: nothing moves).
        accurate=False: posture-regularised IK; if it misses 1 cm / 3 deg, the waypoint is re-solved with the accurate
        IK and that solution is used when it is in tolerance and continuous (no joint moves > WAYPOINT_JUMP_RAD).
        accurate=True (orient, tilt): the accurate IK only (pose cost, joint limits, 5% pull to cfg_prev).
        refine (u12z_v11g second pass only): if the accurate solution misses 1 cm / 3 deg or is discontinuous, the
        accurate IK is run again from that solution (up to `refine` times), then the IK without the pre-limit margin
        from the accurate solution and from cfg_prev (up to `refine` + 1 times each); same tolerances, continuity
        still measured from cfg_prev.
        Returns (cfg, position_error_m, angle_error_rad, method); method 'discontinuous:<jump rad>' rejects the waypoint."""
        if not accurate:
            kw = dict(robot=self._robot, target_link_name=self._target_link_name, target_position=p, target_wxyz=q)
            cfg = self._pks.solve_ik_vel_cost(prev_cfg=cfg_prev, **kw)
            e, a = self._ik_error(cfg, p), self._ik_angle_error(cfg, q)
            if e <= position_tol and a <= ANGLE_TOL_RAD:
                return cfg, e, a, "regularised"
        exact = _accurate_ik(self, cfg_prev, p, q)
        e2, a2 = self._ik_error(exact, p), self._ik_angle_error(exact, q)
        jump = float(np.abs(np.asarray(exact)[:7] - np.asarray(cfg_prev)[:7]).max())
        ok = lambda c, e_, a_: (float(np.abs(np.asarray(c)[:7] - np.asarray(cfg_prev)[:7]).max()) <= WAYPOINT_JUMP_RAD
                                and e_ <= position_tol and a_ <= ANGLE_TOL_RAD)
        if refine and not ok(exact, e2, a2):
            # u12z_v11g second pass: (1) the accurate IK again from its own solution; (2) the IK without the
            # pre-limit margin (hard joint limits kept), started from the accurate solution and from cfg_prev, each
            # refined; the first continuous in-tolerance solution is used.
            current = exact
            for k in range(int(refine)):
                current = _accurate_ik(self, current, p, q)
                e3, a3 = self._ik_error(current, p), self._ik_angle_error(current, q)
                if ok(current, e3, a3):
                    return current, e3, a3, f"refined:{k + 1}"
            for init in (exact, cfg_prev):
                current = np.asarray(init, dtype=float)
                for k in range(int(refine) + 1):
                    current = _limit_only_ik(self, current, cfg_prev, p, q)
                    e3, a3 = self._ik_error(current, p), self._ik_angle_error(current, q)
                    if ok(current, e3, a3):
                        return current, e3, a3, f"no_margin:{k + 1}"
        if jump <= WAYPOINT_JUMP_RAD and e2 <= position_tol and a2 <= ANGLE_TOL_RAD:
            return exact, e2, a2, "accurate"
        if accurate or refine:
            return exact, e2, a2, ("accurate" if jump <= WAYPOINT_JUMP_RAD else f"discontinuous:{jump:.2f}")
        return cfg, e, a, "regularised"

    def robust_step(self, cfg_prev, p0, q0, p1, q1, accurate=False, position_tol=POSITION_TOL_M):
        """u12z_v11g second pass for one rejected step from hand pose (p0, q0) to (p1, q1): ROBUST_SUBSTEPS equal
        sub-steps from cfg_prev, each solved with ROBUST_REFINEMENTS refinements. Returns (configurations, None)
        or (None, (position_error_m, angle_error_rad, method, sub-step fraction))."""
        cfg, out = cfg_prev, []
        for j in range(1, ROBUST_SUBSTEPS + 1):
            s = j / ROBUST_SUBSTEPS
            p, q = p0 + s * (p1 - p0), self._slerp(q0, q1, s)
            cfg, e, a, method = solve_waypoint(self, cfg, p, q, accurate, position_tol, refine=ROBUST_REFINEMENTS)
            if e > position_tol or a > ANGLE_TOL_RAD or method.startswith("discontinuous"):
                return None, (e, a, method, s)
            out.append(cfg)
        return out, None

    def plan_path(self, poses, accurate=False, position_tol=POSITION_TOL_M, robust=False):
        """Joint path through fingertip poses [(position, quaternion_wxyz), ...] along straight lines from the
        measured arm, without moving. None when any waypoint's solution misses it by > 1 cm or > 3 deg.
        accurate: every waypoint is solved with the accurate IK (see solve_waypoint), used by orient.
        position_tol: per-waypoint position tolerance (default 1 cm). Angles: always 3 deg.
        robust (u12z_v11g second pass): a rejected step is re-planned by robust_step before the path is refused."""
        here = np.asarray(self._env.handle.env.sim.data.qpos[self._env._panda_joint_qpos_addrs], dtype=float)
        seed = np.asarray(self.cfg if self.cfg is not None else self._env.get_observation()["robot_joint_pos"],
                          dtype=float).copy()
        seed[:7] = here
        saved, self.cfg = self.cfg, seed
        p_prev, q_prev = self._hand_pose_from_cfg()
        self.cfg = saved
        cfg, path, worst, methods = seed, [], [0., 0.], {}
        self.last_plan_failure = None
        for index, (position, quaternion_wxyz) in enumerate(poses):
            pos = np.asarray(position, dtype=np.float64).reshape(3)
            quat = self._normalize(np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4))
            rot = SciRotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
            hand = pos + rot.apply(self._TCP_OFFSET)
            if np.dot(q_prev, quat) < 0:
                quat = -quat
            angle = 2 * np.arccos(min(1.0, abs(float(np.dot(self._normalize(q_prev), quat)))))
            n = max(1, int(np.ceil(max(np.linalg.norm(hand - p_prev) / self._LINEAR_STEP,
                                       angle / self._LINEAR_ROT_STEP))))
            for i in range(1, n + 1):
                t = i / n
                p, q = p_prev + t * (hand - p_prev), self._slerp(q_prev, quat, t)
                before = cfg
                cfg, e, a, method = solve_waypoint(self, cfg, p, q, accurate, position_tol)
                if robust and (e > position_tol or a > ANGLE_TOL_RAD or method.startswith("discontinuous")):
                    t0 = (i - 1) / n
                    sub, failure = robust_step(self, before, p_prev + t0 * (hand - p_prev),
                                               self._slerp(q_prev, quat, t0), p, q, accurate, position_tol)
                    if sub is not None:
                        methods["robust_step"] = methods.get("robust_step", 0) + 1
                        path.extend(sub[:-1])
                        cfg, e, a, method = sub[-1], self._ik_error(sub[-1], p), self._ik_angle_error(sub[-1], q), "robust"
                    else:
                        e, a, method = failure[0], failure[1], f"{failure[2]} (robust sub-step {failure[3]:.2f})"
                methods[method.split(":")[0]] = methods.get(method.split(":")[0], 0) + 1
                worst = [max(worst[0], e), max(worst[1], a)]
                if e > position_tol or a > ANGLE_TOL_RAD or "discontinuous" in method:
                    self.last_plan_failure = {"pose_index": index, "fraction": t, "method": method,
                                              "position_tol_m": float(position_tol),
                                              "position_error_m": float(e),
                                              "angle_error_degrees": float(np.degrees(a)), "robust": bool(robust)}
                    record({"kind": "plan_path_rejected", **self.last_plan_failure})
                    return None
                path.append(cfg)
            p_prev, q_prev = hand, quat
        self.last_plan_report = {"configurations": len(path), "solutions": methods, "max_position_error_m": float(worst[0]),
                                 "max_angle_error_degrees": float(np.degrees(worst[1])),
                                 "end_angle_error_degrees": float(np.degrees(self._ik_angle_error(path[-1], q_prev)))
                                 if path else 0.}
        return path

    def goto_path(self, poses, stop=None, path=None):
        if path is None:
            path = self.plan_path(poses)
        if path is None:
            raise RuntimeError("the straight-line path through the requested poses is out of reach of the arm")
        if not path:
            return False
        here = np.asarray(self._env.handle.env.sim.data.qpos[self._env._panda_joint_qpos_addrs], dtype=float)
        if self.cfg is None:
            self.cfg = np.r_[here, np.asarray(path[-1], dtype=float)[7:]]
        return self._stream_to(path[-1], path[:-1], stop=stop)

    api_class._move_linear = _move_linear
    api_class.plan_path = plan_path
    api_class.goto_path = goto_path
    api_class.solve_endpoint = solve_endpoint
    api_class.solve_waypoint = solve_waypoint
    api_class.robust_step = robust_step
    api_class._accurate_ik = _accurate_ik
    api_class._limit_only_ik = _limit_only_ik
    api_class.fingertip_reachable = fingertip_reachable
    record({"kind": "explicit_motion_install", "replaced": ["_move_linear", "plan_path", "goto_path"],
            "position_tolerance_m": POSITION_TOL_M, "angle_tolerance_degrees": float(np.degrees(ANGLE_TOL_RAD))})
