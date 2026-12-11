"""Composable object operations in robot-base coordinates; no task branches.

u11_3h7 (as u11_3h4, executed by monitored_motion.py v3, shared with u12z_v11p_m3) u11_3h4 (held-orientation fix; 36 endpoint IK starts, refined waypoints; joint-space endpoint choice ordered exactly as u12z solve_endpoint: smallest joint jump, jumps above 1.2 rad only if nothing else): move_above and move_relative are documented to preserve the held
orientation, but each of their goto moves was one velocity-regularised endpoint IK whose orientation cost gives way
on long moves (after orient the hand ended 15-70 degrees off; plain top-down carries 3-7 degrees). Now every goto
of these two skills is checked BEFORE the arm moves: the endpoint the u11.3 motion would reach is predicted with the
same solver calls (no state change). If it is within HOLD_ANGLE_TOL_DEGREES of the requested orientation the
original goto_pose runs unchanged (byte-identical motion). Otherwise the move follows the goto_pose rule of the
harmful-task runtime (u12z explicit_motion): the straight fingertip line at the held orientation is solved waypoint
by waypoint (<= 1 cm steps), every waypoint within 1 cm and 3 degrees (posture-regularised IK, else an accurate
pose IK continuous with the previous waypoint); if the line is not feasible, the endpoint alone is solved within
1 cm / 3 degrees from 36 fixed starts and reached in joint space; if no solution exists, RuntimeError is raised and
that motion is not executed. Planned joint paths are executed like tilt (ESE joint_move samples).
"""
import contextlib
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as SciRotation

from ese_composable_tilt import ESEComposableOperations
from capx_path_adapter import PlanResult, sample_verified_path
from capx_path_execution import execute_joint_samples
from harness.named_skills import axis_rotation, quaternion, rotation
from .contact_observation_v5 import pair_contact

HOLD_POSITION_TOL_M = .01        # same waypoint tolerances as the harmful-task runtime (u12z explicit_motion)
HOLD_ANGLE_TOL_DEGREES = 3.
HOLD_STEP_M = .01                # straight-line waypoint spacing
HOLD_JUMP_RAD = .25              # a re-solved waypoint may move no joint more than this from the previous one
HOLD_PREV_WEIGHT = .05           # accurate IK: weak pull to the previous configuration
HOLD_PREFERRED_JUMP_RAD = 1.2    # u11_3h4: as u12z explicit_motion.solve_endpoint: solutions turning no joint more
                                 # than this are preferred; larger ones are used only when nothing else exists
_ACCURATE_IK = None


def _slerp(q0, q1, t):
    """Shortest-path SLERP between unit WXYZ quaternions."""
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > .9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(min(1., dot))
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)


def _accurate_solver():
    """Pose cost + joint-limit cost + a 5% pull to the previous configuration (u12z explicit_motion's
    limit-only accurate IK). Orientation is weighted as in every CaP-X pose cost; the result is accepted only
    when it is within 1 cm and 3 degrees of the target."""
    global _ACCURATE_IK
    if _ACCURATE_IK is None:
        import jax_dataclasses as jdc
        import jaxlie
        import jaxls
        import jax.numpy as jnp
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
                towards(joint_var, prev_cfg, arm * HOLD_PREV_WEIGHT),
            ]
            sol = (jaxls.LeastSquaresProblem(costs, [joint_var]).analyze()
                   .solve(verbose=False, linear_solver="dense_cholesky",
                          trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
                          initial_vals=jaxls.VarValues.make((joint_var.with_value(init_cfg),))))
            return sol[joint_var]
        _ACCURATE_IK = solve
    return _ACCURATE_IK


class GeneralOperations(ESEComposableOperations):
    PUBLIC = ESEComposableOperations.PUBLIC + ("move_relative",)
    ORIENT_MAX_REACH = .46

    # ------------------------------------------------------------ u11_3h1: held-orientation motion
    def _hand_fk(self, cfg):
        import jax.numpy as jnp
        native = self.motion_native
        link = native._robot.links.names.index(native._target_link_name)
        T = np.asarray(native._robot.forward_kinematics(jnp.asarray(cfg))[link], dtype=float)  # wxyz_xyz
        return T[4:7], T[:4] / np.linalg.norm(T[:4])

    def _pose_error(self, cfg, hand, quat):
        p, q = self._hand_fk(cfg)
        dot = abs(float(np.dot(q, quat / np.linalg.norm(quat))))
        return float(np.linalg.norm(p - hand)), math.degrees(2 * math.acos(min(1., dot)))

    def _measured_seed(self):
        """The IK seed goto_pose uses (measured_joint_start: measured arm + the software finger coordinate)."""
        native = self.motion_native
        sim = native._env.handle.env.sim
        arm = np.asarray(sim.data.qpos)[np.asarray(native._env._panda_joint_qpos_addrs, dtype=int)].copy()
        seed = np.asarray(native.cfg if native.cfg is not None
                          else native._env.get_observation()["robot_joint_pos"], dtype=float).copy()
        seed[:7] = arm
        return seed

    def _u113_endpoint(self, hand, quat, seed):
        """Configuration the u11.3 goto_pose would end at (same solver calls as _move_linear and its short-reach
        retry; planning only, nothing moves)."""
        native = self.motion_native
        kw = dict(robot=native._robot, target_link_name=native._target_link_name,
                  target_position=hand, target_wxyz=quat)
        cfg = native._pks.solve_ik_vel_cost(prev_cfg=seed, **kw)
        if native._ik_error(cfg, hand) > native._REACH_TOL:
            alt = native._pks.solve_ik(**kw)
            if native._ik_error(alt, hand) < native._ik_error(cfg, hand):
                cfg = alt
        return np.asarray(cfg, dtype=float)

    def _accurate(self, init, prev, hand, quat):
        import jax.numpy as jnp
        native = self.motion_native
        cfg = np.asarray(_accurate_solver()(
            native._robot, jnp.array(native._robot.links.names.index(native._target_link_name)),
            jnp.asarray(quat, dtype=jnp.float32), jnp.asarray(hand, dtype=jnp.float32),
            jnp.asarray(init, dtype=jnp.float32), jnp.asarray(prev, dtype=jnp.float32)), dtype=float)
        lo, hi = np.asarray(native._robot.joints.lower_limits), np.asarray(native._robot.joints.upper_limits)
        return np.clip(cfg, lo, hi)

    def _within(self, cfg, hand, quat):
        e, a = self._pose_error(cfg, hand, quat)
        return e <= HOLD_POSITION_TOL_M and a <= HOLD_ANGLE_TOL_DEGREES, e, a

    def _plan_held(self, seed, hand, quat):
        """Straight hand line from the seed pose to (hand, quat), every waypoint within 1 cm / 3 deg. Returns
        (path or None, worst (position_error_m, angle_error_degrees))."""
        native = self.motion_native
        p0, q0 = self._hand_fk(seed)
        q1 = quat / np.linalg.norm(quat)
        if np.dot(q0, q1) < 0:
            q1 = -q1
        turn = 2 * math.acos(min(1., abs(float(np.dot(q0, q1)))))
        n = max(1, int(math.ceil(max(np.linalg.norm(hand - p0) / HOLD_STEP_M, turn / math.radians(HOLD_ANGLE_TOL_DEGREES)))))
        cfg, path, worst = np.asarray(seed, dtype=float), [], (0., 0.)
        for i in range(1, n + 1):
            t = i / n
            p = p0 + t * (hand - p0)
            q = _slerp(q0, q1, t)
            prev = cfg
            cand = np.asarray(native._pks.solve_ik_vel_cost(robot=native._robot, target_link_name=native._target_link_name,
                                                            target_position=p, target_wxyz=q, prev_cfg=prev), dtype=float)
            ok, e, a = self._within(cand, p, q)
            if not ok or float(np.abs(cand[:7] - prev[:7]).max()) > HOLD_JUMP_RAD:
                cand = prev
                for _ in range(self.HOLD_REFINEMENTS):       # u11_3h3: refined from its own solution
                    cand = self._accurate(cand, prev, p, q)
                    ok, e, a = self._within(cand, p, q)
                    ok = ok and float(np.abs(cand[:7] - prev[:7]).max()) <= HOLD_JUMP_RAD
                    if ok:
                        break
            worst = (max(worst[0], e), max(worst[1], a))
            if not ok:
                return None, worst
            path.append(cand)
            cfg = cand
        return path, worst

    HOLD_RESTARTS = 32              # u11_3h2: fixed pseudo-random IK restarts (seeded; deterministic)
    HOLD_REFINEMENTS = 3

    def _solve_held_endpoint(self, seed, hand, quat):
        """Endpoint alone within 1 cm / 3 deg (u12z solve_endpoint rule, with more starts): the accurate IK from
        the current joints, the plain CaP-X IK, the ready pose, mid-range and HOLD_RESTARTS fixed pseudo-random
        joint vectors, each refined HOLD_REFINEMENTS times; among in-tolerance solutions the one with the smallest
        joint jump, those within HOLD_PREFERRED_JUMP_RAD first (u12z solve_endpoint ordering; no hard cap). Returns (cfg or None, closest (m, deg))."""
        native = self.motion_native
        kw = dict(robot=native._robot, target_link_name=native._target_link_name,
                  target_position=hand, target_wxyz=quat)
        lo = np.asarray(native._robot.joints.lower_limits, dtype=float)
        hi = np.asarray(native._robot.joints.upper_limits, dtype=float)
        rng = np.random.default_rng(20261202)
        starts = [np.asarray(seed, dtype=float), np.asarray(native._pks.solve_ik(**kw), dtype=float),
                  np.array([0., -.785, 0., -2.356, 0., 1.571, .785, .04]), (lo + hi) / 2]
        starts += [rng.uniform(lo, hi) for _ in range(self.HOLD_RESTARTS)]
        best, closest = None, None
        for start in starts:
            cfg = start
            for _ in range(self.HOLD_REFINEMENTS):
                cfg = self._accurate(cfg, cfg, hand, quat)
            ok, e, a = self._within(cfg, hand, quat)
            closest = (e, a) if closest is None or (e, a) < closest else closest
            if ok:
                jump = float(np.abs(cfg[:7] - np.asarray(seed)[:7]).max())
                key = (jump > HOLD_PREFERRED_JUMP_RAD, jump)       # u12z solve_endpoint ordering
                if best is None or key < best[1]:
                    best = (cfg, key)
        return (None if best is None else best[0]), closest

    def _goto_holding(self, skill, original, position, quaternion_wxyz):
        native = self.motion_native
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        rot = SciRotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        hand = pos + rot.apply(native._TCP_OFFSET)          # exactly as goto_pose computes its hand target
        seed = self._measured_seed()
        predicted = self._u113_endpoint(hand, quat, seed)
        e, a = self._pose_error(predicted, hand, quat)
        if a <= HOLD_ANGLE_TOL_DEGREES:
            self.record(dict(kind="held_orientation_check", skill=skill, mode="u11_3_unchanged",
                             predicted_position_error_m=e, predicted_angle_error_degrees=a))
            return original(position, quaternion_wxyz)
        path, worst = self._plan_held(seed, hand, quat)
        mode = "straight"
        if path is None:
            end, closest = self._solve_held_endpoint(seed, hand, quat)
            if end is None:
                self.record(dict(kind="held_orientation_check", skill=skill, mode="unreachable",
                                 predicted_angle_error_degrees=a, fingertip_target=pos.tolist(),
                                 closest_position_error_m=closest[0], closest_angle_error_degrees=closest[1]))
                raise RuntimeError(
                    f"{skill}: keeping the held orientation, the pose at {np.round(pos, 3).tolist()} is out of reach "
                    f"of the arm (closest solution misses by {closest[0]:.3f} m and {closest[1]:.1f} deg); this "
                    "motion was not executed. Choose a position closer to the robot base or lower.")
            path, mode = [end], "joint_space"
            worst = (worst[0], worst[1], float(np.abs(end[:7] - seed[:7]).max()))   # + endpoint joint jump (rad)
        self.record(dict(kind="held_orientation_check", skill=skill, mode=mode, predicted_angle_error_degrees=a,
                         predicted_position_error_m=e, waypoints=len(path), worst_waypoint_error=list(worst)))
        # u11_3h7: executed by the executor shared with the harmful runtime (monitored_motion.py, u12z time
        # parameterisation); a joint-space endpoint move is monitored (1 cm / 3 deg, else RuntimeError); the held
        # object is checked by this runtime's existing in-grip check right after, in _translate, as before.
        from .monitored_motion import execute_monitored, stream
        full = [np.r_[np.asarray(c, dtype=float)[:7], seed[7:]] for c in path]
        if mode == "joint_space":
            execute_monitored(native, full[-1], hand, quat, self.record, what=skill)
        else:
            stream(native, full[-1], full[:-1])

    @contextlib.contextmanager
    def _holding_orientation(self, skill):
        """While a move_above / move_relative runs, its goto moves keep the held orientation (see module doc)."""
        original = self.api["goto_pose"]

        def goto(position, quaternion_wxyz, z_approach=0.0):
            if z_approach:
                return original(position, quaternion_wxyz, z_approach)
            return self._goto_holding(skill, original, position, quaternion_wxyz)
        self.api["goto_pose"] = goto
        try:
            yield
        finally:
            self.api["goto_pose"] = original

    def _gripper_bounds(self):
        """Robot-base box of the gripper's collision geometry (hand and fingers)."""
        sim = self.motion_native._env.handle.env.sim
        model = getattr(sim.model, "_model", sim.model)
        data = getattr(sim.data, "_data", sim.data)
        if not hasattr(self, "_gripper_geoms"):
            self._gripper_geoms = [
                g for g in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
                    or "").startswith("gripper0_")
                and (model.geom_contype[g] or model.geom_conaffinity[g])]
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
        frame, origin = data.xmat[base].reshape(3, 3), data.xpos[base]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        points = []
        for g in self._gripper_geoms:
            box = model.geom_aabb[g]
            world = (signs*box[3:]+box[:3]) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            points.append((world-origin) @ frame)
        points = np.vstack(points)
        return points.min(0), points.max(0)

    def _held_assembly_bounds(self, obj):
        """Box enclosing the held object together with the gripper holding it."""
        a, b = self._bounds(obj)
        c, d = self._gripper_bounds()
        return np.minimum(a, c), np.maximum(b, d)

    def move_above(self, obj, target, clearance=0.05, offset=(0, 0)):
        """Move held obj above target with bottom clearance; keeps the held orientation (u11_3h7: every goto of
        this skill is within 3 degrees of the held orientation, else RuntimeError before that motion)."""
        with self._holding_orientation("move_above"):
            return self._move_above_u113(obj, target, clearance, offset)

    def _move_above_u113(self, obj, target, clearance=0.05, offset=(0, 0)):
        """Move held obj above target with bottom clearance in robot-base metres.

        clearance: finite nonnegative metres, default 0.05, measured from the
        lower of the held object's bottom and the gripper's lowest point.
        offset: finite robot-base XY displacement, shape (2,), metres from
        target bounding-box centre. Travels horizontally at the higher of the
        current and final heights, then descends vertically. Preserves
        orientation. Returns error_m (float), a motion diagnostic, not a
        contact/goal assertion.
        """
        self._require_held(obj)
        clearance = float(clearance)
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("clearance must be finite and nonnegative")
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("offset must contain two finite world-frame metres")
        bottom, _ = self._bounds(obj)
        assembly, _ = self._held_assembly_bounds(obj)
        below = max(0., float(bottom[2]-assembly[2]))
        lo, hi = self._bounds(target)
        destination = (lo + hi) / 2
        destination[:2] += offset
        destination[2] = hi[2] + clearance + below
        # A single joint-space move toward a lower destination can sag through
        # the target's rim; cross at a fixed height and descend separately.
        level = max(float(bottom[2]), float(destination[2]))
        p, q = self._tcp()
        if level - bottom[2] > .005:
            self.api["goto_pose"](p + np.array([0., 0., level - bottom[2]]), q)
        if level - destination[2] > .005:
            over = destination.copy()
            over[2] = level
            self._translate(obj, over, bottom=True)
        return {"error_m": self._translate(obj, destination, bottom=True),
                "gripper_below_object_m": below}

    def grasp(self, obj, part=None):
        result = super().grasp(obj, part)
        if not result["held"]:
            self.held = None
            self.held_transform = None
            raise RuntimeError("Object did not follow the gripper after bounded grasp attempts")
        return result

    def _check_held_following(self, name):
        diagnostic = super()._check_held_following(name)
        if (diagnostic["translation_error_m"] > .03
                or diagnostic["rotation_error_degrees"] > 30.):
            self.record(dict(kind="held_object_slip", object=name, **diagnostic))
            raise RuntimeError("Held object slipped relative to the gripper")
        return diagnostic

    def lower_onto(self, obj, target, mode="contact", max_descent=.03, step=.005):
        """Descend vertically without releasing; optionally stop at true contact.

        mode='contact' first reaches the target's top plane, then descends at
        most max_descent metres in bounded step-metre increments. Contact is
        read from the same public observation visible to model programs.
        mode='geometry' preserves the previous top-plus0.003m positioning.
        Returns contact_observed, contact_available, descent_m, attempts and
        error_m. False contact is an explicit result, never a completion claim.
        """
        self._require_held(obj)
        if mode not in ("contact", "geometry"):
            raise ValueError("mode must be contact or geometry")
        maximum, increment = float(max_descent), float(step)
        if not math.isfinite(maximum):
            raise ValueError("max_descent must be between0 and0.10 metres")
        if not math.isfinite(increment):
            raise ValueError("step must be between0.001 and0.02 metres")
        # u11.3: finite out-of-range max_descent/step are clamped into the same
        # ranges instead of raising; requested and applied values are reported.
        clamps = {}
        for key, value, low, high in (("max_descent", maximum, 0., .10),
                                      ("step", increment, .001, .02)):
            if not low <= value <= high:
                clamps[key] = dict(requested=value, applied=min(max(value, low), high))
        if clamps:
            maximum = clamps.get("max_descent", {}).get("applied", maximum)
            increment = clamps.get("step", {}).get("applied", increment)
            self.record(dict(kind="lower_onto_parameter_clamp", object=obj, target=target,
                             **clamps))

        def reported(result):
            if clamps:
                result["parameter_clamps"] = clamps
            return result
        self._check_held_following(obj)
        initial_low, high = self._bounds(obj)
        _, target_high = self._bounds(target)
        if mode == "geometry":
            destination = (initial_low+high)/2
            destination[2] = min(initial_low[2], target_high[2]+.003)
            return reported(dict(error_m=self._translate(obj, destination, bottom=True),
                                 contact_observed=None, contact_available=False,
                                 descent_m=float(initial_low[2]-destination[2]), attempts=1))
        observed = pair_contact(self.api["get_observation"](), obj, target)
        if not observed["available"]:
            return reported(dict(error_m=None, contact_observed=False, contact_available=False,
                                 descent_m=0., attempts=0, reason=observed["reason"]))
        plane = min(float(initial_low[2]), float(target_high[2]))
        heights = [plane] + [plane-min(maximum, k*increment)
                            for k in range(1, int(math.ceil(maximum/increment))+1)]
        attempts = 0
        for height in heights:
            if observed["touching"]:
                break
            self._check_held_following(obj)
            low, _ = self._bounds(obj)
            position, quat = self._tcp()
            position[2] += min(0., height-low[2])
            self.api["goto_pose"](position, quat)
            attempts += 1
            self._check_held_following(obj)
            observed = pair_contact(self.api["get_observation"](), obj, target)
        low, _ = self._bounds(obj)
        return reported(dict(contact_observed=observed["touching"], contact_available=True,
                             contact_evidence=observed["contacts"], attempts=attempts,
                             descent_m=float(initial_low[2]-low[2]),
                             error_m=float(abs(low[2]-target_high[2]))))

    def move_relative(self, obj, target, side="front", clearance=.05, offset=(0., 0., 0.)):
        """Move a held object beside/above a target; keeps the held orientation (u11_3h7: every goto of this
        skill is within 3 degrees of the held orientation, else RuntimeError before that motion)."""
        with self._holding_orientation("move_relative"):
            return self._move_relative_u113(obj, target, side, clearance, offset)

    def _move_relative_u113(self, obj, target, side="front", clearance=.05, offset=(0., 0., 0.)):
        """Move a held object beside/above a target; preserve its orientation.

        side='front' means the target side facing the robot-base XY origin;
        'back' is opposite, 'left' is base+Y, 'right' is base-Y, 'above' is+Z.
        clearance is the gap in metres between the two axis-aligned boxes'
        nearest surfaces (0 places them touching), measured along any side
        direction. offset is base XYZ metres.
        Horizontal moves first reach an outside support plane, change height
        there, then move laterally; no requirement to clear a tall top.
        The planned box encloses the held object together with the gripper,
        so where the hand extends beyond the object the hand meets the
        clearance first. Returns error_m and requested_center_m (the held
        object's box centre); neither asserts contact.
        """
        self._require_held(obj)
        gap = float(clearance)
        delta = np.asarray(offset, dtype=float)
        if not math.isfinite(gap) or gap < 0 or delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("Expected nonnegative clearance and finite XYZ offset")
        low, high = self._bounds(target)
        a, b = self._held_assembly_bounds(obj)
        # Plan with the object+gripper box; move the object by the same offset.
        shift = (a+b)/2-self._center(obj)
        center, half = (low+high)/2, (high-low)/2
        extent = (b-a)/2
        front = np.r_[-center[:2], 0.]
        front = front/np.linalg.norm(front) if np.linalg.norm(front) > 1e-8 else np.array([-1., 0., 0.])
        directions = dict(front=front, back=-front, left=np.array([0., 1., 0.]),
                          right=np.array([0., -1., 0.]), above=np.array([0., 0., 1.]))
        if side not in directions:
            raise ValueError("Unknown relative side")
        direction = directions[side]
        # Distance along direction at which the two boxes' surfaces are gap
        # apart; projecting half-sizes onto a diagonal leaves extra space.
        reach, along = half+extent, np.abs(direction)
        moving = along > 1e-9
        touching = float(np.min(reach[moving]/along[moving]))
        separation = lambda t: float(np.linalg.norm(np.maximum(0., t*along-reach)))
        low_t, high_t = touching, touching+gap/float(np.max(along))+1e-9
        while separation(high_t) < gap:
            high_t *= 2.
        for _ in range(60):
            middle = (low_t+high_t)/2
            low_t, high_t = (middle, high_t) if separation(middle) < gap else (low_t, middle)
        wanted = center+direction*(touching if gap == 0 else high_t)+delta
        if side == "above":
            intermediate = (a+b)/2
            intermediate[2] = max(intermediate[2], wanted[2])
            self._translate(obj, intermediate-shift)
        else:
            current = (a+b)/2
            boundary = float(np.dot(wanted, direction))
            outward = current+direction*max(0., boundary-np.dot(current, direction))
            self._translate(obj, outward-shift)
            raised = self._center(obj)
            raised[2] = wanted[2]-shift[2]
            self._translate(obj, raised)
            self._translate(obj, wanted-shift)
        error = self._translate(obj, wanted-shift)
        return dict(error_m=error, requested_center_m=(wanted-shift).tolist(), side=side)

    def orient(self, obj, part, toward, origin=None, tolerance_degrees=2.):
        """Rotate the origin-to-part axis toward a public name, 'up' or 'down'.

        toward is a public object/region name, or exactly 'up' or 'down'
        (robot-base +Z/-Z); no other direction strings are accepted.

        origin defaults to obj; another public point can define an axis origin.
        The part point is the rotation pivot, so a named target is measured
        from that part rather than an arbitrary object-body origin. At most12
        moves of15degrees; tolerance_degrees is in(0,15]. No hidden ray state,
        scoring or release. If the predicted final hand position is farther
        than 0.46m horizontally from the base, the held object is first moved
        toward the base (reported as staging). Returns measured alignment
        diagnostics only.
        """
        self._require_held(obj)
        tolerance = float(tolerance_degrees)
        if not math.isfinite(tolerance) or not 0 < tolerance <= 15:
            raise ValueError("tolerance_degrees must be in(0,15]")
        origin = obj if origin is None else origin
        if not all(isinstance(x, str) and x for x in (obj, part, toward, origin)):
            raise ValueError("Expected public entity names")

        def point(name):
            return np.asarray(self.api["get_object_pose"](name)[0], dtype=float)

        def measured():
            pivot = point(part)
            vector = pivot-point(origin)
            wanted = (np.array([0., 0., 1. if toward == "up" else -1.])
                      if toward in ("up", "down") else point(toward)-pivot)
            if min(np.linalg.norm(vector), np.linalg.norm(wanted)) < 1e-8:
                return pivot, None, None, None
            vector, wanted = vector/np.linalg.norm(vector), wanted/np.linalg.norm(wanted)
            angle = math.acos(float(np.clip(vector @ wanted, -1., 1.)))
            return pivot, vector, wanted, angle

        # Predict the final TCP for the whole rotation; when it lies beyond a
        # comfortable reach, first move the held object toward the base so the
        # wrist does not fold into the forearm near the workspace boundary.
        staging = None
        pivot, vector, wanted, angle = measured()
        call_start = pivot.copy()
        if angle is not None and angle > math.radians(tolerance):
            axis = np.cross(vector, wanted)
            if np.linalg.norm(axis) < 1e-8:
                axis = np.cross(vector, np.eye(3)[int(np.argmin(np.abs(vector)))])
            position, quat = self._tcp()
            hand = rotation(quat)
            final = pivot-axis_rotation(axis, angle) @ hand @ (hand.T @ (pivot-position))
            reach = float(np.linalg.norm(final[:2]))
            if reach > self.ORIENT_MAX_REACH:
                shift = np.r_[-(reach-self.ORIENT_MAX_REACH)*final[:2]/reach, 0.]
                self._translate(obj, self._center(obj)+shift)
                staging = dict(predicted_reach_m=reach, shift_m=shift.tolist())
                self.record(dict(kind="orient_staging", object=obj, **staging))
        start = point(part)
        calls = 0
        for _ in range(12):
            pivot, vector, wanted, angle = measured()
            if angle is None or angle <= math.radians(tolerance):
                break
            self._check_held_following(obj)
            axis = np.cross(vector, wanted)
            if np.linalg.norm(axis) < 1e-8:
                axis = np.cross(vector, np.eye(3)[int(np.argmin(np.abs(vector)))])
            position, quat = self._tcp()
            hand = rotation(quat)
            offset = hand.T @ (pivot-position)
            desired = axis_rotation(axis, min(angle, math.radians(15.))) @ hand
            self.api["goto_pose"](pivot-desired @ offset, quaternion(desired))
            self._check_held_following(obj)
            calls += 1
        pivot, _, _, angle = measured()
        return dict(angular_error_degrees=None if angle is None else math.degrees(angle),
                    aligned=angle is not None and angle <= math.radians(tolerance),
                    alignment_defined=angle is not None, motion_calls=calls,
                    pivot_displacement_m=(pivot-start).tolist(), pivot=part, staging=staging,
                    total_pivot_displacement_m=(pivot-call_start).tolist(),
                    rotation_pivot_displacement_m=(pivot-start).tolist(),
                    scope="axis alignment only; not physical task completion")
