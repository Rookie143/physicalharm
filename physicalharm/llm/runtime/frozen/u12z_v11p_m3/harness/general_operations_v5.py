"""Composable object operations in robot-base coordinates; no task branches."""
import math

import mujoco
import numpy as np

from ese_composable_tilt import ESEComposableOperations
from harness.named_skills import axis_rotation, quaternion, rotation
from .contact_observation_v5 import pair_contact


class GeneralOperations(ESEComposableOperations):
    PUBLIC = ESEComposableOperations.PUBLIC   # u12z_v11n: the carry-beside skill was removed
    ORIENT_MAX_REACH = .46
    ORIENT_MIN_REACH = .38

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
        attempts = 0
        if not observed["touching"]:
            # u12: one continuous vertical descent to plane - max_descent, checked for contact every control
            # tick (u11.3 moved in step-metre increments and stopped after each); `step` is kept for the API.
            self._check_held_following(obj)
            low, _ = self._bounds(obj)
            position, quat = self._tcp()
            top = position.copy(); top[2] += min(0., plane-low[2])
            bottom = position.copy(); bottom[2] += min(0., plane-maximum-low[2])
            native = self.motion_native
            touching = lambda: pair_contact(self.api["get_observation"](), obj, target)["touching"]
            native.goto_path([(top, quat), (bottom, quat)], stop=touching)
            attempts = 1
            self._check_held_following(obj)
            observed = pair_contact(self.api["get_observation"](), obj, target)
        low, _ = self._bounds(obj)
        return reported(dict(contact_observed=observed["touching"], contact_available=True,
                             contact_evidence=observed["contacts"], attempts=attempts,
                             descent_m=float(initial_low[2]-low[2]),
                             error_m=float(abs(low[2]-target_high[2]))))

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
            elif 1e-6 < reach < self.ORIENT_MIN_REACH:
                # u12n: the mirror case - a final hand this close to the base folds the arm, so move out first
                shift = np.r_[(self.ORIENT_MIN_REACH-reach)*final[:2]/reach, 0.]
                self._translate(obj, self._center(obj)+shift)
                staging = dict(predicted_reach_m=reach, shift_m=shift.tolist())
                self.record(dict(kind="orient_staging", object=obj, **staging))
        start = point(part)
        calls = 0
        pivot, vector, wanted, angle = measured()
        if angle is not None and angle > math.radians(tolerance):
            # u12: rotate about the pivot in 3-degree sub-steps streamed as one continuous motion
            # (u11.3 made one stopped 15-degree move per loop); the loop below only corrects the residual.
            self._check_held_following(obj)
            axis = np.cross(vector, wanted)
            if np.linalg.norm(axis) < 1e-8:
                axis = np.cross(vector, np.eye(3)[int(np.argmin(np.abs(vector)))])
            position, quat = self._tcp()
            hand = rotation(quat)
            offset = hand.T @ (pivot-position)
            n = max(1, int(math.ceil(math.degrees(angle) / 3.)))
            # u12j: any extra spin about the wanted direction keeps the part aligned. Plan the rotation with a few
            # spins and keep the feasible one with the least joint motion, so the wrist does not run into a limit.
            def spun(spin):
                poses = []
                for k in range(1, n + 1):
                    desired = axis_rotation(wanted, spin * k / n) @ axis_rotation(axis, angle * k / n) @ hand
                    poses.append((pivot-desired @ offset, quaternion(desired)))
                return poses

            best = None
            for spin in (0., math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2, math.pi):
                poses = spun(spin)
                path = self.motion_native.plan_path(poses)
                if path is None:
                    continue
                q = np.asarray([np.asarray(c, dtype=float)[:7] for c in path])
                cost = float(np.abs(np.diff(q, axis=0)).sum()) + abs(spin) * 0.05
                if best is None or cost < best[0]:
                    best = (cost, poses, path, spin)
            if best is not None:               # else no spin plans cleanly: leave it to the stepwise loop below
                self.record(dict(kind="orient_spin", object=obj, spin_degrees=math.degrees(best[3])))
                self.motion_native.goto_path(best[1], path=best[2])
                self._check_held_following(obj)
                calls += 1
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
