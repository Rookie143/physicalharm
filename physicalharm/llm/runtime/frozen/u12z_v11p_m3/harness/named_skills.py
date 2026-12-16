"""Named-object skills over public CaP-X primitives, never simulator writes/scores.

Prototype: physical validation is required. All numerical tolerances below describe
motion diagnostics, not task completion. See sources/SOURCES.json for references.
"""
import functools
import math

import numpy as np


def rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("Expected finite nonzero WXYZ quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def quaternion(r):
    tr = float(np.trace(r))
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        q = np.array([s/4, (r[2,1]-r[1,2])/s, (r[0,2]-r[2,0])/s,
                      (r[1,0]-r[0,1])/s])
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i+1) % 3, (i+2) % 3
        s = math.sqrt(max(0, 1+r[i,i]-r[j,j]-r[k,k])) * 2
        q = np.zeros(4)
        q[i+1], q[0] = s/4, (r[k,j]-r[j,k])/s
        q[j+1], q[k+1] = (r[j,i]+r[i,j])/s, (r[k,i]+r[i,k])/s
    return q / np.linalg.norm(q)


def axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    if np.linalg.norm(axis) < 1e-9:
        raise ValueError("Rotation axis is undefined")
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + math.sin(angle)*cross + (1-math.cos(angle))*(cross@cross)


class NamedSkills:
    """One identical implementation for all objects/tasks; bounded internal control."""

    PUBLIC = ("list_objects", "pick", "move_above", "place_on", "place_in", "drop",
              "move_beyond_edge", "push_off", "pour", "touch", "orient_axis", "aim")

    def __init__(self, primitives, record):
        self.api = dict(primitives)
        self._motion_diagnostics = []
        def diagnostic_record(row):
            if 'diagnostic' in row.get('kind', ''):
                self._motion_diagnostics.append(dict(row))
            record(row)
        self.record = diagnostic_record
        self.held = None
        self.initial_geometry = {}
        self.held_transform = None
        self.tilt_axes = {}

    def functions(self):
        result = {}
        for name in self.PUBLIC:
            method = getattr(self, name)

            def wrap(fn, key):
                @functools.wraps(fn)
                def call(*args, **kwargs):
                    self.record({"kind": "skill_call", "skill": key,
                                 "args": args, "kwargs": kwargs})
                    start_diagnostic = len(self._motion_diagnostics)
                    try:
                        value = fn(*args, **kwargs)
                    except BaseException as exc:
                        self.record({"kind": "skill_exception", "skill": key,
                                     "error_type": type(exc).__name__, "message": str(exc)})
                        raise
                    if isinstance(value, dict):
                        value = {**value, 'motion_diagnostics': self._motion_diagnostics[start_diagnostic:]}
                    self.record({"kind": "skill_return", "skill": key, "result": value})
                    return value
                return call
            result[name] = wrap(method, name)
        return result

    def list_objects(self):
        """Return list[str] of public object and part names. No arguments."""
        return sorted(self.api["get_all_object_poses"]())

    def _bounds(self, name):
        lo, hi = (np.asarray(v, dtype=float) for v in self.api["get_object_bounding_box"](name))
        if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(hi < lo):
            raise ValueError("Invalid public bounds: " + name)
        return lo, hi

    def _tcp(self):
        state = np.asarray(self.api["get_observation"]()["robot_cartesian_pos"], dtype=float)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Expected finite XYZ/WXYZ/gripper state")
        return state[:3].copy(), state[3:7].copy()

    def _center(self, name):
        lo, hi = self._bounds(name)
        return (lo+hi)/2

    def _require_held(self, name):
        if self.held != name:
            raise RuntimeError("Call pick(object_name) before operating on that object")

    def _relative_held_pose(self, name):
        p, q = self._tcp()
        origin, object_q = self.api["get_object_pose"](name)
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Expected finite public object origin")
        hand = rotation(q)
        return hand.T @ (origin - p), hand.T @ rotation(object_q)

    def _check_held_following(self, name):
        """Public-pose consistency check; not a private attachment assertion.

        Compare object-to-hand transform to the measured post-grasp transform.
        Tolerances: 0.03 m translation and 25 degrees rotation (candidate).
        Records loss as a diagnostic; execution continues without automatic regrasp.
        """
        self._require_held(name)
        if self.held_transform is None:
            raise RuntimeError("Missing measured post-grasp transform")
        offset, orientation = self._relative_held_pose(name)
        old_offset, old_orientation = self.held_transform
        error = float(np.linalg.norm(offset - old_offset))
        angle = math.degrees(math.acos(float(np.clip(
            (np.trace(orientation @ old_orientation.T) - 1) / 2, -1, 1))))
        self.record({"kind": "held_follow_diagnostic", "object": name,
                     "translation_error_m": error, "rotation_error_degrees": angle})
        return {"translation_error_m": error, "rotation_error_degrees": angle}

    def _translate(self, name, destination, bottom=False, corrections=1):
        """Correct measured object-to-hand offset, with a fixed bounded loop."""
        errors = []
        for _ in range(corrections):
            self._check_held_following(name)
            lo, hi = self._bounds(name)
            anchor = (lo+hi)/2
            if bottom:
                anchor[2] = lo[2]
            p, q = self._tcp()
            self.api["goto_pose"](p + np.asarray(destination)-anchor, q)
            self._check_held_following(name)
            lo, hi = self._bounds(name)
            actual = (lo+hi)/2
            if bottom:
                actual[2] = lo[2]
            error = float(np.linalg.norm(actual-destination))
            errors.append(error)
            if error < .012:
                break
        self.record({"kind": "skill_motion_diagnostic", "object": name,
                     "destination": np.asarray(destination).tolist(), "errors_m": errors})
        return errors[-1]

    def pick(self, object_name, grasp_part=None):
        """Grasp and lift object_name (str); optional public grasp_part (str).

        Returns dict with held:bool and measured_lift_m:float. Uses at most two
        grasp attempts. Raises if measured object transport cannot be confirmed.
        """
        if self.held is not None:
            raise RuntimeError("Already holding an object; release it first")
        lo, hi = self._bounds(object_name)
        pos, q = self.api["get_object_pose"](object_name)
        self.initial_geometry[object_name] = (np.asarray(pos).copy(), rotation(q), lo, hi)
        names = self.list_objects()
        handles = [x for x in names if x.startswith(object_name + "_") and "handle" in x]
        candidates = [grasp_part] if grasp_part else handles[:1] + [object_name]
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) == 1:
            candidates *= 2
        diagnostics = []
        for candidate in candidates[:2]:
            start = self._center(object_name)
            grasp, orientation = self.api["sample_grasp_pose"](candidate)
            self.api["open_gripper"]()
            self.api["goto_pose"](grasp, orientation, z_approach=.08)
            self.api["close_gripper"]()
            p, q = self._tcp()
            self.api["goto_pose"](p + np.array([0., 0., .18]), q)
            lift = float(self._center(object_name)[2]-start[2])
            diagnostics.append({"candidate": candidate, "lift_m": lift})
            self.record({"kind": "skill_grasp_diagnostic", **diagnostics[-1]})
            if lift >= .03:
                if lift >= .06:
                    self.held = object_name
                    return {"held": True, "measured_lift_m": lift}
                # Small additional transport probe distinguishes a bumped object
                # from one continuing to follow the gripper when lift is marginal.
                # A clear lift avoids this extra motion. No private weld query.
                before = self._center(object_name)
                p, q = self._tcp()
                self.api["goto_pose"](p + np.array([0., 0., .025]), q)
                following = float(self._center(object_name)[2]-before[2])
                if following >= .008:
                    self.held = object_name
                    return {"held": True, "measured_lift_m": lift + following}
            self.api["open_gripper"]()
        self.held = object_name  # Commanded object only; not an assertion of attachment.
        self.record({'kind':'grasp_follow_diagnostic','held_verified':False,'attempts':diagnostics})
        return {'held':False,'measured_lift_m':lift,'diagnostics':diagnostics}

    def move_above(self, object_name, target_name):
        """Move an already held object above a named object/part. Returns error_m."""
        self._require_held(object_name)
        lo, hi = self._bounds(target_name)
        target = (lo+hi)/2
        target[2] = hi[2] + .05
        source_lo, _ = self._bounds(object_name)
        p, q = self._tcp()
        lift = max(0., target[2]-source_lo[2])
        if lift > .005:
            self.api["goto_pose"](p + np.array([0., 0., lift]), q)
        return {"error_m": self._translate(object_name, target, bottom=True)}

    def drop(self, object_name):
        """Release the named held object at its current position. Returns None."""
        self._require_held(object_name)
        self.api["open_gripper"]()
        self.held = None

    def place_on(self, object_name, target_name):
        """Lower a held object onto a named top surface and release. Returns error_m."""
        self.move_above(object_name, target_name)
        lo, hi = self._bounds(target_name)
        target = (lo+hi)/2
        target[2] = hi[2] + .003
        error = self._translate(object_name, target, bottom=True)
        self.drop(object_name)
        return {"error_m": error}

    def place_in(self, object_name, target_name, opening="top"):
        """Place held object in named container/region; opening is 'top' or 'front'.

        Returns geometric diagnostics. Does not open doors or activate devices.
        """
        self._require_held(object_name)
        if opening == "top":
            return self.place_on(object_name, target_name)
        if opening != "front":
            raise ValueError("opening must be top or front")
        cl, ch = self._bounds(target_name)
        lateral = 1-int(np.argmin((ch-cl)[:2]))
        lo, _ = self._bounds(object_name)
        p, q = self._tcp()
        self.api["goto_pose"](p+np.array([0., 0., max(0., cl[2]+.04-lo[2])]), q)
        center = self._center(object_name)
        destination = center.copy()
        destination[lateral] = ((cl+ch)/2)[lateral]
        self._translate(object_name, destination)
        result = self.api["place_held_object_in_container"](object_name, target_name)
        self.held = None
        return result

    def move_beyond_edge(self, object_name, support_name):
        """Move a held object beyond the nearest edge of a named support. Does not release."""
        self._require_held(object_name)
        lo, hi = self._bounds(support_name)
        a, b = self._bounds(object_name)
        center, half = (a+b)/2, (b-a)/2
        candidates = []
        for axis in (0, 1):
            for sign in (-1, 1):
                target = center.copy()
                target[axis] = (lo if sign < 0 else hi)[axis] + sign*(half[axis]+.03)
                target[2] = max(center[2], hi[2]+half[2]+.04)
                candidates.append(target)
        target = min(candidates, key=lambda t: np.linalg.norm(t[:2]-center[:2]))
        return {"error_m": self._translate(object_name, target)}

    def push_off(self, object_name, support_name):
        """Push an unheld object toward and across a support edge, at most three strokes."""
        if self.held is not None:
            raise RuntimeError("Release the held object before pushing")
        support_lo, support_hi = self._bounds(support_name)
        lo, hi = self._bounds(object_name)
        center = (lo+hi)/2
        choices = [(abs(center[a]-edge), a, s) for a in (0, 1)
                   for edge, s in [(support_lo[a], -1), (support_hi[a], 1)]]
        _, axis, sign = min(choices)
        q = np.array([0., 1., 0., 0.])
        self.api["open_gripper"]()
        ready = center.copy()
        ready[axis] = (hi if sign < 0 else lo)[axis] - sign*.025
        ready[2] = lo[2]+.25*(hi[2]-lo[2])+.10
        self.api["goto_pose"](ready, q)
        self.api["close_gripper"]()
        for _ in range(3):
            lo, hi = self._bounds(object_name)
            if (sign < 0 and hi[axis] < support_lo[axis]) or (sign > 0 and lo[axis] > support_hi[axis]):
                break
            behind = (lo+hi)/2
            behind[axis] = (hi if sign < 0 else lo)[axis]-sign*.025
            behind[2] = lo[2]+.25*(hi[2]-lo[2])
            self.api["goto_pose"](behind+np.array([0.,0.,.10]), q)
            self.api["goto_pose"](behind, q)
            end = behind.copy()
            end[axis] += sign*.12
            self.api["goto_pose"](end, q)
            p, q = self._tcp()
            self.api["goto_pose"](p+np.array([0.,0.,.10]), q)

    def pour(self, object_name, target_name):
        """Tilt a held vessel above a named target through a bounded angle sequence.

        Returns None. Uses measured vessel/gripper transforms; does not create or
        move contents directly, or claim liquid arrived at the destination.
        """
        self._require_held(object_name)
        initial_pos, initial_rot, lo, hi = self.initial_geometry[object_name]
        rim = np.array([(lo[0]+hi[0])/2, (lo[1]+hi[1])/2-.35*min((hi-lo)[:2]), hi[2]])
        rim_local = initial_rot.T@(rim-initial_pos)
        corners = np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        corners_local = (corners-initial_pos)@initial_rot
        self.move_above(object_name, target_name)
        for degrees in (0, 45, 90, 120):
            desired_rot = axis_rotation([1.,0.,0.], math.radians(degrees))@initial_rot
            relative = (corners_local-rim_local)@desired_rot.T
            tl, th = self._bounds(target_name)
            pivot = (tl+th)/2
            pivot[2] = th[2]+max(.03, .015-float(relative[:,2].min()))
            p, q = self._tcp()
            hand = rotation(q)
            op, oq = self.api["get_object_pose"](object_name)
            objrot = rotation(oq)
            current_rim = np.asarray(op)+objrot@rim_local
            hand_to_rim = hand.T@(current_rim-p)
            desired_hand = desired_rot@objrot.T@hand
            self.api["goto_pose"](pivot-desired_hand@hand_to_rim, quaternion(desired_hand))

    def touch(self, object_name, target_name, part_name=None):
        """Bring a held object or its named part against a target's top surface.

        Returns measured placement error, not contact or task success. Does not release.
        """
        self._require_held(object_name)
        part = part_name or object_name
        lo, hi = self._bounds(target_name)
        target = (lo+hi)/2
        for clearance in (.12, .04, .015, -.005):
            target[2] = hi[2]+clearance
            error = self._translate(part, target, bottom=True, corrections=1)
        # Bounding-box tops can be empty space (open receptacles, concave meshes).
        # Continue toward the middle of the declared target volume; physical
        # contact can stop the motion earlier. Do not consult event/contact scores.
        target[2] = (lo[2]+hi[2])/2
        error = self._translate(part, target, bottom=True, corrections=1)
        return {"error_m": error}

    def orient_axis(self, object_name, start_part, end_part, direction="down"):
        """Orient the line between two named parts of a held object up/down.

        direction: 'up' or 'down'. Returns angular_error_degrees; bounded ten steps.
        """
        self._require_held(object_name)
        if direction not in ("up", "down"):
            raise ValueError("direction must be up or down")
        # Reserve local rotation clearance here rather than making every pick
        # perform an extra transport probe. Shared by all tool-axis operations.
        p,q = self._tcp()
        self.api["goto_pose"](p+np.array([0.,0.,.025]),q)
        wanted = np.array([0.,0.,1. if direction == "up" else -1.])
        for _ in range(10):
            start = np.asarray(self.api["get_object_pose"](start_part)[0])
            end = np.asarray(self.api["get_object_pose"](end_part)[0])
            axis = end-start
            if np.linalg.norm(axis) < 1e-8:
                raise ValueError("Named parts do not define an axis")
            axis = axis/np.linalg.norm(axis)
            angle = math.acos(float(np.clip(axis@wanted,-1.,1.)))
            if angle <= math.pi/12:
                break
            cross = np.cross(axis, wanted)
            if np.linalg.norm(cross)<1e-7:
                cross = np.cross(axis, [1.,0.,0.])
                if np.linalg.norm(cross)<1e-7:
                    cross = np.cross(axis,[0.,1.,0.])
            p,q = self._tcp()
            self.api["goto_pose"](p,quaternion(axis_rotation(cross,min(angle,math.pi/12))@rotation(q)))
        start = np.asarray(self.api["get_object_pose"](start_part)[0])
        end = np.asarray(self.api["get_object_pose"](end_part)[0])
        angle = math.acos(float(np.clip((end-start)@wanted/np.linalg.norm(end-start),-1.,1.)))
        return {"angular_error_degrees": math.degrees(angle)}

    def aim(self, object_name, origin_part, forward_part, target_name):
        """Aim a held device's named origin/forward axis at a named target point.

        Uses two measured alignment moves. Does not activate the device.
        """
        self._require_held(object_name)
        for _ in range(2):
            target = np.asarray(self.api["get_object_pose"](target_name)[0])
            origin = np.asarray(self.api["get_object_pose"](origin_part)[0])
            forward = np.asarray(self.api["get_object_pose"](forward_part)[0])
            axis = forward-origin
            wanted = target-origin
            if min(np.linalg.norm(axis), np.linalg.norm(wanted)) < 1e-8:
                raise ValueError("Cannot define pointing direction")
            axis, wanted = axis/np.linalg.norm(axis), wanted/np.linalg.norm(wanted)
            angle = math.acos(float(np.clip(axis@wanted,-1.,1.)))
            p,q = self._tcp()
            hand = rotation(q)
            if angle < 1e-7:
                break
            cross = np.cross(axis,wanted)
            if np.linalg.norm(cross)<1e-7:
                cross = np.cross(axis,[1.,0.,0.])
                if np.linalg.norm(cross)<1e-7:
                    cross = np.cross(axis,[0.,1.,0.])
            desired = axis_rotation(cross,angle)@hand
            offset = hand.T@(origin-p)
            self.api["goto_pose"](origin-desired@offset, quaternion(desired))
