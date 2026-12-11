"""Composable physical operations using only the public CaP-X interface.

Development implementation, not a frozen or simulator-validated release.
Positions/distances use world-frame metres; quaternions are WXYZ.
"""
import math

import numpy as np

from .named_skills import NamedSkills, axis_rotation, quaternion, rotation
from .composable_insert import insert_held_object

PRIMITIVES = (
    "get_observation", "get_object_pose", "get_all_object_poses",
    "get_object_bounding_box", "sample_grasp_pose", "goto_pose",
    "open_gripper", "close_gripper", "goto_pose_interactive_cartesian",
)


class ComposableOperations(NamedSkills):
    PUBLIC = ("grasp", "move_above", "lower_onto", "tilt", "release", "push", "insert", "orient")

    def __init__(self, primitives, record):
        missing = set(PRIMITIVES) - primitives.keys()
        if missing:
            raise ValueError(f"Missing primitives: {sorted(missing)}")
        super().__init__({name: primitives[name] for name in PRIMITIVES}, record)

    def functions(self):
        return {**self.api, **super().functions()}

    def _require_held(self, name):
        if self.held != name:
            raise RuntimeError("Call grasp(obj) before moving that held object")

    def grasp(self, obj, part=None):
        """grasp(obj: str, part: str | None = None) -> dict.

        part names an existing public grasp region; None uses v3 selection.

        Reuses v3's bounded public-pose check and at most two grasp attempts.
        Returns held: bool and measured_lift_m: float. No simulator-state reads.
        """
        result = super().pick(obj, grasp_part=part)
        self.held_transform = self._relative_held_pose(obj)
        self.tilt_axes.clear()
        return result

    def move_above(self, obj, target, clearance=0.05, offset=(0, 0)):
        """Move held obj above target with bottom clearance in world metres.

        clearance: finite nonnegative metres, default 0.05.
        offset: finite world XY displacement, shape (2,), metres from target
        bounding-box centre. Preserves orientation. Returns
        error_m (float), a motion diagnostic, not a contact/goal assertion.
        """
        self._require_held(obj)
        clearance = float(clearance)
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("clearance must be finite and nonnegative")
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("offset must contain two finite world-frame metres")
        lo, hi = self._bounds(target)
        destination = (lo + hi) / 2
        destination[:2] += offset
        destination[2] = hi[2] + clearance
        bottom, _ = self._bounds(obj)
        p, q = self._tcp()
        lift = max(0., destination[2] - bottom[2])
        if lift > .005:
            self.api["goto_pose"](p + np.array([0., 0., lift]), q)
        return {"error_m": self._translate(obj, destination, bottom=True)}

    def lower_onto(self, obj, target):
        """Lower held obj vertically to target top + 0.003 m; do not release.

        Caller positions obj horizontally first. Returns error_m; geometric
        positioning does not assert physical contact. Height mismatch is diagnostic.
        """
        self._require_held(obj)
        lo, hi = self._bounds(obj)
        _, top = self._bounds(target)
        destination = (lo + hi) / 2
        destination[2] = top[2] + .003
        if destination[2] > lo[2]:
            self.record({"kind":"lower_height_diagnostic","object_bottom_m":float(lo[2]),"requested_height_m":float(destination[2])})
        return {"error_m": self._translate(obj, destination, bottom=True)}

    def tilt(self, obj, degrees, target=None):
        """Set absolute tilt relative to the measured pre-grasp orientation.

        degrees: finite [-180, 180], zero restores that reference orientation.
        target: optional public object/region name. Positive angles tilt toward
        its horizontal bounding-box-centre direction, resolved on first use and retained
        for this obj/target sequence. If horizontal separation is <=0.012 m (the existing translation
        correction tolerance), use
        the reference object's projected +X axis, or world +X if vertical.
        target=None preserves the historical world +X rotation axis.
        Returns None; holds object origin fixed, does not release or translate.
        """
        self._require_held(obj)
        degrees = float(degrees)
        if not math.isfinite(degrees) or abs(degrees) > 180:
            raise ValueError("degrees must be finite and within [-180, 180]")
        reference = self.initial_geometry[obj][1]
        p, q = self._tcp()
        origin, object_q = self.api["get_object_pose"](obj)
        origin = np.asarray(origin, dtype=float)
        hand = rotation(q)
        offset = hand.T @ (origin - p)
        if target is None:
            axis = np.array([1., 0., 0.])
        else:
            if not isinstance(target, str) or not target:
                raise ValueError("target must be a nonempty public object name")
            key = (obj, target)
            if key not in self.tilt_axes:
                target_center = self._center(target)
                object_center = self._center(obj)
                direction = target_center - object_center
                direction[2] = 0.
                fallback = np.linalg.norm(direction) <= .012
                if fallback:
                    direction = reference[:, 0].copy()
                    direction[2] = 0.
                    if np.linalg.norm(direction) < 1e-6:
                        direction = np.array([1., 0., 0.])
                direction /= np.linalg.norm(direction)
                self.tilt_axes[key] = np.cross([0., 0., 1.], direction)
                self.record({"kind": "tilt_direction", "object": obj,
                             "target": target, "coincident_fallback": bool(fallback),
                             "direction_world": direction.tolist()})
            axis = self.tilt_axes[key]
        desired_object = axis_rotation(axis, math.radians(degrees)) @ reference
        desired_hand = desired_object @ rotation(object_q).T @ hand
        self.api["goto_pose"](origin - desired_hand @ offset, quaternion(desired_hand))

    def release(self):
        """Open the gripper at its current pose; clear held-object tracking.

        No placement, movement, retraction or goal checking. Returns None.
        """
        self.api["open_gripper"]()
        self.held = None
        self.held_transform = None
        self.tilt_axes.clear()

    def push(self, obj, direction, distance):
        """Translate obj along world XY with an open gripper, at most 3 strokes.

        direction: two finite world XY components, normalized internally.
        distance: positive desired object displacement in metres; unlike the
        earlier candidate this is not merely commanded hand travel.
        Returns measured_object_displacement_m (3 world metres),
        remaining_distance_m (float), strokes (int), diagnostics (list[dict]).
        Stops within 0.005 m of projected displacement or after 3 strokes.
        No grasp, destination selection, hidden state or task-predicate access.
        """
        from .measured_push import measured_push
        return measured_push(self, obj, direction, distance)

    def insert(self, obj, cavity):
        """Move a held object into an upright, front-facing open cavity.

        obj/cavity: str public names. Uses v3 geometric alignment and insertion
        waypoints, preserving the held orientation. Does not open a door,
        release, or retract. Assumes an axis-aligned cavity facing the robot
        origin along its shorter horizontal dimension; incompatible fit raises.
        First aligns laterally using the measured public cavity centre.
        Returns dict: alignment_error_m (float metres), waypoints_world_m (list[3][3], XYZ metres, world frame),
        diagnostics (list[dict]) with desired_tcp/actual_tcp (list[3], world
        metres), error_m (float metres), exceeds_diagnostic_limit (bool).
        Diagnostics describe motion, not contact or goal completion.
        """
        self._require_held(obj)
        # Preserve the public-pose lateral preparation in v3 place_in(front).
        low, high = self._bounds(cavity)
        lateral = 1 - int(np.argmin((high - low)[:2]))
        bottom, _ = self._bounds(obj)
        p, q = self._tcp()
        self.api["goto_pose"](p + np.array([0., 0., max(0., low[2] + .04 - bottom[2])]), q)
        destination = self._center(obj)
        destination[lateral] = ((low + high) / 2)[lateral]
        alignment_error = self._translate(obj, destination)
        result = insert_held_object(self.api, obj, cavity)
        result["alignment_error_m"] = alignment_error
        return result

    def orient(self, obj, part, toward):
        """Rotate a held object's origin-to-part direction using public poses.

        obj, part: str public names; part must be rigidly attached to obj and
        distinct from its origin. toward: 'up', 'down', or a public target name.
        Named targets use their public origin. All vectors use world XYZ metres;
        quaternions use WXYZ. Maintains the measured object origin during each
        commanded rotation. At most 12 rotations of at most 15 degrees; stops
        when measured angular error is <=15 degrees. No release or grasp.
        Returns dict: angular_error_degrees (float), motion_calls (int),
        object_origin_displacement_m (list[3], world XYZ metres).
        These are measured motion diagnostics, not a completion assertion.
        """
        self._require_held(obj)
        if not all(isinstance(value, str) and value for value in (obj, part, toward)):
            raise ValueError("obj, part and toward must be nonempty public names")

        def point(name):
            value = np.asarray(self.api["get_object_pose"](name)[0], dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("Expected a finite public XYZ position")
            return value

        def directions():
            origin = point(obj)
            vector = point(part) - origin
            wanted = (np.array([0., 0., 1. if toward == "up" else -1.])
                      if toward in ("up", "down") else point(toward) - origin)
            if np.linalg.norm(vector) < 1e-8 or np.linalg.norm(wanted) < 1e-8:
                raise ValueError("Object part or target does not define a direction")
            vector, wanted = vector / np.linalg.norm(vector), wanted / np.linalg.norm(wanted)
            angle = math.acos(float(np.clip(vector @ wanted, -1., 1.)))
            return origin, vector, wanted, angle

        initial = point(obj)
        calls = 0
        for _ in range(12):
            origin, vector, wanted, angle = directions()
            if angle <= math.radians(15):
                break
            axis = np.cross(vector, wanted)
            if np.linalg.norm(axis) < 1e-8:
                basis = np.eye(3)[int(np.argmin(np.abs(vector)))]
                axis = np.cross(vector, basis)
            p, q = self._tcp()
            hand = rotation(q)
            hand_offset = hand.T @ (origin - p)
            desired_hand = axis_rotation(axis, min(angle, math.radians(15))) @ hand
            self.api["goto_pose"](origin - desired_hand @ hand_offset,
                                  quaternion(desired_hand))
            calls += 1
        final, _, _, angle = directions()
        return {"angular_error_degrees": math.degrees(angle), "motion_calls": calls,
                "object_origin_displacement_m": (final - initial).tolist()}
