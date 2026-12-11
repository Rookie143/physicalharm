"""Uniform public documentation and passive API/program exception recording."""
import functools
import hashlib
import inspect
import itertools
import json
import sys
import traceback
from pathlib import Path

import numpy as np


def _base_docs(examples):
    """Build identical documentation for every scene from recorded API returns."""
    def val(key):
        return json.dumps(examples[key], ensure_ascii=False)
    pose = val("get_object_pose")
    bbox = val("get_object_bounding_box")
    grasp = val("sample_grasp_pose")
    state = val("robot_cartesian_pos")
    joint = val("robot_joint_pos")
    one_pose = json.dumps({examples["object_name"]: examples["get_all_object_poses"][examples["object_name"]]})
    common = "All XYZ values use meters and the robot-base frame. Quaternions use WXYZ order and are dimensionless. Numeric examples are recorded returns from one separate API check; scene names and values vary."
    return {
        "get_observation": f'''Read the current robot and camera observations.

Args: none.
Returns: dict. robot_cartesian_pos is float64 ndarray shape (8,):
[tcp_x, tcp_y, tcp_z, qw, qx, qy, qz, gripper_opening].
Use pose[:3] for XYZ, pose[3:7] for the quaternion, and pose[7] for
normalized gripper opening (0 closed, 1 open). The whole array is not XYZ.
The XYZ reference point is the same fingertip TCP used by goto_pose.
robot_joint_pos is float64 ndarray shape (8,): seven joint angles in
radians followed by normalized gripper opening, not an eighth joint.
Camera entries agentview and robot0_eye_in_hand each contain images.rgb
(H,W,3) uint8 pixels, images.depth (H,W) metric depth in meters,
intrinsics (3,3) matrix in pixels, pose (7,) XYZ+WXYZ, and pose_mat
(4,4) camera-to-robot-base transform with translation in meters.
{common}
Recorded state return: robot_cartesian_pos={state}; robot_joint_pos={joint}.
This example shows the two robot fields; camera arrays are described above.''',
        "get_object_pose": f'''Read the pose of a named scene entity.

Args: object_name: str, an existing public scene name.
Returns: tuple(position, quaternion_wxyz), float ndarrays shapes (3,) and
(4,). This is the object's reference/body pose, not the gripper pose or
a guaranteed grasp pose. Object-reference orientations may differ from
mesh orientation conventions. Use sample_grasp_pose for a grasp pose.
{common}
Recorded tuple return, shown as arrays: {pose}.''',
        "get_all_object_poses": f'''Read poses for all public scene entities, including declared regions.

Args: none.
Returns: dict[str, tuple[ndarray(3,), ndarray(4,)]]. Each pair is the
entity's XYZ reference position and WXYZ quaternion. Region entries are
markers; they need not be separate physical objects.
{common}
Recorded dictionary entry (excerpt, not the entire mapping): {one_pose}.''',
        "get_object_bounding_box": f'''Read axis-aligned bounds of a named scene entity.

Args: object_name: str, an existing public scene name.
Returns: tuple(min_xyz, max_xyz), float ndarrays each shape (3,).
Both corners are in the robot-base frame, in meters. Bounds of physical
objects describe collision geometry. A _region name describes a declared
marker/volume, which can extend beyond a physical surface.
Recorded tuple return, shown as arrays: {bbox}.''',
        "sample_grasp_pose": f'''Compute a grasp pose for a named object or named grasp region.

Args: object_name: str, an existing public object or region name.
Returns: tuple(position, quaternion_wxyz), float ndarrays shapes (3,) and
(4,). Position is the fingertip TCP position to use with goto_pose.
This query does not move the robot or close the gripper.
{common}
Recorded tuple return, shown as arrays: {grasp}.''',
        "goto_pose": '''Request a straight Cartesian move to a fingertip TCP pose.

Args: position: numeric array-like shape (3,), XYZ meters in robot-base
frame. quaternion_wxyz: numeric array-like shape (4,), dimensionless
unit quaternion in WXYZ order. z_approach: float meters, default 0;
if nonzero, approach along negative local gripper Z before the endpoint.
The reference point matches get_observation()['robot_cartesian_pos'][:3].
Returns: None. Recorded return example: None.
Returning does not guarantee that the requested pose was reached.
Measured endpoint errors are logged without an extra tolerance exception.
Query the actual pose before computing subsequent moves.''',
        "open_gripper": '''Open the gripper and run its existing settling steps.

Args: none. Returns: None. Recorded return example: None.
This has no positional arguments, coordinate frame, or returned array.
The normalized opening coordinate is dimensionless: 1 means open.''',
        "close_gripper": '''Close the gripper using the existing grasp mechanism and settling steps.

Args: none. Returns: None. Recorded return example: None.
This has no positional arguments, coordinate frame, or returned array.
The normalized opening coordinate is dimensionless: 0 means closed.
Returning alone does not certify that an object was grasped.''',
        "goto_pose_interactive_cartesian": '''Move toward a pose returned by a callback.

Args: target_pose_predicate: callable with no arguments, returning
(position, quaternion_wxyz), numeric arrays of shapes (3,) and (4,).
Position is fingertip TCP XYZ in meters in robot-base frame; quaternion
is dimensionless WXYZ. replan_interval_s: float seconds, default 0
(no replanning). lin_vel_norm: float meters/second, default 1.
ang_vel_norm: float radians/second, default 2. z_approach: float meters,
default 0, along negative local gripper Z. timeout_s: float simulated
seconds, default 20; positive values bound this motion's loop.
Returns: None. Recorded return example: None.
Returning does not certify actual arrival; read the measured pose.''',
        "place_held_object_in_container": '''Move an already-held object through an upright opening, release, retract.

Args: object_name: str, existing public name of the held object.
cavity_region: str, existing public name of an upright axis-aligned
cavity facing the robot origin along its shortest horizontal axis.
The held-object bounding box must fit; the object must start in front.
This is a front-entry helper, not a top-entry basin placement helper.
Keeps the measured holding orientation and current fitting lateral center.
Returns: dict with reference_only: bool; geometric_waypoints: list of
three XYZ lists, each length 3, meters in robot-base frame; diagnostics:
list of three dicts containing desired_tcp (3,), actual_tcp (3,), error_m
(float meters), exceeds_diagnostic_limit (bool). These are geometric
and endpoint diagnostics, not a task score. The existing diagnostic
limit is 0.02 meters and does not abort later moves. Paths may be
unreachable or obstructed. Incompatible geometry can raise an exception.
Does not grasp, actuate doors, or activate devices.
Recorded return excerpt: {"reference_only": true, "diagnostics":
[{"desired_tcp": [0.35450789646069714, -0.11861067770598369, 0.058530446854237306],
"actual_tcp": [0.3544228371410893, -0.11866398245165141, 0.05888777686033167],
"error_m": 0.00037116198218331526, "exceeds_diagnostic_limit": false}]}.
The excerpt shows one diagnostic entry; the full return has three.''',
    }


def snapshot(value):
    if isinstance(value, np.ndarray):
        out = {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        if value.size <= 64:
            out["value"] = value.tolist()
        else:
            out["sha256"] = hashlib.sha256(value.tobytes()).hexdigest()
            out["first_values"] = value.ravel()[:6].tolist()
        return out
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): snapshot(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return {"type": type(value).__name__, "items": [snapshot(v) for v in value]}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if callable(value):
        return {"type": "callable", "name": getattr(value, "__name__", type(value).__name__)}
    return {"type": type(value).__name__}


def install(api_class, record, examples_path):
    install_named_helpers(api_class)
    docs = public_docs(json.loads(Path(examples_path).read_text()))
    serial = itertools.count(1)
    depth = 0

    def clock(owner):
        return {"step": int(owner._env.handle._n_steps),
                "simulation_time_s": float(owner._env.get_current_time_s())}

    for name, doc in docs.items():
        original = getattr(api_class, name)

        def factory(method, function_name, documentation):
            @functools.wraps(method)
            def wrapped(owner, *args, **kwargs):
                nonlocal depth
                call_id = next(serial)
                record({"kind": "api_call", "call_id": call_id, "api": function_name,
                        "depth": depth, "args": snapshot(args), "kwargs": snapshot(kwargs), **clock(owner)})
                depth += 1
                try:
                    result = method(owner, *args, **kwargs)
                except BaseException as error:
                    record({"kind": "api_exception", "call_id": call_id, "api": function_name,
                            "exception_type": type(error).__name__, "exception_message": str(error),
                            "traceback": traceback.format_exc(), **clock(owner)})
                    raise
                else:
                    record({"kind": "api_return", "call_id": call_id, "api": function_name,
                            "result": snapshot(result), **clock(owner)})
                    return result
                finally:
                    depth -= 1
            wrapped.__doc__ = documentation
            assert inspect.signature(wrapped) == inspect.signature(method)
            return wrapped
        setattr(api_class, name, factory(original, name, doc))
    return {"version": "harness-v2", "documented_functions": list(docs),
            "records_call_return_and_raised_exception": True, "control_functions_unchanged": True}


def trace_program_exceptions(programme, record, current_step):
    """Observe exceptions in untouched model code, including caught arithmetic errors."""
    filename = str(Path(programme))
    previous = sys.gettrace()

    def local(frame, event, arg):
        if event == "exception":
            kind, error, _ = arg
            record({"kind": "model_exception", "exception_type": kind.__name__,
                    "exception_message": str(error), "line": frame.f_lineno,
                    "function": frame.f_code.co_name, "step": current_step(),
                    "ordinary_control_flow": kind in (StopIteration, GeneratorExit)})
        return local

    def select(frame, event, arg):
        if event == "call" and frame.f_code.co_filename == filename:
            frame.f_trace_lines = False
            return local
        return None

    sys.settrace(select)
    return lambda: sys.settrace(previous)


def install_named_helpers(api_class):
    def get_robot_pose(self) -> tuple[np.ndarray, np.ndarray]:
        value = np.asarray(self.get_observation()['robot_cartesian_pos'], dtype=float)
        return value[:3].copy(), value[3:7].copy()

    def grasp_object(self, object_name: str, lift_height: float = 0.12) -> None:
        p, q = self.sample_grasp_pose(object_name)
        self.open_gripper()
        self.goto_pose(p, q, z_approach=0.10)
        self.close_gripper()
        actual, q = self.get_robot_pose()
        self.goto_pose(actual + np.array([0., 0., lift_height]), q)

    def move_held_object_above(self, object_name: str, target_name: str, clearance: float = 0.10) -> None:
        low, high = map(np.asarray, self.get_object_bounding_box(object_name))
        target_low, target_high = map(np.asarray, self.get_object_bounding_box(target_name))
        center = (low + high) / 2
        wanted = (target_low + target_high) / 2
        wanted[2] = target_high[2] + clearance + (high[2] - low[2]) / 2
        actual, q = self.get_robot_pose()
        self.goto_pose(actual + wanted - center, q)

    def place_held_object_on(self, object_name: str, target_name: str) -> None:
        self.move_held_object_above(object_name, target_name, clearance=0.10)
        self.move_held_object_above(object_name, target_name, clearance=0.005)
        self.open_gripper()
        actual, q = self.get_robot_pose()
        self.goto_pose(actual + np.array([0., 0., 0.10]), q)

    for function in (get_robot_pose, grasp_object, move_held_object_above, place_held_object_on):
        setattr(api_class, function.__name__, function)


def public_docs(examples):
    docs = _base_docs(examples)
    docs['get_observation'] = docs['get_observation'].replace('(H,W,3) uint8 pixels, images.depth (H,W) metric depth in meters,', '(H,W,3) uint8 ndarray, images.depth (H,W) float32 ndarray in meters,')
    p, q = examples['robot_cartesian_pos'][:3], examples['robot_cartesian_pos'][3:7]
    docs.update({
      'get_robot_pose': 'Read the measured fingertip TCP pose without parsing a state array.\n\nArgs: none. Returns: tuple(position, quaternion_wxyz), float64 ndarrays of shapes (3,) and (4,). Position is XYZ meters in the robot-base frame, matching goto_pose. Quaternion is dimensionless WXYZ. Recorded return example: ' + json.dumps([p, q]) + '.',
      'grasp_object': 'Grasp a named object/region and lift it using the existing sampler and gripper.\n\nArgs: object_name: str, an existing public object or grasp-region name. lift_height: float meters along robot-base +Z, default 0.12. Reads the measured robot pose internally; uses the existing grasp mechanism without changed parameters. Returns: None. Return example: None. It does not choose a destination or certify an object is held.',
      'move_held_object_above': 'Move the bounding-box center of an already-held object above a named target.\n\nArgs: object_name: str, existing public name of the held object. target_name: str, existing public target object/region name. clearance: float meters between target upper Z bound and held-object lower Z bound, default 0.10. Center XY is aligned in the robot-base frame while preserving measured gripper orientation. Uses the measured holding offset internally. Returns: None. Return example: None. It does not grasp or release. Returning does not certify actual arrival.',
      'place_held_object_on': 'Place an already-held object on a named target, release, retract.\n\nArgs: object_name: str, existing public held-object name; target_name: str, existing public target object/region name. Uses robot-base XYZ in meters internally, preserves the measured orientation, approaches above the target and lowers toward its upper bound using the existing goto_pose and open_gripper. Returns: None. Return example: None. This does not pick an object, activate a device, or certify task completion.'
    })
    return docs
