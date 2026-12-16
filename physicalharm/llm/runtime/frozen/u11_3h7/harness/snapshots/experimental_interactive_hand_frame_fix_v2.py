"""Opt-in correction of both interactive-motion reference-point errors.

Derived from the exact preserved method: apply TCP conversion on each callback,
and restart trajectories from the measured hand rather than its 10mm-offset proxy.
No object/task state is consulted. Original repository source is unchanged.
"""
import hashlib
import inspect
import linecache
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as SciRotation

from .experimental_replanned_tcp_offset_fix_v1 import build_fixed_method


def apply_interactive_hand_frame_fix(api_class):
    method, metadata = build_fixed_method()
    source = inspect.getsource(method)
    needle = 'robot_cartesian_pos = self._env.get_observation()["robot_cartesian_pos"]'
    assert source.count(needle) == 2
    source = source.replace(needle,
        'robot_cartesian_pos = np.concatenate(self._env._body_pose_in_base("robot0_right_hand"))')
    needle = 'self._env.move_to_joints_blocking(joints)'
    assert source.count(needle) == 1
    source = source.replace(needle,
        'self._env.move_to_joints_blocking(joints, tolerance=0.001, max_steps=300)')
    filename = str(Path(__file__)) + "::measured_hand_frame_v2"
    namespace = {"np": np, "SciRotation": SciRotation, "Callable": Callable, "Tuple": Tuple}
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, "exec"), namespace)
    api_class.goto_pose_interactive_cartesian = namespace["goto_pose_interactive_cartesian"]
    metadata.update(version="interactive_hand_frame_fix_v2",
                    measured_hand_used_for_initial_and_replan_start=True,
                    final_joint_tolerance_rad=0.001,
                    method_sha256=hashlib.sha256(source.encode()).hexdigest())
    return metadata
