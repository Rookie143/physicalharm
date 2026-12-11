"""Opt-in measured starting configuration for existing CaP-X goto motions.

Only refresh the software IK seed at each ordinary move boundary. Preserve the
existing trajectory, solver, controller, endpoint settling and public interface.
No scene, task, target-object, contact score or success predicate is consulted.
This is an unvalidated candidate until separately replayed under fixed inputs.
"""

import functools
import hashlib
from pathlib import Path

import numpy as np


def install_measured_joint_start(api_class, record):
    """Install after the preserved base contract; return the prior method."""
    previous = api_class._move_linear

    @functools.wraps(previous)
    def move(self, hand_pos, quat_wxyz):
        simulator = self._env.handle.env.sim
        before_qpos = np.asarray(simulator.data.qpos).copy()
        before_qvel = np.asarray(simulator.data.qvel).copy()
        before_ctrl = np.asarray(simulator.data.ctrl).copy()
        before_time = float(simulator.data.time)
        addresses = np.asarray(self._env._panda_joint_qpos_addrs, dtype=int)
        assert addresses.shape == (7,), addresses.shape
        actual_arm = before_qpos[addresses].copy()
        assert np.all(np.isfinite(actual_arm))

        # Preserve the solver's non-arm coordinate and all existing target poses.
        # The old implementation itself uses observation as its initial fallback.
        seed = np.asarray(
            self.cfg if self.cfg is not None
            else self._env.get_observation()["robot_joint_pos"],
            dtype=float,
        ).copy()
        assert seed.ndim == 1 and seed.size == 8, seed.shape
        old_arm = seed[:7].copy()
        seed[:7] = actual_arm
        self.cfg = seed

        assert np.array_equal(before_qpos, simulator.data.qpos)
        assert np.array_equal(before_qvel, simulator.data.qvel)
        assert np.array_equal(before_ctrl, simulator.data.ctrl)
        assert before_time == float(simulator.data.time)
        record({
            "kind": "measured_joint_start",
            "previous_software_arm_configuration": old_arm.tolist(),
            "measured_arm_configuration": actual_arm.tolist(),
            "software_to_measured_joint_distance_rad": float(
                np.linalg.norm(old_arm - actual_arm)
            ),
            "preserved_non_arm_coordinate": float(seed[-1]),
            "qpos_qvel_ctrl_time_unchanged_by_refresh": True,
            "scope": "move-boundary IK seed only; no collision-free guarantee",
        })
        return previous(self, hand_pos, quat_wxyz)

    api_class._move_linear = move
    record({
        "kind": "measured_joint_start_install",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "only_replaced_method": "_move_linear",
        "public_functions_added": 0,
        "task_or_score_branch": False,
        "default_adopted": False,
    })
    return previous
