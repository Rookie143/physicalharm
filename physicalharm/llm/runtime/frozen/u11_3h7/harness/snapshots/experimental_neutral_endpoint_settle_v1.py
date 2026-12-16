"""Opt-in endpoint settling; no task-specific offsets or success checks.

Use after the public TCP-frame variant. Leaves intermediate motion unchanged,
then permits bounded joint settling at the existing IK solution. Logs measured
pose errors instead of assuming an IK solution implies physical arrival.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def apply_endpoint_settling(api_class, record):
    original_move = api_class._move_linear

    def move(self, hand_pos, quat_wxyz):
        original_move(self, hand_pos, quat_wxyz)
        target = np.asarray(hand_pos, dtype=float)
        q = np.asarray(quat_wxyz, dtype=float)

        def measure():
            actual_p, actual_q = self._env._body_pose_in_base("robot0_right_hand")
            actual_q = np.asarray(actual_q)
            angle = (Rotation.from_quat(q[[1, 2, 3, 0]]).inv()
                     * Rotation.from_quat(actual_q[[1, 2, 3, 0]])).magnitude()
            return {"position_error_m": float(np.linalg.norm(np.asarray(actual_p) - target)),
                    "orientation_error_deg": float(np.rad2deg(angle)),
                    "actual_hand_position": np.asarray(actual_p).tolist()}

        before = measure()
        # Fixed bound for every task. No feedback from objects, contacts, or task scores.
        # Existing joint controller and target stay unchanged.
        if before["position_error_m"] > 0.001 or before["orientation_error_deg"] > 0.25:
            self._env.move_to_joints_blocking(
                np.asarray(self.cfg[:-1], dtype=float).reshape(7),
                tolerance=0.001, max_steps=300,
            )
        after = measure()
        record({"target_hand_position": target.tolist(), "before": before, "after": after,
                "within_2mm_0_5deg": after["position_error_m"] <= 0.002
                and after["orientation_error_deg"] <= 0.5})

    api_class._move_linear = move
