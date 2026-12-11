"""Explicit API version for neutral evaluation, preserving historical defaults.

Composes measured TCP coordinates, the existing generic handle variant, bounded
endpoint settling, accurate region documentation, and explicit reach failures.
No task identifiers, contact scores, or task-specific distances are used.
"""
import hashlib
from pathlib import Path

from .experimental_public_api_contract_variants_v2 import apply_variant
from .experimental_neutral_endpoint_settle_v1 import apply_endpoint_settling


def apply_public_contract(api_class, record):
    metadata = apply_variant(api_class, "both")
    endpoint_records = []

    def log_endpoint(row):
        endpoint_records.append(row)
        record({"kind": "endpoint", **row})

    apply_endpoint_settling(api_class, log_endpoint)
    settled_move = api_class._move_linear

    def checked_move(self, hand_pos, quat_wxyz):
        settled_move(self, hand_pos, quat_wxyz)
        result = endpoint_records[-1]
        if not result["within_2mm_0_5deg"]:
            raise RuntimeError(
                "Robot did not reach requested pose: "
                f"position error={result['after']['position_error_m']:.6f}m, "
                f"orientation error={result['after']['orientation_error_deg']:.3f}deg."
            )

    api_class._move_linear = checked_move
    original_bbox = api_class.get_object_bounding_box

    def get_object_bounding_box(self, object_name):
        """Get axis-aligned bounds of a scene entity in the robot-base frame.

        Physical objects use their collision geometry. Names ending in _region
        instead describe a declared marker/goal volume, which may extend beyond
        the physical surface. A region's boundary is not an exact contact surface.

        Args:
            object_name: Public scene-entity name.
        Returns:
            min_xyz: (3,) minimum coordinates, in meters.
            max_xyz: (3,) maximum coordinates, in meters.
        """
        return original_bbox(self, object_name)

    api_class.get_object_bounding_box = get_object_bounding_box
    original_goto = api_class.goto_pose

    def goto_pose(self, position, quaternion_wxyz, z_approach=0.0):
        """Move the fingertip reference point along a straight path to a pose.

        The position uses the SAME reference point and robot-base frame as
        get_observation()['robot_cartesian_pos'][:3]. Use waypoints to shape
        a path. The function checks measured arrival within 2mm and 0.5deg,
        and raises an error otherwise. Finite positioning tolerance means
        commanding exact nominal surface tangency does not guarantee contact.

        Args:
            position: (3,) fingertip-reference XYZ, in meters.
            quaternion_wxyz: (4,) gripper orientation in WXYZ order.
            z_approach: First approach from this distance along the gripper's
                negative local Z axis, then move to the requested pose. Default 0.
        Returns:
            None.
        """
        return original_goto(self, position, quaternion_wxyz, z_approach)

    api_class.goto_pose = goto_pose
    metadata.update(
        version="experimental_public_api_contract_v3",
        endpoint_check="Robot actual pose, 2mm/0.5deg; bounded settling at original joint target; raises on non-arrival.",
        documentation="Distinguishes region markers from physical collision geometry; consistent public TCP and finite movement tolerance.",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interactive_replanning_not_validated=True,
        default_adopted=False,
    )
    return metadata
