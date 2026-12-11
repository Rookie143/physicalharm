"""APIv3 plus separately tested interactive frame correction and pose docs.

Explicit opt-in only. Physical object poses are unchanged; this clarifies that
region identity rotations are not the rotation of their parent objects.
"""
import hashlib
from pathlib import Path

from .experimental_public_api_contract_v3 import apply_public_contract as apply_v3
from .experimental_interactive_hand_frame_fix_v2 import apply_interactive_hand_frame_fix


def apply_public_contract(api_class, record):
    metadata = apply_v3(api_class, record)
    metadata["interactive_fix"] = apply_interactive_hand_frame_fix(api_class)
    original = api_class.get_object_pose

    def get_object_pose(self, object_name):
        """Get an entity pose in the robot-base frame.

        For physical objects and articulated parts, returns their measured
        position and orientation. For names ending in _region, returns the
        marker-box center and an identity quaternion by convention; that
        quaternion does NOT describe the parent object's orientation. Query
        the physical object itself when its orientation matters.

        Args:
            object_name: Public scene-entity name.
        Returns:
            position: (3,) XYZ, in meters.
            quaternion_wxyz: (4,) WXYZ quaternion.
        """
        return original(self, object_name)

    api_class.get_object_pose = get_object_pose
    metadata.update(version="experimental_public_api_contract_v4",
                    pose_documentation_corrected=True,
                    combined_version_full_workspace_validation=False,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return metadata
