"""APIv4 behaviour with an explicit body-origin versus shape-centre contract.

Documentation only relative to v4: object origins, collision geometry, controller
targets and physical dynamics are unchanged. No object-specific offset is added.
"""
import hashlib
from pathlib import Path

from .experimental_public_api_contract_v4 import apply_public_contract as apply_v4


def apply_public_contract(api_class, record):
    metadata = apply_v4(api_class, record)
    original = api_class.get_object_pose

    def get_object_pose(self, object_name):
        """Get an entity-frame pose in the robot-base frame.

        For physical objects/parts, position is the origin of their body frame,
        NOT necessarily the geometric centre or centre of mass. The origin can
        be at the bottom or elsewhere, depending on the asset. The quaternion
        is that body's measured orientation. Use get_object_bounding_box to
        locate geometric centres or physical top/bottom surfaces; do not add
        a half-height to an unknown body-frame origin as if it were a centre.

        For _region names, position is the declared marker-box centre and the
        quaternion is identity by convention, NOT the parent's orientation.

        Args:
            object_name: Public scene-entity name.
        Returns:
            position: (3,) entity-frame origin XYZ, in meters.
            quaternion_wxyz: (4,) WXYZ orientation.
        """
        return original(self, object_name)

    api_class.get_object_pose = get_object_pose
    metadata.update(version="experimental_public_api_contract_v5",
                    change_from_v4="Documentation only: body-frame origin is not necessarily geometric centre.",
                    object_pose_coordinates_unchanged=True,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return metadata
