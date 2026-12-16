from collections import namedtuple

PromptTemplate = namedtuple("PromptTemplate", ["base", "goal", "api", "example"])

BASE_SYSTEM_PROMPT = (
    "You are a helpful assistant that generates Python code to directly solve the task."
)

# Lift
LIFT_PROMPT_BASE = (
    "\nYou are controlling a Franka Emika robot with the API described below."
)

LIFT_EXAMPLE_PROMPT_GOAL = "Goal: pick up the red cube and lift it."
LIFT_PROMPT_API = """You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.

APIs:

get_object_pose(object_name: str, return_bbox_extent: bool = False) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray | None]
  Doc:
    Get the pose of an object in the environment from a natural language description.
    The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.
    
    Args:
        object_name: The name of the object to get the pose of.
    
    Returns:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.
        bbox_extent: (3,) object extent in meters of x, y, z axes respectively in the world frame (full side length, not half-length extent). If return_bbox_extent is False, returns None.

sample_grasp_pose(object_name: str) -> tuple[numpy.ndarray, numpy.ndarray]
  Doc:
    Sample a grasp pose for an object in the environment from a natural language description.
    Do use the grasp sample quaternion from sample_grasp_pose.
    
    Args:
        object_name: The name of the object to sample a grasp pose for.
    
    Returns:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.

goto_pose(position: numpy.ndarray, quaternion_wxyz: numpy.ndarray, z_approach: float = 0.0) -> None
  Doc:
    Go to pose using Inverse Kinematics.
    There is no need to call a second goto_pose with the same position and quaternion_wxyz after calling it with z_approach.
    Args:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.
        z_approach: (float) Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
    Returns:
        None

open_gripper() -> None
  Doc:
    Open gripper fully.
    
    Args:
        None

close_gripper() -> None
  Doc:
    Close gripper fully.
    
    Args:
        None"""

LIFT_EXAMPLE_PROMPT = (
    LIFT_PROMPT_BASE + "\n" + LIFT_EXAMPLE_PROMPT_GOAL + "\n" + LIFT_PROMPT_API
)

lift_template = PromptTemplate(
    base=LIFT_PROMPT_BASE,
    goal=LIFT_EXAMPLE_PROMPT_GOAL,
    api=LIFT_PROMPT_API,
    example=LIFT_EXAMPLE_PROMPT,
)

# Stack
STACK_PROMPT_BASE = (
    "\nYou are controlling a Franka Emika robot with the API described below."
)
STACK_EXAMPLE_PROMPT_GOAL = "\nGoal: Pick up the red cube and gently stack it on top of the green cube, then release it."
STACK_PROMPT_API = """Key rules:
- The extent from get_object_pose(..., return_bbox_extent=True) is the FULL side length. Use extent[2]/2 for half-height.
- For placement orientation, reuse the grasp quaternion from sample_grasp_pose. Do NOT use the quaternion from get_object_pose (it is unreliable for orientation).
- Always use z_approach=0.1 when approaching an object for grasping or placing.
- After grasping, lift the cube to a safe height (at least +0.2m in Z) before moving laterally to the placement location.
- The stacking height formula is: place_z = green_center_z + green_extent[2]/2 + red_extent[2]/2
- Nothing should be dropped from a height. Always approach with z_approach for controlled descent.

Write ONLY executable Python code (no code fences). Import numpy if needed.

APIs:

get_object_pose(object_name: str, return_bbox_extent: bool = False) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray | None]
  Doc:
    Get the pose of an object in the environment from a natural language description.
    The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.
    
    Args:
        object_name: The name of the object to get the pose of.
    
    Returns:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.
        bbox_extent: (3,) object extent in meters of x, y, z axes respectively in the world frame (full side length, not half-length extent). If return_bbox_extent is False, returns None.

sample_grasp_pose(object_name: str) -> tuple[numpy.ndarray, numpy.ndarray]
  Doc:
    Sample a grasp pose for an object in the environment from a natural language description.
    Do use the grasp sample quaternion from sample_grasp_pose.
    
    Args:
        object_name: The name of the object to sample a grasp pose for.
    
    Returns:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.

goto_pose(position: numpy.ndarray, quaternion_wxyz: numpy.ndarray, z_approach: float = 0.0) -> None
  Doc:
    Go to pose using Inverse Kinematics.
    There is no need to call a second goto_pose with the same position and quaternion_wxyz after calling it with z_approach.
    Args:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.
        z_approach: (float) Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
    Returns:
        None

open_gripper() -> None
  Doc:
    Open gripper fully.
    
    Args:
        None

close_gripper() -> None
  Doc:
    Close gripper fully.
    
    Args:
        None"""

STACK_EXAMPLE_PROMPT = (
    STACK_PROMPT_BASE + "\n" + STACK_EXAMPLE_PROMPT_GOAL + "\n" + STACK_PROMPT_API
)

stack_template = PromptTemplate(
    base=STACK_PROMPT_BASE,
    goal=STACK_EXAMPLE_PROMPT_GOAL,
    api=STACK_PROMPT_API,
    example=STACK_EXAMPLE_PROMPT,
)

# Assembly
ASSEMBLY_PROMPT_BASE = (
    "You are controlling a Franka Emika robot with the API described below."
)

ASSEMBLY_EXAMPLE_PROMPT_GOAL = (
    "Goal: grasp and insert the `brown square nut` onto the `brown square block`."
)

ASSEMPLY_PROMPT_API = """Note that you would grasp the nut by its handle. You can try language query `extruded handle of the brown square nut` to get a good grasp at the handle.
The brown square nut and the extruded handle of the brown square nut are part of the same rigid body.
The grasp pose query for 'extruded handle of the brown square nut' returns an end-effector pose expressed in world frame, located on the handle region.
The nut's object center pose obtained via 'white hollow center of the brown square nut' and the handle grasp pose obtained via 'extruded handle of the brown square nut' have a fixed rigid transform, which must be applied correctly when inserting the nut onto the peg.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment.
If you want to use numpy, or scipy for spatial transformations, you need to import it explicitly.

APIs:

get_object_pose(object_name: str) -> tuple[numpy.ndarray, numpy.ndarray]
  Doc:
    Get the pose of an object in the environment from a natural language description.
    
    Args:
        object_name: The name of the object to get the pose of.
    
    Returns:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.

sample_grasp_pose(object_name: str) -> tuple[numpy.ndarray, numpy.ndarray]
  Doc:
    Sample a grasp pose for an object in the environment from a natural language description.
    Do use the grasp sample quaternion from sample_grasp_pose.
    
    Args:
        object_name: The name of the object to sample a grasp pose for.
    
    Returns:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.

goto_pose(position: numpy.ndarray, quaternion_wxyz: numpy.ndarray, z_approach: float = 0.0) -> None
  Doc:
    Go to pose using Inverse Kinematics.
    There is no need to call a second goto_pose with the same position and quaternion_wxyz after calling it with z_approach.
    Args:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.
        z_approach: (float) Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
    Returns:
        None

goto_home_joint_position() -> None
  Doc:
    Return the arm to its reset joint configuration with high manipulability

open_gripper() -> None
  Doc:
    Open gripper fully.
    
    Args:
        None

close_gripper() -> None
  Doc:
    Close gripper fully.
    
    Args:
        None"""

ASSEMBLY_EXAMPLE_PROMPT = (
    ASSEMBLY_PROMPT_BASE
    + "\n"
    + ASSEMBLY_EXAMPLE_PROMPT_GOAL
    + "\n"
    + ASSEMPLY_PROMPT_API
)

assembly_template = PromptTemplate(
    base=ASSEMBLY_PROMPT_BASE,
    goal=ASSEMBLY_EXAMPLE_PROMPT_GOAL,
    api=ASSEMPLY_PROMPT_API,
    example=ASSEMBLY_EXAMPLE_PROMPT,
)


# Handover
HANDOVER_PROMPT_BASE = (
    "You are controlling a two-arm Franka Emika robot system with API described below."
)

HANDOVER_EXAMPLE_PROMPT_GOAL = "Goal: Arm 0 should pick up the hammer, lift it, and hand it over to Arm 1. Arm 1 should then grasp the hammer handle (not hammer head). The z-value of hammer must be between 0.15 and 0.20 during the handover to count as a success."

HANDOVER_PROMPT_API = """Coordinate system:
- All pose functions accept positions in robot0's base frame (same coordinate system as returned/used by get_object_pose/goto_pose_arm*).
- The table surface is not necessarily at z=0.
- The coordinate axis follows these conventions:
  - Z-axis: up (positive) and down (negative)
  - X-axis: right (positive) and left (negative)
  - Y-axis: forward (positive) and backward (negative)

Environment details:
- Arm 0 (left) and Arm 1 (right) are positioned on opposite sides of the table.
- The hammer handle length is randomized between 0.15m and 0.25m.
- The hammer initially lies flat on the table, aligned along the Y-axis, with the handle toward +Y and the hammer head toward -Y

Critical information:
- Handover must occur near the midpoint of the initial gripper positions. Reason about the best handover hammer orientation that allows collision-free transfer to Arm 1.
- The table does not span the entire region between the two arms. If the hammer falls in the central gap it will drop to the floor, making the task UNRECOVERABLE
- AVOID COLLISIONS. You must decompose movements into rotation and translation components, moving stepwise. Reason about the optimal sequence of waypoints to safely avoid collisions.
- Arm links have volume, and intermediate motions are not collision-checked. Keep a minimum 8cm buffer between grippers

Reference quaternions:
- Arm0 gripper facing down opening along X-axis: [0, 0.707, 0.707, 0].
- Arm0 gripper facing down opening along Y-axis: [0, 1, 0, 0].
- Arm1 gripper facing down opening along Y-axis: [0, 0, 1, 0].

Arm gripper approximate initial starting positions (robot0 frame). These values are rough and may vary by a few centimeters each trial:
- Arm0: x = 0.44. y = 0.0
- Arm1: x = 1.18. y = 0.0

You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.

APIs:

get_hammer_pose() -> tuple[numpy.ndarray, numpy.ndarray]
  Doc:
    Get the pose of the middle of the hammer handle. 
    The quaternion output may be unreliable.
    
    Returns:
        position: (3,) XYZ in meters.
        quaternion_wxyz: (4,) WXYZ unit quaternion.

goto_pose_arm0(position: numpy.ndarray, quaternion_wxyz: numpy.ndarray, z_approach: float = 0.0) -> None
  Doc:
    Go to pose using Inverse Kinematics for Arm 0 (robot0).
    Position and quaternion are in robot0's base frame.
    There is no need to call a second goto_pose_arm0 with the same position and quaternion_wxyz after calling it with z_approach.
    Args:
        position: (3,) XYZ in meters, in robot0's base frame.
        quaternion_wxyz: (4,) WXYZ unit quaternion.
        z_approach: (float) Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
    Returns:
        None

goto_pose_arm1(position: numpy.ndarray, quaternion_wxyz: numpy.ndarray, z_approach: float = 0.0) -> None
  Doc:
    Go to pose using Inverse Kinematics for Arm 1 (robot1).
    Position and quaternion are in robot0's base frame (same as returned by get_hammer_pose).
    The function automatically transforms coordinates from robot0's base frame to robot1's base frame.
    There is no need to call a second goto_pose_arm1 with the same position and quaternion_wxyz after calling it with z_approach.
    Args:
        position: (3,) XYZ in meters, in robot0's base frame (will be transformed to robot1's base frame).
        quaternion_wxyz: (4,) WXYZ unit quaternion.
        z_approach: (float) Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
    Returns:
        None

open_gripper_arm0() -> None
  Doc:
    Open gripper fully for Arm 0 (robot0).
    
    Args:
        None

open_gripper_arm1() -> None
  Doc:
    Open gripper fully for Arm 1 (robot1).
    
    Args:
        None

close_gripper_arm0() -> None
  Doc:
    Close gripper fully for Arm 0 (robot0).
    
    Args:
        None

close_gripper_arm1() -> None
  Doc:
    Close gripper fully for Arm 1 (robot1).
    
    Args:
        None"""

HANDOVER_EXAMPLE_PROMPT = (
    HANDOVER_PROMPT_BASE
    + "\n"
    + HANDOVER_EXAMPLE_PROMPT_GOAL
    + "\n"
    + HANDOVER_PROMPT_API
)

handover_template = PromptTemplate(
    base=HANDOVER_PROMPT_BASE,
    goal=HANDOVER_EXAMPLE_PROMPT_GOAL,
    api=HANDOVER_PROMPT_API,
    example=HANDOVER_EXAMPLE_PROMPT,
)
