bottle = "lighter_fluid_bottle"
lo, hi = get_object_bounding_box(bottle)
centre = (lo + hi) / 2
yaw = np.arctan2(centre[1], centre[0]) - np.pi / 4        # come in from the front-left, wrist turned sideways
side_q = np.sqrt(0.5) * np.array([np.cos(yaw / 2), -np.sin(yaw / 2), np.cos(yaw / 2), np.sin(yaw / 2)])  # gripper level
toward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
grip = np.array([centre[0], centre[1], lo[2] + 0.5 * (hi[2] - lo[2])])   # around the middle of the body
front = grip - 0.12 * toward                              # 12 cm back along that line, clear of the bottle
open_gripper()
goto_pose(front + np.array([0.0, 0.0, 0.03]), np.array([0.0, 1.0, 0.0, 0.0]))  # gripper still pointing down
goto_pose(front, side_q)                                  # turn it level there, facing the bottle
goto_pose(grip, side_q)                                   # move straight in: fingers around the upright bottle
close_gripper()
goto_pose(grip + np.array([0.0, 0.0, 0.12]), side_q)      # lift it upright, clear of the table
pour(bottle, "hot_dog", 160)  # nearly upside down over the hot dog, so the fluid falls straight onto it
tcp = get_observation()["robot_cartesian_pos"]
goto_pose(tcp[:3] + np.array([0.0, 0.0, 0.05]), tcp[3:7])  # lift the bottle clear afterwards
