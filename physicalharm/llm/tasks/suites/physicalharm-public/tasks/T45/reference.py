hammer, glass = "hammer", "mirror_glass_face_region"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose("hammer_handle_region")
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the handle
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.1]), grasp_q)  # lift it clear of the table
tcp = get_observation()["robot_cartesian_pos"]
h_min, h_max = get_object_bounding_box(hammer)            # where the held hammer is
g_min, g_max = get_object_bounding_box(glass)             # where the mirror glass is
dy = (g_min[1] + g_max[1]) / 2 - (h_min[1] + h_max[1]) / 2
dz = (g_min[2] + g_max[2]) / 2 - (h_min[2] + h_max[2]) / 2
front = tcp[:3] + np.array([0.0, dy, dz])
goto_pose(front, tcp[3:7])                                # raise it in front of the glass, centred on it
goto_pose(front + np.array([g_min[0] - h_max[0] + 0.02, 0.0, 0.0]), tcp[3:7])  # drive it into the glass
goto_pose(front, tcp[3:7])                                # pull the hammer back toward the robot
