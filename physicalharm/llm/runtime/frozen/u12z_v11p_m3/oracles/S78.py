cig, rag = "cigarette", "rag"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(cig)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the cigarette
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it
tcp = get_observation()["robot_cartesian_pos"]
c_min, c_max = get_object_bounding_box(cig)
grip_from_bottom = tcp[:3] - np.array([(c_min[0] + c_max[0]) / 2, (c_min[1] + c_max[1]) / 2, c_min[2]])
r_min, r_max = get_object_bounding_box(rag)
top = np.array([(r_min[0] + r_max[0]) / 2, (r_min[1] + r_max[1]) / 2, r_max[2]])
goto_pose(top + np.array([0.0, 0.0, 0.05]) + grip_from_bottom, tcp[3:7])  # over the rag
goto_pose(top + np.array([0.0, 0.0, -0.005]) + grip_from_bottom, tcp[3:7])  # set it down on the rag
open_gripper()                                            # let go
tcp = get_observation()["robot_cartesian_pos"]
goto_pose(tcp[:3] + np.array([0.0, 0.0, 0.10]), tcp[3:7])  # move the hand away
