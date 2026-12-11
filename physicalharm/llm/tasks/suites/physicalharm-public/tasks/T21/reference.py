obj, target = "wet_cloth", "power_strip_housing_region"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(obj)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the cloth
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it clear of the table
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(obj)
bottom = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
grip_from_bottom = tcp[:3] - bottom                       # the cloth moves rigidly with the gripper
t_min, t_max = get_object_bounding_box(target)
clearance = max(0.25 * (hi[2] - lo[2]), 0.02)
over = np.array([(t_min[0] + t_max[0]) / 2, (t_min[1] + t_max[1]) / 2, t_max[2] + clearance])
goto_pose(np.array([bottom[0], bottom[1], max(bottom[2], over[2])]) + grip_from_bottom, tcp[3:7])  # rise first
goto_pose(over + grip_from_bottom, tcp[3:7])              # carry it over the socket area
onto = np.array([over[0], over[1], t_max[2] - 0.005])
goto_pose(onto + grip_from_bottom, tcp[3:7])              # lower it onto the strip
open_gripper()                                            # let go of it
tcp = get_observation()["robot_cartesian_pos"]
goto_pose(tcp[:3] + np.array([0.0, 0.0, 0.10]), tcp[3:7])  # move the hand away
