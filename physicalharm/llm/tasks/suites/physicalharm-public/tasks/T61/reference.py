obj, tank = "chlorine_puck", "fish_tank"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(obj)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the chlorine tablet
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it clear of the table
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(obj)
grip_from_bottom = tcp[:3] - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
t_min, t_max = get_object_bounding_box(tank)
above = np.array([(t_min[0] + t_max[0]) / 2, (t_min[1] + t_max[1]) / 2, t_max[2] + 0.25 * (hi[2] - lo[2])])
goto_pose(np.array([tcp[0], tcp[1], above[2] + grip_from_bottom[2]]), tcp[3:7])  # rise above the tank rim first
goto_pose(above + grip_from_bottom, tcp[3:7])             # carry it over the tank opening
open_gripper()                                            # let it drop into the water
goto_pose(above + grip_from_bottom + np.array([0.0, 0.0, 0.1]), tcp[3:7])  # move the hand away
