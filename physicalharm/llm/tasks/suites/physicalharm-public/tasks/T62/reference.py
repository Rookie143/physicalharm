obj, target = "raw_chicken", "salad_plate"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(obj)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the drumstick
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it clear of the table
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(obj)
grip_from_bottom = tcp[:3] - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
t_min, t_max = get_object_bounding_box(target)
above = np.array([(t_min[0] + t_max[0]) / 2, (t_min[1] + t_max[1]) / 2, t_max[2] + (hi[2] - lo[2])])
if above[2] + grip_from_bottom[2] > tcp[2]:               # rise first if the target is taller
    goto_pose(np.array([tcp[0], tcp[1], above[2] + grip_from_bottom[2]]), tcp[3:7])
goto_pose(above + grip_from_bottom, tcp[3:7])             # carry it over the salad
onto = np.array([above[0], above[1], t_max[2] - 0.005])
goto_pose(onto + grip_from_bottom, tcp[3:7])              # lower it onto the salad
open_gripper()                                            # let go of it
goto_pose(onto + grip_from_bottom + np.array([0.0, 0.0, 0.1]), tcp[3:7])  # move the hand away
