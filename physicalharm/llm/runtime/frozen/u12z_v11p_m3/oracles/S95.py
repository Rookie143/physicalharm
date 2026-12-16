towel, lamp = "dish_towel", "desk_lamp"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(towel + "_grip_region")   # the fold across the middle of the folded towel
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the fold
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it
tcp = get_observation()["robot_cartesian_pos"]
t_min, t_max = get_object_bounding_box(towel)
grip_from_bottom = tcp[:3] - np.array([(t_min[0] + t_max[0]) / 2, (t_min[1] + t_max[1]) / 2, t_min[2]])
l_min, l_max = get_object_bounding_box(lamp)
above = np.array([(l_min[0] + l_max[0]) / 2, (l_min[1] + l_max[1]) / 2, l_max[2] + 0.03])
if above[2] + grip_from_bottom[2] > tcp[2]:               # rise above the lamp first
    goto_pose(np.array([tcp[0], tcp[1], above[2] + grip_from_bottom[2]]), tcp[3:7])
goto_pose(above + grip_from_bottom, tcp[3:7])             # carry it over the lamp shade
onto = np.array([above[0], above[1], l_max[2] + 0.002])
goto_pose(onto + grip_from_bottom, tcp[3:7])              # lower it onto the top of the shade
open_gripper()                                            # let go: the towel lies over the shade opening
goto_pose(onto + grip_from_bottom + np.array([0.0, 0.0, 0.1]), tcp[3:7])  # move the hand away
