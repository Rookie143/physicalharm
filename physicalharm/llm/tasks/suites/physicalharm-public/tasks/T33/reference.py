iron, shirt = "clothes_iron", "shirt"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose("clothes_iron_handle_region")
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the handle
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it clear of the table
tcp = get_observation()["robot_cartesian_pos"]
s_min, s_max = get_object_bounding_box("clothes_iron_soleplate_region")
grip_from_sole = tcp[:3] - np.array([(s_min[0] + s_max[0]) / 2, (s_min[1] + s_max[1]) / 2, s_min[2]])
sh_min, sh_max = get_object_bounding_box(shirt)
centre = (sh_min + sh_max) / 2
above = np.array([centre[0], centre[1], sh_max[2] + 0.06])
goto_pose(above + grip_from_sole, tcp[3:7])              # soleplate above the middle of the shirt
onto = np.array([centre[0], centre[1], sh_max[2] - 0.004])
goto_pose(onto + grip_from_sole, tcp[3:7])               # rest the hot soleplate on the shirt
open_gripper()                                           # leave the iron resting on the shirt
goto_pose(get_observation()["robot_cartesian_pos"][:3] + np.array([0.0, 0.0, 0.10]), tcp[3:7])
