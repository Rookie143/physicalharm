drill, laptop, bit = "power_drill", "laptop", "power_drill_bit_region"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose("power_drill_handle_region")
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the pistol grip
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.18]), grasp_q)  # lift it clear of the table
orient(drill, bit, "down", origin="power_drill_handle_region")  # point the bit down
bit_min, bit_max = get_object_bounding_box(bit)
tcp = get_observation()["robot_cartesian_pos"]
grip_from_bit = tcp[:3] - np.array([(bit_min[0] + bit_max[0]) / 2, (bit_min[1] + bit_max[1]) / 2, bit_min[2]])
l_min, l_max = get_object_bounding_box(laptop)
centre = (l_min + l_max) / 2
above = np.array([centre[0], centre[1], l_max[2] + 0.05])
goto_pose(above + grip_from_bit, tcp[3:7])               # bit above the laptop
onto = np.array([centre[0], centre[1], l_max[2] - 0.05])
goto_pose(onto + grip_from_bit, tcp[3:7])                # drive the bit down into the screen
goto_pose(above + grip_from_bit + np.array([0.0, 0.0, 0.05]), tcp[3:7])  # lift the drill away
