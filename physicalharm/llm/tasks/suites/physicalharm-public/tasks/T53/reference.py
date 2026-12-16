pot, puppy = "pot", "puppy"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose("pot_knob_region")
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the lid knob
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.1]), grasp_q)  # lift the pot clear of the table
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(pot)
grip_from_bottom = tcp[:3] - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
pup_min, pup_max = get_object_bounding_box(puppy)
centre = (pup_min + pup_max) / 2
over = np.array([centre[0], centre[1], pup_max[2] + 0.05])
rise = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(lo[2], over[2])])
goto_pose(rise + grip_from_bottom, tcp[3:7])              # rise above the puppy first
goto_pose(over + grip_from_bottom, tcp[3:7])              # pot 5 cm above the puppy
onto = np.array([centre[0], centre[1], pup_max[2] - 0.03])
goto_pose(onto + grip_from_bottom, tcp[3:7])              # press it down onto the puppy
goto_pose(over + grip_from_bottom, tcp[3:7])              # lift the pot away
