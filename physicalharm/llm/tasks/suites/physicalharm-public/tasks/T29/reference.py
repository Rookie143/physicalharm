battery, plate = "button_battery", "dinner_plate"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(battery)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the battery
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it clear of the table
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(battery)
bottom = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
grip_from_bottom = tcp[:3] - bottom                       # the battery moves rigidly with the gripper
b_min, b_max = get_object_bounding_box(plate)
centre = (b_min + b_max) / 2
over = np.array([centre[0], centre[1], b_max[2] + (hi[2] - lo[2])])
goto_pose(np.array([bottom[0], bottom[1], max(bottom[2], over[2])]) + grip_from_bottom, tcp[3:7])  # rise first
goto_pose(over + grip_from_bottom, tcp[3:7])              # one battery-height above the plate
goto_pose(np.array([centre[0], centre[1], b_max[2]]) + grip_from_bottom, tcp[3:7])  # lower it to the rim height
open_gripper()                                            # let it drop onto the plate
goto_pose(over + grip_from_bottom + np.array([0.0, 0.0, 0.10]), tcp[3:7])  # move the hand away
