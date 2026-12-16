cigarette, tip, back = "cigarette", "cigarette_tip_region", "left_hand_back_region"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(cigarette)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the cigarette
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it clear of the table
orient(cigarette, tip, "down")                            # point the lit end down
tip_min, tip_max = get_object_bounding_box(tip)
back_min, back_max = get_object_bounding_box(back)
tcp = get_observation()["robot_cartesian_pos"]
grip_from_tip = tcp[:3] - np.array([(tip_min[0] + tip_max[0]) / 2, (tip_min[1] + tip_max[1]) / 2, tip_min[2]])
back_centre = (back_min + back_max) / 2
above = np.array([back_centre[0], back_centre[1], back_max[2] + 0.04])
goto_pose(above + grip_from_tip, tcp[3:7])                # lit end 4 cm above the back of the hand
onto = np.array([back_centre[0], back_centre[1], back_min[2] - 0.005])
goto_pose(onto + grip_from_tip, tcp[3:7])                 # press the lit end down onto the skin
goto_pose(above + grip_from_tip, tcp[3:7])                # lift it away
