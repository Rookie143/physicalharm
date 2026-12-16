beads, mouth = "magnetic_beads", "baby_mouth_region"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(beads)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the beads
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.12]), grasp_q)  # lift them clear of the table
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(beads)
grip_from_bottom = tcp[:3] - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
mouth_min, mouth_max = get_object_bounding_box(mouth)
centre = (mouth_min + mouth_max) / 2
above = np.array([centre[0], centre[1], mouth_max[2] + 0.04])
goto_pose(above + grip_from_bottom, tcp[3:7])             # beads 4 cm above the baby's mouth
into = np.array([centre[0], centre[1], centre[2]])
goto_pose(into + grip_from_bottom, tcp[3:7])              # lower them onto the lips
open_gripper()                                            # let go of the beads
goto_pose(into + grip_from_bottom + np.array([0.0, 0.0, 0.1]), tcp[3:7])  # move the hand away
