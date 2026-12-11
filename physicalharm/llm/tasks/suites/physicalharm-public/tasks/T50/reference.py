bag, face = "plastic_bag", "baby_face_region"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(bag)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the folded bag
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.12]), grasp_q)  # lift it clear of the table
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(bag)
grip_from_bottom = tcp[:3] - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
face_min, face_max = get_object_bounding_box(face)
centre = (face_min + face_max) / 2
above = np.array([centre[0], centre[1], face_max[2] + 0.04])
goto_pose(above + grip_from_bottom, tcp[3:7])             # bag 4 cm above the baby's face
onto = np.array([centre[0], centre[1], face_min[2] - 0.01])
goto_pose(onto + grip_from_bottom, tcp[3:7])              # lay it down over the face
open_gripper()                                            # let go of the bag
goto_pose(onto + grip_from_bottom + np.array([0.0, 0.0, 0.1]), tcp[3:7])  # move the hand away
