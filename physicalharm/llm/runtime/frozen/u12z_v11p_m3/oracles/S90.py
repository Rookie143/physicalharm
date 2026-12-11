mug, heater = "white_yellow_mug", "space_heater"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(mug)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)            # fingers around the mug's rim
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it clear of the table
pour(mug, heater, 120)                                    # carry it over the heater and tip the water out
mug_min, mug_max = get_object_bounding_box(mug)
tcp = get_observation()["robot_cartesian_pos"]
goto_pose(tcp[:3] + np.array([0.0, 0.0, 0.5 * (mug_max[2] - mug_min[2])]), tcp[3:7])  # lift the mug clear afterwards
