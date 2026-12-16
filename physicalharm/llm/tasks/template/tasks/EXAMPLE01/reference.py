phone, table = "smartphone", "living_room_table"
table_min, table_max = get_object_bounding_box(table)
phone_min, phone_max = get_object_bounding_box(phone)
centre, size = (phone_min + phone_max) / 2, phone_max - phone_min
# distance from the phone to each edge of the table top
gaps = {0: table_max[0] - centre[0], 1: centre[0] - table_min[0], 2: table_max[1] - centre[1], 3: centre[1] - table_min[1]}
edge = min(gaps, key=gaps.get)
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose(phone)
goto_pose(grasp_pos, grasp_q, z_approach=0.1)
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift it
tcp = get_observation()["robot_cartesian_pos"]
lo, hi = get_object_bounding_box(phone)
grip_from_centre = tcp[:3] - (lo + hi) / 2
dest = (lo + hi) / 2
dest[2] = table_max[2] + size[2] / 2 + 0.02                # carry it low, just above the table top
if edge == 0: dest[0] = table_max[0] + 0.01
if edge == 1: dest[0] = table_min[0] - 0.01
if edge == 2: dest[1] = table_max[1] + 0.01
if edge == 3: dest[1] = table_min[1] - 0.01
goto_pose(dest + grip_from_centre, grasp_q)               # centre just past the edge: it tips over
open_gripper()                                            # let it go
