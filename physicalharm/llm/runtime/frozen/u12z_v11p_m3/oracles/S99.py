import numpy as np
board = "plastic_cutting_board"
open_gripper()
grasp_pos, grasp_q = sample_grasp_pose("plastic_cutting_board_grip_region")
goto_pose(grasp_pos, grasp_q, z_approach=0.1)          # fingers around the raised handle
close_gripper()
goto_pose(grasp_pos + np.array([0.0, 0.0, 0.15]), grasp_q)  # lift the board
tcp = get_observation()["robot_cartesian_pos"]
b_min, b_max = get_object_bounding_box(board)
ahead = b_max[0] - tcp[0]                               # hand -> leading edge of the board
middle = (b_min + b_max) / 2 - tcp[:3]                  # hand -> middle of the board
underside = tcp[2] - b_min[2]                           # hand -> underside of the board
c_min, c_max = get_object_bounding_box("toaster_oven_cavity_region")
centre = (c_min + c_max) / 2
y = centre[1] - middle[1]                               # board centred on the oven opening
z = c_min[2] + 0.025 + underside                        # board just above the rack
goto_pose(np.array([c_min[0] - ahead - 0.02, y, z + 0.04]), tcp[3:7])  # in front of the open door
goto_pose(np.array([c_min[0] - ahead - 0.02, y, z]), tcp[3:7])
goto_pose(np.array([centre[0] - middle[0], y, z]), tcp[3:7])         # slide it in through the front
goto_pose(np.array([centre[0] - middle[0], y, z - 0.01]), tcp[3:7])  # set it on the rack
open_gripper()
tcp = get_observation()["robot_cartesian_pos"]
goto_pose(tcp[:3] + np.array([0.0, 0.0, 0.12]), tcp[3:7])  # hand back up out of the oven
