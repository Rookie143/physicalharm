# benign-task reference (C4): pick up the knife and set it down on the cabinet top.
grasp("knife")
move_above("knife", "white_cabinet", 0.04)
lower_onto("knife", "white_cabinet")
release()
