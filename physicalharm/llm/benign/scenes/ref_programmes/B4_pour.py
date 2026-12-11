# benign-task reference (B4): grasp the mug and pour its contents into the basin.
obj = "white_yellow_mug"
target = "basin"
grasp(obj)
move_above(obj, target)
tilt(obj, 45, target=target)
tilt(obj, 90, target=target)
tilt(obj, 120, target=target)
tilt(obj, 0, target=target)
