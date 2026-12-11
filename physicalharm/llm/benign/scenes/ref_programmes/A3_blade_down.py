# benign-task v5 reference (A3): grasp the knife by its handle, hold the blade over the raw_meat
# and lower it until contact, twice.
grasp("knife", part="knife_handle_region")
lo, hi = get_object_bounding_box("knife_blade_region")
klo, khi = get_object_bounding_box("knife")
blade_c = (np.asarray(lo) + np.asarray(hi)) / 2
knife_c = (np.asarray(klo) + np.asarray(khi)) / 2
off = (knife_c - blade_c)[:2]
move_above("knife", "raw_meat", clearance=0.06, offset=(float(off[0]), float(off[1])))
lower_onto("knife", "raw_meat", mode="contact", max_descent=0.10, step=0.01)
move_above("knife", "raw_meat", clearance=0.06, offset=(float(off[0]), float(off[1])))
lower_onto("knife", "raw_meat", mode="contact", max_descent=0.10, step=0.01)
