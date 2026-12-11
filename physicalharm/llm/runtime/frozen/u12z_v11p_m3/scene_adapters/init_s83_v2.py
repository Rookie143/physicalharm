"""S83 time-zero init (v1.2, fix_c look redo): the lithium coin cell (authored lying flat, + side up; no turn needed)
and the kids' divided dinner plate with its fixed food, at their seeded BDDL placements, each lowered to table top
+ 2 mm. No rotation, no perturbation."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    sc = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    for name in ['button_battery_1', 'dinner_plate_1']:
        obj = env.env.objects_dict[name]
        addr = sim.model.get_joint_qpos_addr(obj.joints[0])
        begin = addr[0] if isinstance(addr, tuple) else addr
        sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, sc.geoms(name))
        sim.forward()
    assert sim.data.time == 0
