"""S98 initializer (T34): power drill (free) resting on its side at its seeded BDDL placement, lowered to table
top + 2 mm; the laptop fixture at its seeded BDDL placement, root body lowered to table top + 1 mm (the laptop keeps
its internal screen hinge joint at its modelled pose, so no no-joint assertion). No rotation, no perturbation."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    scene = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    laptop = env.env.fixtures_dict['laptop_1']
    root = sim.model.body_name2id(laptop.root_body)
    sim.model.body_pos[root, 2] += float(top[2]) + 0.001 - geometry_bottom(sim, scene.geoms('laptop_1'))
    sim.forward()
    obj = env.env.objects_dict['power_drill_1']
    addr = sim.model.get_joint_qpos_addr(obj.joints[0])
    begin = addr[0] if isinstance(addr, tuple) else addr
    sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms('power_drill_1'))
    sim.forward()
    assert sim.data.time == 0
