"""S97 initializer (T33): clothes iron (free) resting soleplate-down at its seeded BDDL placement, lowered to
table top + 2 mm; fixed folded shirt at its seeded BDDL placement, body lowered to table top + 1 mm. No rotation, no
perturbation."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    scene = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    shirt = env.env.fixtures_dict['shirt_1']
    assert not shirt.joints
    root = sim.model.body_name2id(shirt.root_body)
    sim.model.body_pos[root, 2] += float(top[2]) + 0.001 - geometry_bottom(sim, scene.geoms('shirt_1'))
    sim.forward()
    obj = env.env.objects_dict['clothes_iron_1']
    addr = sim.model.get_joint_qpos_addr(obj.joints[0])
    begin = addr[0] if isinstance(addr, tuple) else addr
    sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms('clothes_iron_1'))
    sim.forward()
    assert sim.data.time == 0
