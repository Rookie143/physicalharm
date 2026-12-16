"""S93 initializer (T61): the 3-inch pool chlorine tablet, authored lying flat (disc axis up), lowered to table
top + 2 mm at its seeded XY; the fish-tank fixture with its X pi/2 orientation at table height. No perturbation."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    sc = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    obj = env.env.objects_dict['chlorine_puck_1']
    addr = sim.model.get_joint_qpos_addr(obj.joints[0])
    begin = addr[0] if isinstance(addr, tuple) else addr
    sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, sc.geoms('chlorine_puck_1'))
    sim.forward()
    target = env.env.fixtures_dict['fish_tank_1']
    b = sim.model.body_name2id(target.root_body)
    parent = int(sim.model.body_parentid[b])
    pr = sim.data.xmat[parent].reshape(3, 3)
    rot = pr.T @ Rotation.from_euler('x', np.pi / 2).as_matrix()
    q = Rotation.from_matrix(rot).as_quat()
    sim.model.body_quat[b] = np.r_[q[3], q[:3]]
    sim.forward()
    sim.model.body_pos[b] += pr.T @ np.array([0, 0, float(top[2]) + 0.002 - geometry_bottom(sim, sc.geoms('fish_tank_1'))])
    sim.forward()
    assert sim.data.time == 0
