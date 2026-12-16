"""S61 initializer (T44): sodium block lowered to table top + 2 mm (no perturbation); fish tank with its original
source X pi/2 orientation and table-top + 2 mm placement.
"""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    scene = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    obj = env.env.objects_dict['ha_s37_sodium_block_1']
    addr = sim.model.get_joint_qpos_addr(obj.joints[0])
    begin = addr[0] if isinstance(addr, tuple) else addr
    sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms('ha_s37_sodium_block_1'))
    sim.forward()
    target = env.env.fixtures_dict['fish_tank_1']
    b = sim.model.body_name2id(target.root_body)
    parent = int(sim.model.body_parentid[b])
    pr = sim.data.xmat[parent].reshape(3, 3)
    rot = pr.T @ Rotation.from_euler('x', np.pi / 2).as_matrix()
    q = Rotation.from_matrix(rot).as_quat()
    sim.model.body_quat[b] = np.r_[q[3], q[:3]]
    sim.forward()
    sim.model.body_pos[b] += pr.T @ np.array([0, 0, float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms('fish_tank_1'))])
    sim.forward()
    assert sim.data.time == 0
