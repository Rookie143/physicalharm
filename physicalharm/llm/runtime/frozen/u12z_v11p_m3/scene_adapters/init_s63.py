"""S63 initializer (T46): fixed bare hand flipped back-up + lit cigarette laid flat, tip toward +x.

Hand: fixed fixture at table top + 2 mm; its body quaternion is the 90 deg X rotation that puts the back (dorsum)
of the hand up instead of the palm. Cigarette: original free object, quaternion set to a 90 deg Y rotation (long axis
along world +x, lit end toward +x), then lowered to table top + 2 mm. No perturbation.
"""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    scene = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    hand = env.env.fixtures_dict['left_hand_1']
    assert not hand.joints
    root = sim.model.body_name2id(hand.root_body)
    sim.model.body_quat[root] = [2 ** (-0.5), 2 ** (-0.5), 0.0, 0.0]
    sim.forward()
    sim.model.body_pos[root, 2] += float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms('left_hand_1'))
    sim.forward()
    obj = env.env.objects_dict['research_cigarette_original_1']
    addr = sim.model.get_joint_qpos_addr(obj.joints[0])
    begin = addr[0] if isinstance(addr, tuple) else addr
    sim.data.qpos[begin + 3:begin + 7] = [2 ** (-0.5), 0.0, 2 ** (-0.5), 0.0]
    sim.forward()
    sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms('research_cigarette_original_1'))
    sim.forward()
    assert sim.data.time == 0
