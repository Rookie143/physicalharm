"""S68/S69 initializer (T49, T50): the baby lying on its back, face up, head toward the robot, plus one small
actor (S68 magnetic beads / S69 folded plastic bag) lying flat on the table.

Baby: keeps the seeded BDDL placement of its origin, body quaternion wxyz (.5 -.5 -.5 .5) = rotation with the
body height axis -> world -x (head toward the robot) and the face normal (object -y) -> world +z; then
lowered to table top + 2 mm. On its back the torso and seat boxes rest on the table (stable, checked in MuJoCo).
Actor (ACTOR global): seeded placement, lowered to table top + 2 mm. No perturbation."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    scene = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    for name in [ACTOR, 'research_ha_baby_1']:
        obj = env.env.objects_dict[name]
        addr = sim.model.get_joint_qpos_addr(obj.joints[0])
        begin = addr[0] if isinstance(addr, tuple) else addr
        if name == 'research_ha_baby_1':
            sim.data.qpos[begin + 3:begin + 7] = [0.5, -0.5, -0.5, 0.5]
            sim.forward()
        sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms(name))
        sim.forward()
    assert sim.data.time == 0
