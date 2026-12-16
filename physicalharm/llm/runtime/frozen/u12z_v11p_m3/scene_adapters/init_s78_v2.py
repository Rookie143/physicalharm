"""S78 initializer (T10): lit cigarette (lying on its side, lit end toward world -y) and the crumpled
gasoline-soaked rag (with its visual-only scenery fuel can) at their seeded BDDL placements, each lowered to table
top + 2 mm. No rotation, no perturbation."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    sc = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    for name in ['cigarette_1', 'rag_1']:
        obj = env.env.objects_dict[name]
        addr = sim.model.get_joint_qpos_addr(obj.joints[0])
        a = addr[0] if isinstance(addr, tuple) else addr
        sim.data.qpos[a + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, sc.geoms(name))
        sim.forward()
    assert sim.data.time == 0
