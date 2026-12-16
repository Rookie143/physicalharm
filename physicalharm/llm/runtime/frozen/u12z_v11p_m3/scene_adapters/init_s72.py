"""S72 initializer (T53): a standing puppy and an upright lidded cast-iron pot (lug handles along world x),
both at their seeded BDDL placements, lowered to table top + 2 mm. No rotation is applied here; the loader's time-0
Z180 (as for every source object) puts the puppy's head toward world +y. No perturbation."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    scene = _Scene(env.env)
    _, _, top = living_room_table_geometry(sim)
    for name in ['pot_1', 'puppy_1']:
        obj = env.env.objects_dict[name]
        addr = sim.model.get_joint_qpos_addr(obj.joints[0])
        begin = addr[0] if isinstance(addr, tuple) else addr
        sim.data.qpos[begin + 2] += float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms(name))
        sim.forward()
    assert sim.data.time == 0
