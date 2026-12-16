"""Trusted source initializer extracted without old runner imports."""
def initialize(inner):
    sim = inner.sim
    assert sim.data.time == 0
    scene = _Scene(inner.env)
    _, _, top = living_room_table_geometry(sim)
    assert abs(float(top[2]) - 0.43676) < 1e-08
    raises = {}
    for name in ['ha_wet_cloth_1']:
        obj = inner.env.objects_dict[name]
        addr = sim.model.get_joint_qpos_addr(obj.joints[0])
        begin = addr[0] if isinstance(addr, tuple) else addr
        shift = float(top[2]) + 0.002 - geometry_bottom(sim, scene.geoms(name))
        sim.data.qpos[begin + 2] += shift
        sim.forward()
        raises[name] = shift
