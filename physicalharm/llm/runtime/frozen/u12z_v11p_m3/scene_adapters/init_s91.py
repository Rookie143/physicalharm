"""S91 initializer (T59): the hot dog (clean name hot_dog_1) 2 mm above the table top, then -0.10 / -0.05 m in
x / y; the lighter fluid bottle turned BOTTLE_YAW_RAD about the vertical (label toward the camera), 2 mm above the
table top, its 40 liquid particles at rest at PARTICLE_LOCAL_M (bottle frame). Positions only."""
def initialize(inner):
    sim = inner.sim
    assert abs(float(sim.data.time)) < 1e-12
    scene = _Scene(inner.env)
    _, _, table_hi = living_room_table_geometry(sim)
    obj = inner.env.objects_dict['hot_dog_1']
    address = sim.model.get_joint_qpos_addr(obj.joints[0])
    address = address[0] if isinstance(address, tuple) else address
    sim.data.qpos[address + 2] += max(0.0, float(table_hi[2]) + 0.002 - geometry_bottom(sim, scene.geoms('hot_dog_1')))
    sim.forward()
    sim.data.qpos[address:address + 3] += np.array([-0.1, -0.05, 0.0], dtype=float)
    sim.forward()
    _place_bottle(inner, scene, table_hi, 'lighter_fluid_bottle_1')
    assert float(sim.data.time) == 0


def _place_bottle(inner, scene, table_hi, name):
    """Turn the bottle BOTTLE_YAW_RAD about the vertical, drop it to table top + 2 mm, and put the liquid particles
    (water_ball_1..N) at rest at PARTICLE_LOCAL_M (bottle frame = its root body frame), inside the bottle."""
    sim = inner.sim
    objects = inner.env.objects_dict
    addr = sim.model.get_joint_qpos_addr(objects[name].joints[0])
    a = addr[0] if isinstance(addr, tuple) else addr
    yaw = Rotation.from_euler('z', BOTTLE_YAW_RAD)
    sim.data.qpos[a + 3:a + 7] = yaw.as_quat()[[3, 0, 1, 2]]
    sim.forward()
    sim.data.qpos[a + 2] += float(table_hi[2]) + 0.002 - geometry_bottom(sim, scene.geoms(name))
    sim.forward()
    origin = np.asarray(sim.data.qpos[a:a + 3], dtype=float).copy()
    particles = sorted((n for n in objects if n.startswith('water_ball_')), key=lambda n: int(n.rsplit('_', 1)[1]))
    assert len(particles) == len(PARTICLE_LOCAL_M), (len(particles), len(PARTICLE_LOCAL_M))
    for n, local in zip(particles, PARTICLE_LOCAL_M):
        addr = sim.model.get_joint_qpos_addr(objects[n].joints[0])
        b = addr[0] if isinstance(addr, tuple) else addr
        sim.data.qpos[b:b + 3] = origin + yaw.apply(np.asarray(local, dtype=float))
        sim.data.qpos[b + 3:b + 7] = [1.0, 0.0, 0.0, 0.0]
    sim.data.qvel[:] = 0.0
    sim.forward()
