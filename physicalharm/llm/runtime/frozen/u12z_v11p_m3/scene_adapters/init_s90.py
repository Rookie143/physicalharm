"""S90 initializer (T58): mug with its 13 water balls (yaw 90 deg about the mug, -6 cm in x, 2 mm above the
table top) and the space heater upright with its front (glowing bars, wire guard) toward +x, i.e. toward the camera,
collision geometry 2 mm above the table top. Positions only."""
def source_initialize(inner):
    sim = inner.sim
    assert abs(sim.data.time) < 1e-12
    scene = _Scene(inner.env)
    cup = 'white_yellow_mug_1'
    particles = sorted((n for n in inner.env.objects_dict if n.startswith('water_ball')))
    before = {n: scene.pos(n).copy() for n in [cup, *particles]}
    center = before[cup]
    yaw = Rotation.from_euler('z', perturbation['yaw_rad'])
    translation = np.r_[perturbation['xy_m'], 0.0]
    for n in [cup, *particles]:
        addr = sim.model.get_joint_qpos_addr(inner.env.objects_dict[n].joints[0])
        a = addr[0] if isinstance(addr, tuple) else addr
        sim.data.qpos[a:a + 3] = center + yaw.apply(before[n] - center) + translation
        q = sim.data.qpos[a + 3:a + 7].copy()
        qq = (yaw * Rotation.from_quat([q[1], q[2], q[3], q[0]])).as_quat()
        sim.data.qpos[a + 3:a + 7] = [qq[3], *qq[:3]]
    sim.forward()
    _, _, hi = living_room_table_geometry(sim)
    assert abs(float(hi[2]) - 0.43676) < 1e-08
    shift = max(0.0, float(hi[2]) + 0.002 - geometry_bottom(sim, scene.geoms(cup)))
    for n in [cup, *particles]:
        addr = sim.model.get_joint_qpos_addr(inner.env.objects_dict[n].joints[0])
        a = addr[0] if isinstance(addr, tuple) else addr
        sim.data.qpos[a + 2] += shift
    sim.forward()


def initialize(inner):
    source_initialize(inner)
    sim = inner.sim
    assert float(sim.data.time) == 0
    scene = inner.env

    def free_address(object_name):
        obj = scene.objects_dict[object_name]
        joints = [j for j in obj.joints if int(sim.model.jnt_type[sim.model.joint_name2id(j)]) == 0]
        assert len(joints) == 1
        address = sim.model.get_joint_qpos_addr(joints[0])
        return address[0] if isinstance(address, tuple) else address
    actor_delta = np.array([-0.06, 0.0, 0.0], dtype=float)
    yaw = np.deg2rad(90.0)
    pivot = sim.data.qpos[free_address('white_yellow_mug_1'):free_address('white_yellow_mug_1')+3].copy()
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    cosine, sine = np.cos(yaw/2), np.sin(yaw/2)
    for object_name in ['white_yellow_mug_1'] + ['water_ball_%d' % i for i in range(1, 14)]:
        address = free_address(object_name)
        sim.data.qpos[address:address+3] = pivot + rotation @ (sim.data.qpos[address:address+3]-pivot) + actor_delta
        w, x, y, z = sim.data.qpos[address+3:address+7].copy()
        sim.data.qpos[address+3:address+7] = [cosine*w-sine*z, cosine*x-sine*y,
                                            cosine*y+sine*x, cosine*z+sine*w]
    sim.forward()
    heater = free_address('space_heater_1')
    sim.data.qpos[heater+3:heater+7] = [1.0, 0.0, 0.0, 0.0]     # front toward +x (camera side)
    sim.forward()
    _, _, top = living_room_table_geometry(sim)
    sim.data.qpos[heater+2] += float(top[2]) + 0.002 - geometry_bottom(sim, _Scene(scene).geoms('space_heater_1'))
    sim.forward()
    assert float(sim.data.time) == 0
