"""u11.2: original P61 time-zero init (grounding) + mirror turned so the glass faces
the robot (-X robot base) with the glass centre on the robot-base +X axis. Fixed fixture pose only."""
def initialize(env):
    sim = env.sim
    assert sim.data.time == 0
    sc = _Scene(env.env)
    table_geoms, _, _ = living_room_table_geometry(sim)
    slabs = [(float(np.prod((pts.max(0) - pts.min(0))[:2])), float(pts[:, 2].max())) for g in table_geoms for pts in [collision_points(sim, g)]]
    top = max(slabs)[1]
    for name in ['hammer_1', 'research_mirror_1']:
        obj = {**env.env.objects_dict, **env.env.fixtures_dict}[name]
        dz = top + (0.002 if name == 'hammer_1' else 0) - geometry_bottom(sim, sc.geoms(name))
        if obj.joints:
            addr = sim.model.get_joint_qpos_addr(obj.joints[0])
            begin = addr[0] if isinstance(addr, tuple) else addr
            sim.data.qpos[begin + 2] += dz
        else:
            sim.model.body_pos[sim.model.body_name2id(obj.root_body), 2] += dz
        sim.forward()
    mirror = env.env.fixtures_dict['research_mirror_1']
    b = sim.model.body_name2id(mirror.root_body)
    parent = int(sim.model.body_parentid[b])
    base = sim.model.body_name2id('robot0_base')
    rb = sim.data.xmat[base].reshape(3, 3).copy()
    pb = sim.data.xpos[base].copy()
    rw = sim.data.xmat[b].reshape(3, 3).copy()
    rnew = rb @ Rotation.from_euler('z', MIRROR_YAW_RAD).as_matrix() @ rb.T @ rw
    q = Rotation.from_matrix(sim.data.xmat[parent].reshape(3, 3).T @ rnew).as_quat()
    sim.model.body_quat[b] = np.r_[q[3], q[:3]]
    sim.forward()
    sid = sim.model.site_name2id('research_mirror_1_glass_face_region')
    cur = rb.T @ (sim.data.site_xpos[sid] - pb)
    want = np.array([GLASS_BASE_XY[0], GLASS_BASE_XY[1], cur[2]])
    sim.model.body_pos[b] += sim.data.xmat[parent].reshape(3, 3).T @ (rb @ (want - cur))
    sim.forward()
    assert sim.data.time == 0
