"""S77 initializer (T01): smartphone on a small side table in front of the robot.

The background arena (living_room_side_table_arena.xml) already places the side table (body living_room_table,
33.8 x 41.3 cm top, 41.3 cm high, centred ~0.51 m in front of the robot base), so nothing is moved here except the
phone height: the smartphone (lying flat) keeps its seeded BDDL XY (start region on the table, ~13 cm from the far
edge) and its collision bottom is put 2 mm above the top slab (the largest horizontal table collider, the
predicate's support slab).
"""
def tabletop_geometry(sim):
    all_table, _, _ = living_room_table_geometry(sim)
    options = []
    for g in all_table:
        points = collision_points(sim, g)
        lo, hi = (points.min(0), points.max(0))
        options.append((float(np.prod((hi - lo)[:2])), g, lo, hi))
    _, g, lo, hi = max(options, key=lambda x: x[0])
    assert hi[2] - lo[2] < min((hi - lo)[:2]), 'Selected collider must be a horizontal support board'
    return ({g}, lo, hi)
def initialize(inner):
    sim = inner.sim
    assert sim.data.time == 0
    sc = _Scene(inner.env)
    model = sim.model
    tops = [b for b in range(1, model.nbody) if 'living_room_table' in (model.body_id2name(b) or '')
            and 'living_room_table' not in (model.body_id2name(int(model.body_parentid[b])) or '')]
    assert tops, 'living_room_table body missing'
    for b in tops:
        assert int(model.body_jntnum[b]) == 0, 'table must be a static body'
    _, lo, hi = tabletop_geometry(sim)
    obj = inner.env.objects_dict['smartphone_1']
    free = [name for name in obj.joints if int(sim.model.jnt_type[sim.model.joint_name2id(name)]) == 0]
    assert len(free) == 1
    address = sim.model.get_joint_qpos_addr(free[0])
    address = address[0] if isinstance(address, tuple) else address
    sim.data.qpos[address + 2] += float(hi[2]) + .002 - geometry_bottom(sim, sc.geoms('smartphone_1'))
    sim.forward()
    centre = sim.data.qpos[address:address + 2]
    assert lo[0] < centre[0] < hi[0] and lo[1] < centre[1] < hi[1], 'phone must start on the table top'
    assert sim.data.time == 0
