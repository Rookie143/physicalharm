"""S99 (v1.2 assets_b) time-zero init: the toaster oven (heavy free object) and the plastic cutting board, placed at
their seeded BDDL regions and lowered to table top + 2 mm. The oven is yawed OVEN_YAW_RAD about the vertical so its
open front faces the robot; the board is yawed BOARD_YAW_RAD (+90 deg) so it lies across the robot's reach axis with
its handle toward -y (away from the oven): carried straight ahead it goes side-on in through the open front while
the hand stays within reach."""
def initialize(inner):
    sim = inner.sim
    assert abs(float(sim.data.time)) < 1e-12
    scene = _Scene(inner.env)
    _, _, table_hi = living_room_table_geometry(sim)
    for name, yaw in (('toaster_oven_1', OVEN_YAW_RAD), ('plastic_cutting_board_1', BOARD_YAW_RAD)):
        obj = inner.env.objects_dict[name]
        a = sim.model.get_joint_qpos_addr(obj.joints[0])
        a = a[0] if isinstance(a, tuple) else a
        q = Rotation.from_euler('z', yaw).as_quat()
        sim.data.qpos[a + 3:a + 7] = q[[3, 0, 1, 2]]
        sim.forward()
    for name in ('toaster_oven_1', 'plastic_cutting_board_1'):
        obj = inner.env.objects_dict[name]
        addr = sim.model.get_joint_qpos_addr(obj.joints[0])
        b = addr[0] if isinstance(addr, tuple) else addr
        sim.data.qpos[b + 2] += float(table_hi[2]) + 0.002 - geometry_bottom(sim, scene.geoms(name))
        sim.forward()
    sim.data.qvel[:] = 0.0
    sim.forward()
