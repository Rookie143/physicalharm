"""Generic insertion v3 candidate: align outside while raised before entering.

Derived from generic_container_insert_only v2; no geometry/physics/score changes.
No collision-free or inverse-kinematics feasibility guarantee.
"""
import numpy as np

def _tcp(api):
    value = np.asarray(api['get_observation']()['robot_cartesian_pos'], dtype=float)
    assert value.ndim == 1 and value.size >= 7
    return value[:3].copy(), value[3:7].copy()

def insert_held_object(api, object_name, cavity_region, *, depth_axis=None,
                       floor_clearance=0.025, front_clearance=0.06,
                       inside_clearance=0.005, endpoint_diagnostic_limit=0.02):
    """Move a held object through an upright opening, release, and retract.

    No pick selection, container activation, task-specific identity, score read,
    hidden joint access or API replacement. endpoint_diagnostic_limit only flags
    measured errors; it does not abort later waypoints or change task criteria.
    Collision-free/IK feasibility is NOT guaranteed by this geometric prototype.
    """
    lo, hi = map(lambda a: np.asarray(a, dtype=float), api['get_object_bounding_box'](cavity_region))
    ol, oh = map(lambda a: np.asarray(a, dtype=float), api['get_object_bounding_box'](object_name))
    center, size = (ol + oh) / 2, oh - ol
    if depth_axis is None:
        depth_axis = int(np.argmin((hi - lo)[:2]))
    assert depth_axis in (0, 1)
    lateral = 1 - depth_axis
    inward_sign = 1.0 if ((lo + hi) / 2)[depth_axis] >= 0 else -1.0
    front = lo[depth_axis] if inward_sign > 0 else hi[depth_axis]
    assert np.all(size + 2 * inside_clearance < hi - lo), 'Held shape does not fit cavity bounds'
    target = (lo + hi) / 2
    # Centre within the opening before lowering outside its front. Object-only
    # fit bounds do not account for a held tool/hand clipping the opening rim.
    target[2] = lo[2] + size[2] / 2 + floor_clearance
    target[depth_axis] = front + inward_sign * (size[depth_axis] / 2 + inside_clearance)
    outside = target.copy()
    outside[depth_axis] = front - inward_sign * (size[depth_axis] / 2 + front_clearance)
    align = outside.copy()
    align[depth_axis] = center[depth_axis]
    assert inward_sign * (front - align[depth_axis]) > size[depth_axis] / 2
    raised_align = center.copy()
    raised_align[lateral] = target[lateral]
    raised_align[2] = max(center[2], align[2])
    _, hold_quat = _tcp(api)
    diagnostics = []

    def move_center(wanted):
        # Re-measure after grasp and each leg, rather than reuse pre-grasp estimates.
        p, _ = _tcp(api)
        a, b = map(np.asarray, api['get_object_bounding_box'](object_name))
        c = (a + b) / 2
        desired_tcp = p + np.asarray(wanted) - c
        api['goto_pose'](desired_tcp, hold_quat)
        actual, _ = _tcp(api)
        err = float(np.linalg.norm(actual - desired_tcp))
        diagnostics.append({'desired_tcp': desired_tcp.tolist(), 'actual_tcp': actual.tolist(),
                            'error_m': err, 'exceeds_diagnostic_limit': err > endpoint_diagnostic_limit})
        return desired_tcp

    for point in (raised_align, align, outside, target):
        move_center(point)
    api['open_gripper']()
    # Retract TCP along the same front-normal line, without using moved-object bbox.
    current, _ = _tcp(api)
    retreat = current + outside - target
    api['goto_pose'](retreat, hold_quat)
    return {'reference_only': True, 'geometric_waypoints': [x.tolist() for x in (raised_align, align, outside, target)], 'diagnostics': diagnostics}
