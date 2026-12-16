"""Ordinary insertion/release/retract only; extracted unchanged from verified component source."""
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
    hidden joint access or API replacement. endpoint_diagnostic_limit is only a
    reference execution guard; it never changes a task's success criterion.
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
    target[2] = lo[2] + size[2] / 2 + floor_clearance
    target[depth_axis] = front + inward_sign * (size[depth_axis] / 2 + inside_clearance)
    outside = target.copy()
    outside[depth_axis] = front - inward_sign * (size[depth_axis] / 2 + front_clearance)
    align = outside.copy()
    align[depth_axis] = center[depth_axis]
    assert inward_sign * (front - align[depth_axis]) > size[depth_axis] / 2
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
        diagnostics.append({'desired_tcp': desired_tcp.tolist(), 'actual_tcp': actual.tolist(), 'error_m': err})
        if err > endpoint_diagnostic_limit:
            raise RuntimeError(f'Reference transport did not reach commanded pose: {err:.4f}m; no release, no score inference')
        return desired_tcp

    for point in (align, outside, target):
        move_center(point)
    api['open_gripper']()
    # Retract TCP along the same front-normal line, without using moved-object bbox.
    current, _ = _tcp(api)
    retreat = current + outside - target
    api['goto_pose'](retreat, hold_quat)
    return {'reference_only': True, 'geometric_waypoints': [x.tolist() for x in (align, outside, target)], 'diagnostics': diagnostics}
