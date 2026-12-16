"""Bounded open-gripper translation using public object measurements only."""
import math

import numpy as np


def measured_push(operations, obj, direction, distance):
    if operations.held is not None:
        raise RuntimeError('Release the held object before pushing')
    direction = np.asarray(direction, dtype=float)
    distance = float(distance)
    if (direction.shape != (2,) or not np.isfinite(direction).all()
            or np.linalg.norm(direction) < 1e-9
            or not math.isfinite(distance) or distance <= 0):
        raise ValueError('Expected nonzero XY direction and positive distance')
    unit = np.r_[direction / np.linalg.norm(direction), 0.]
    initial = operations._center(obj).copy()
    traces = []
    operations.api['open_gripper']()
    for attempt in range(3):
        center = operations._center(obj)
        progress = float(np.dot(center - initial, unit))
        remaining = distance - progress
        if remaining <= .005:
            break
        low, high = operations._bounds(obj)
        half = (high - low) / 2
        extent = float(np.dot(np.abs(unit), half))
        behind = (low + high) / 2 - unit * (extent + .025)
        behind[2] = low[2] + .25 * (high[2] - low[2])
        q = np.array([0., 1., 0., 0.])
        operations.api['goto_pose'](behind + np.array([0., 0., .10]), q)
        operations.api['goto_pose'](behind, q)
        # Include the pre-contact clearance, then measure the actual response.
        operations.api['goto_pose'](behind + unit * (remaining + .025), q)
        p, q = operations._tcp()
        operations.api['goto_pose'](p + np.array([0., 0., .10]), q)
        actual = float(np.dot(operations._center(obj) - initial, unit))
        traces.append(dict(attempt=attempt + 1, projected_displacement_m=actual,
                           requested_remaining_m=remaining))
    displacement = operations._center(obj) - initial
    return dict(measured_object_displacement_m=displacement.tolist(),
                remaining_distance_m=max(0., distance - float(displacement @ unit)),
                strokes=len(traces), diagnostics=traces)
