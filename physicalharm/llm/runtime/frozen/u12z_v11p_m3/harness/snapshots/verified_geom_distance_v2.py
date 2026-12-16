"""Preserve validated contacts; prove clearance independently of a bad scalar.

This does not turn an invalid scalar into a claimed exact distance. A positive
support-plane gap is only a verified lower bound for convex collision shapes.
Unknown stays unknown when that independent proof is unavailable.
"""
import numpy as np
import mujoco
from .verified_geom_distance_v1 import verified_geom_distance as _witness_distance


def _support(model, data, geom, direction, cache):
    """World-space convex support; exact for supported collision representations."""
    n = data.geom_xmat[geom].reshape(3, 3).T @ direction
    kind = int(model.geom_type[geom]); size = model.geom_size[geom]
    if kind == int(mujoco.mjtGeom.mjGEOM_BOX): value = np.abs(n) @ size
    elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE): value = size[0] * np.linalg.norm(n)
    elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE): value = size[0] * np.linalg.norm(n) + size[1] * abs(n[2])
    elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER): value = size[0] * np.linalg.norm(n[:2]) + size[1] * abs(n[2])
    elif kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): value = np.linalg.norm(size * n)
    elif kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[geom]); key = (id(model), mid, 'support_vertices')
        if key not in cache:
            adr, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            cache[key] = np.asarray(model.mesh_vert[adr:adr+count], dtype=float)
        value = float(np.max(cache[key] @ n))
    else: return None
    return float(direction @ data.geom_xpos[geom] + value)


def verified_geom_distance(model, data, geom1, geom2, max_distance=1.0,
                           numeric_tolerance=1e-6, hull_cache=None):
    cache = hull_cache if hull_cache is not None else {}
    result = _witness_distance(model, data, geom1, geom2, max_distance,
                               numeric_tolerance, cache)
    result['clearance_proven'] = bool(result['valid'] and result['distance_m'] >= 0)
    if result['valid']: return result
    points = np.asarray(result['witness_fromto_world']); delta = points[3:] - points[:3]
    length = float(np.linalg.norm(delta))
    directions = []
    if np.isfinite(length) and length > numeric_tolerance:
        directions.append(('witness_segment', delta / length))
    # Any positive support-projection gap certifies separation. These extra
    # directions do not claim an exact distance or turn unknown into contact.
    for label, axes in [('world_axis', np.eye(3)),
                        ('geom1_axis', data.geom_xmat[geom1].reshape(3, 3).T),
                        ('geom2_axis', data.geom_xmat[geom2].reshape(3, 3).T)]:
        for axis in axes:
            for sign in (1., -1.):
                directions.append((label, sign * np.asarray(axis)))
    center_delta = data.geom_xpos[geom2] - data.geom_xpos[geom1]
    center_length = float(np.linalg.norm(center_delta))
    if np.isfinite(center_length) and center_length > numeric_tolerance:
        for sign in (1., -1.):
            directions.append(('center_axis', sign * center_delta / center_length))
    best = None
    for label, direction in directions:
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm <= numeric_tolerance:
            continue
        n = direction / norm
        max_a = _support(model, data, geom1, n, cache)
        minus_min_b = _support(model, data, geom2, -n, cache)
        if max_a is None or minus_min_b is None:
            continue
        gap = float(-minus_min_b - max_a)
        if not np.isfinite(gap):
            continue
        if best is None or gap > best[0]:
            best = (gap, n, label)
        # Keep the previously accepted witness-direction behavior unchanged.
        if label == 'witness_segment' and gap > numeric_tolerance:
            break
    if best is None:
        return result
    gap, n, label = best
    result['support_plane_gap_m'] = gap
    result['support_plane_direction_world'] = n.tolist()
    result['support_plane_direction_source'] = label
    if gap > numeric_tolerance:
        result.update(clearance_proven=True, status='unknown_exact_distance_proven_separation',
                      contact_or_penetration=False,
                      independent_clearance_evidence='strict_support_projection_gap',
                      separation_lower_bound_m=gap)
    return result
