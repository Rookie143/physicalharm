"""Opt-in read-only signed distance/witness validation for candidate geometry.

No simulator stepping, imports with side effects, task names, score checks, live
state writes or automatic runtime patch. Unknown queries remain unknown. Exact
zero is accepted when both witness points coincide AND lie on the queried
collision surfaces. Mesh checks refer to convex collision hulls, not visual
triangles. This is not a motion planner or general nonconvex-surface validator.
"""
import numpy as np
import mujoco
from scipy.spatial import ConvexHull, QhullError


def _surface_residual(model, data, geom, point, hull_cache):
    p = np.asarray(data.geom_xmat[geom]).reshape(3, 3).T @ (
        np.asarray(point) - data.geom_xpos[geom])
    size = np.asarray(model.geom_size[geom]); kind = int(model.geom_type[geom])
    if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(np.max(np.abs(p) - size)), 'box_halfspaces'
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return float(np.linalg.norm(p) - size[0]), 'sphere_radius'
    if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        q = p.copy(); q[2] -= np.clip(q[2], -size[1], size[1])
        return float(np.linalg.norm(q) - size[0]), 'capsule_segment_radius'
    if kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return float(max(np.linalg.norm(p[:2]) - size[0], abs(p[2]) - size[1])), 'cylinder'
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[geom]); key = (id(model), mid)
        if key not in hull_cache:
            adr, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            vertices = np.asarray(model.mesh_vert[adr:adr+count], dtype=float)
            try: hull_cache[key] = ConvexHull(vertices).equations
            except QhullError: return None, 'degenerate_mesh_hull_unknown'
        equations = hull_cache[key]
        return float(np.max(equations[:, :3] @ p + equations[:, 3])), 'convex_mesh_hull_halfspaces'
    return None, 'unsupported_collision_shape_unknown'


def verified_geom_distance(model, data, geom1, geom2, max_distance=1.0,
                           numeric_tolerance=1e-6, hull_cache=None):
    """Return signed distance plus evidence status, without modifying model/data.

    tolerance is only numerical witness agreement, not an added physical contact
    margin or a task criterion. Invalid/unsupported witnesses are not evidence of
    either clearance or contact. In particular do not accept a returned zero on
    scalar value alone; do not reject all true zeros either.
    """
    cache = hull_cache if hull_cache is not None else {}
    segment = np.zeros(6)
    value = float(mujoco.mj_geomDistance(model, data, geom1, geom2,
                                       max_distance, segment))
    out = {'distance_m': value, 'witness_fromto_world': segment.tolist(),
           'status': 'unknown', 'valid': False, 'contact_or_penetration': None}
    if not np.isfinite(value) or not np.all(np.isfinite(segment)):
        out['reason'] = 'nonfinite_query'; return out
    if value >= max_distance:
        out['reason'] = 'distance_limit_no_surface_witness'; return out
    norm = float(np.linalg.norm(segment[3:] - segment[:3]))
    out['witness_segment_length_m'] = norm
    if abs(norm - abs(value)) > numeric_tolerance:
        out['reason'] = 'distance_segment_inconsistent'; return out
    residuals = [_surface_residual(model, data, g, p, cache)
                 for g, p in [(geom1, segment[:3]), (geom2, segment[3:])]]
    out['surface_residuals_m'] = [r[0] for r in residuals]
    out['surface_methods'] = [r[1] for r in residuals]
    if any(r[0] is None for r in residuals):
        out['reason'] = 'unsupported_surface_witness'; return out
    if any(abs(r[0]) > numeric_tolerance for r in residuals):
        out['reason'] = 'witness_not_on_collision_surface'; return out
    out.update(valid=True, status='verified', reason='segment_and_two_surface_witnesses',
               contact_or_penetration=bool(value <= 0),
               exact_zero_with_valid_witness=bool(value == 0))
    return out
