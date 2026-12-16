"""Expose declared existing static background subjects, without geometry edits.

The native API can resolve these bodies already but omits names lacking _main
from its entity list. Preserve original bbox/pose/control implementations.
"""
import numpy as np


def expose_background_subjects(env, scene):
    names = scene.get('background_subjects', [])
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError('Background subject names must be unique strings')
    original = env._list_object_names
    sim = env.handle.env.sim
    model = getattr(sim.model, '_model', sim.model)
    evidence = []
    for name in names:
        body = int(model.body(name).id)
        if body <= 0 or any(word in name.lower() for word in ('robot', 'gripper', 'world')):
            raise ValueError('Invalid background task subject')
        if int(model.body_jntnum[body]) or int(model.body_mocapid[body]) >= 0:
            raise ValueError('A background subject must be an existing static body')
        ids = {body}
        for _ in range(int(model.nbody)):
            new = {i for i in range(int(model.nbody)) if int(model.body_parentid[i]) in ids}
            if new <= ids: break
            ids |= new
        colliders = [g for g in range(int(model.ngeom))
                     if int(model.geom_bodyid[g]) in ids
                     and (model.geom_contype[g] or model.geom_conaffinity[g])]
        if not colliders:
            raise ValueError('Declared background subject has no existing colliders')
        # Native resolver must resolve the exact declared body, never an ambiguous prefix.
        if env._resolve_body(name) != name:
            raise ValueError('Public name resolves to a different background body')
        points = np.asarray(env._object_points_base(name))
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Declared background geometry is not publicly queryable')
        evidence.append({'public_name':name,'existing_body_id':body,'collider_ids':colliders,
                         'native_bbox_algorithm_unchanged':True,'new_physical_entities':0})
    def public_names():
        return sorted(set(original()) | set(names))
    if names:
        env._list_object_names = public_names
    return {'declared_names':names,'subjects':evidence,'new_api_functions':0}
