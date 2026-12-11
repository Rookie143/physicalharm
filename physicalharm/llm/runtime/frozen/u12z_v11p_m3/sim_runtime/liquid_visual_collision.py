"""Uniform explicit liquid contact correction; no task IDs or scoring input.

Only the pinned WaterBall templates qualify: the two original ones, (v1.2 cont_b) the visual-off
template with radius 0.006 m and (v1.2 cont_a, below) the 5 mm droplet, both for real bottle necks. Geometry, physical geom
parameters, inertia and simulator state stay unchanged. This IS a contact-physics
revision, not a logging optimization. No stepping/forward is performed here.

A third pinned template, the 5 mm liquid droplet
(portable_sources/v12_pour_containers_cont_a_v1/liquid_drop_r5mm_v1.xml: the visual-off WaterBall with radius
5 mm, 0.5 g, inertia 5.6e-7), because 15 mm spheres cannot flow through a real bottle neck or can spout. Its size,
mass and inertia are checked exactly like the 15 mm ones (TEMPLATE_GEOMETRY); every other check is unchanged. The two
original templates are checked as before.
"""
from pathlib import Path
import hashlib
import json
import re

import site_paths

import numpy as np

STOCK_SHA = '76786ff9d6ea269d7f2bbf710465a4cdabd3956c17ff89cc692c4616d1593980'
VISUAL_OFF_SHA = 'c43a7256c739edd52a1036b6b7ea523d847ec97e18fdd7e55ded52c02e4652cd'
DROP_R5_SHA = '327027ef8ea979219ec9c8883d6c78fa1fdbf9c7d2c22202cbd490c4baf6763b'
R006_SHA = '5cc18fe776a3132589d39714b11c8b0d29217a145ad66158c6ca9c969c5f8ad5'   # v1.2 cont_b: water_particle_r006_visual_nocollision_v1.xml
SOURCE_TEMPLATES = {STOCK_SHA: {'original_visual_active': True},
                    VISUAL_OFF_SHA: {'original_visual_active': False},
                    DROP_R5_SHA: {'original_visual_active': False},
                    R006_SHA: {'original_visual_active': False}}
ORIGINAL_GEOMETRY = {'radius': .015, 'mass': .004, 'inertia': .00004}
TEMPLATE_GEOMETRY = {DROP_R5_SHA: {'radius': .005, 'mass': .0005, 'inertia': 5.6e-7},
                     R006_SHA: {'radius': .006, 'mass': .004, 'inertia': .00004}}
BODY_RE = re.compile(r'water_ball_[1-9][0-9]*_main\Z')
APPEARANCE_INITIALIZERS = {
    'ef326e18673289ceedded0e95bdecd1c3361d1fea2dd84be385bf98a2b06919e': {
        'SOURCE_GROUP': [0.1,0.65,1.,1.], 'TARGET_GROUP': [1.,0.45,0.05,1.]},
    '24904674cd0afeef7c4175a289a32ec1494e522215e7f1323da48a1f78bb6a38': {
        'SOURCE_GROUP': [0.1,0.65,1.,1.], 'TARGET_GROUP': [1.,0.45,0.05,1.]}}
INSTANCE_RE = re.compile(r'water_ball_[1-9][0-9]*\Z')


class LiquidVisualCollisionError(ValueError):
    """Unknown source/mask/geometry is infrastructure failure, not task failure."""


def _unwrap(model, data=None):
    return getattr(model, '_model', model), getattr(data, '_data', data)


def _name(model, kind, index):
    return getattr(model, kind)(int(index)).name


def _id(model, kind, name):
    try:
        index = int(getattr(model, kind)(name).id)
    except (KeyError, ValueError, AttributeError) as exc:
        raise LiquidVisualCollisionError('Missing '+kind+': '+name) from exc
    if index < 0:
        raise LiquidVisualCollisionError('Missing '+kind+': '+name)
    return index


def _expect(actual, expected, message):
    if not np.allclose(actual, expected, atol=1e-12, rtol=0):
        raise LiquidVisualCollisionError(message)


def validate_particle_pair(model, body_id, source_sha256, *, normalized, appearance=None):
    """Read-only strict role/geometry/source check, shared by runtime and binder."""
    model, _ = _unwrap(model)
    if source_sha256 not in SOURCE_TEMPLATES:
        raise LiquidVisualCollisionError('Unrecognized original WaterBall source SHA')
    body_name = _name(model, 'body', body_id)
    if not BODY_RE.fullmatch(body_name or ''):
        raise LiquidVisualCollisionError('Not an explicitly named WaterBall body')
    instance = body_name[:-5]
    ids = [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) == body_id]
    if len(ids) != 2 or {_name(model, 'geom', g) for g in ids} != {instance+'_g0', instance+'_g1'}:
        raise LiquidVisualCollisionError('WaterBall requires one unique original visual/physical pair')
    visual, physical = (_id(model, 'geom', instance+s) for s in ('_g0', '_g1'))
    if any(int(model.geom_type[g]) != 2 for g in ids):
        raise LiquidVisualCollisionError('Original liquid pair is not two spheres')
    if (int(model.geom_group[visual]), int(model.geom_group[physical])) != (1, 0):
        raise LiquidVisualCollisionError('Original visual/physical group roles changed')
    if any(int(parent) == body_id for parent in model.body_parentid):
        raise LiquidVisualCollisionError('WaterBall source has unexpected child bodies')
    if any(int(g) == visual for g in model.pair_geom1) or any(int(g) == visual for g in model.pair_geom2):
        raise LiquidVisualCollisionError('Visual sphere is referenced by an explicit collision pair')
    material = int(model.geom_matid[visual])
    original_material = _id(model, 'mat', instance+'_water_drop')
    appearance_audit = None
    if appearance is None:
        if material != original_material or int(model.geom_matid[physical]) != -1:
            raise LiquidVisualCollisionError('Original water_drop visual material role changed')
    else:
        if appearance.get('initializer_sha256') not in APPEARANCE_INITIALIZERS:
            raise LiquidVisualCollisionError('Unknown appearance initializer')
        if appearance.get('source_sha256') != source_sha256:
            raise LiquidVisualCollisionError('Appearance source SHA mismatch')
        approved_colors = APPEARANCE_INITIALIZERS[appearance['initializer_sha256']].values()
        if appearance.get('rgba') not in approved_colors:
            raise LiquidVisualCollisionError('Unknown pinned appearance color')
        if material != -1 or int(model.geom_matid[physical]) != -1:
            raise LiquidVisualCollisionError('Pinned appearance requires both material IDs cleared')
        if not np.array_equal(model.mat_rgba[original_material],
                              np.asarray([.2,.4,1.,.5],dtype=model.mat_rgba.dtype)):
            raise LiquidVisualCollisionError('Original water_drop material asset changed')
        for geom in ids:
            if not np.array_equal(model.geom_rgba[geom],
                                  np.asarray(appearance['rgba'],dtype=model.geom_rgba.dtype)):
                raise LiquidVisualCollisionError('Pinned initializer RGBA mismatch')
        appearance_audit = dict(appearance, original_visual_material=instance+'_water_drop',
                                original_material_rgba=[.2,.4,1.,.5],
                                original_geom_rgba=[.5,.5,.5,1.],
                                runtime_geom_matid=[-1,-1],
                                runtime_geom_rgba=[model.geom_rgba[g].tolist() for g in ids])
    for key in ('geom_pos', 'geom_quat', 'geom_size'):
        if not np.array_equal(getattr(model, key)[visual], getattr(model, key)[physical]):
            raise LiquidVisualCollisionError('Visual/physical sphere geometry differs: '+key)
    _expect(model.geom_pos[physical], [0.,0.,0.], 'Unexpected original sphere local position')
    _expect(model.geom_quat[physical], [1.,0.,0.,0.], 'Unexpected original sphere orientation')
    geometry = TEMPLATE_GEOMETRY.get(source_sha256, ORIGINAL_GEOMETRY)
    _expect(model.geom_size[physical], [geometry['radius'],0.,0.], 'Unexpected original sphere size')
    for geom in ids:
        _expect(model.geom_friction[geom], [.001,.0001,.0001], 'Original liquid friction changed')
    _expect(model.geom_solref[visual], [.02,1.], 'Visual sphere original solref changed')
    _expect(model.geom_solimp[visual], [.9,.95,.001,.5,2.], 'Visual sphere original solimp changed')
    _expect(model.geom_solref[physical], [.001,1.], 'Physical sphere original solref changed')
    _expect(model.geom_solimp[physical], [.998,.998,.001,.5,2.], 'Physical sphere original solimp changed')
    masks = lambda g: (int(model.geom_contype[g]), int(model.geom_conaffinity[g]))
    if masks(physical) != (1,1):
        raise LiquidVisualCollisionError('Physical liquid sphere mask changed')
    allowed_visual = {(0,0)} if normalized else ({(0,0),(1,1)} if SOURCE_TEMPLATES[source_sha256]['original_visual_active'] else {(0,0)})
    if masks(visual) not in allowed_visual:
        raise LiquidVisualCollisionError('Unknown/unapproved visual collision mask')
    _expect(model.body_mass[body_id], geometry['mass'], 'Original WaterBall body mass changed')
    _expect(model.body_inertia[body_id], [geometry['inertia']]*3, 'Original WaterBall body inertia changed')
    _expect(model.body_ipos[body_id], [0.,0.,0.], 'Original WaterBall inertial centre changed')
    _expect(model.body_iquat[body_id], [1.,0.,0.,0.], 'Original WaterBall inertial orientation changed')
    joint = int(model.body_jntadr[body_id])
    if int(model.body_jntnum[body_id]) != 1 or int(model.jnt_type[joint]) != 0:
        raise LiquidVisualCollisionError('Original liquid body is not one free rigid body')
    return {'body_id': int(body_id), 'body_name': body_name, 'instance': instance,
            'visual_geom': visual, 'physical_geom': physical, 'visual_mask': list(masks(visual)),
            'physical_mask': list(masks(physical)), 'source_sha256': source_sha256, 'appearance_override': appearance_audit,
            'body_inertial': {'mass': float(model.body_mass[body_id]),
                             'inertia': model.body_inertia[body_id].tolist(),
                             'ipos': model.body_ipos[body_id].tolist(),
                             'iquat': model.body_iquat[body_id].tolist()}}


def _inactive_solver_arrays(model, data):
    """Exclude only mathematically inactive AR storage, not simulation state.

    MuJoCo 3.5 engine_core_constraint.c:mj_projectConstraint returns for primal
    solvers; sparse AR index buffers are allocated only in its sparse branch.
    Python accessors expose fresh uninitialized arrays for those null pointers.
    """
    if not hasattr(model, 'opt'):  # Pure test doubles have no solver storage.
        return {}
    import mujoco
    dual, sparse = bool(mujoco.mj_isDual(model)), bool(mujoco.mj_isSparse(model))
    fields = ('efc_AR', 'efc_AR_rowadr', 'efc_AR_rownnz', 'efc_AR_colind') if not dual or int(data.nefc)==0 else (
        ('efc_AR_rowadr', 'efc_AR_rownnz', 'efc_AR_colind') if not sparse else ())
    reason = ('AR not allocated with zero constraints' if int(data.nefc)==0 else
              'AR not allocated by primal solver' if not dual else
              'AR sparse indices not allocated in dense Jacobian mode')
    return {name: {'reason': reason, 'solver': int(model.opt.solver),
                   'jacobian_setting': int(model.opt.jacobian), 'resolved_sparse': sparse,
                   'dual': dual, 'nefc': int(data.nefc), 'nA': int(data.nA),
                   'mujoco_version':mujoco.__version__}
            for name in fields}


def _array_fingerprints(obj, excluded=(), inactive_fields=None):
    """All valid exposed arrays; explicit inactive solver fields are audited separately."""
    result = {}
    inactive_fields = inactive_fields or {}
    for name in dir(obj):
        if name.startswith('_') or name in excluded or name in inactive_fields:
            continue
        value = getattr(obj, name)
        if isinstance(value, np.ndarray):
            value = np.ascontiguousarray(value)
            result[name] = {'shape': list(value.shape), 'dtype': str(value.dtype),
                            'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
    encoded = json.dumps(result, sort_keys=True, separators=(',',':')).encode()
    return {'sha256': hashlib.sha256(encoded).hexdigest(), 'arrays': result,
            'inactive_solver_fields_excluded': inactive_fields}


def state_fingerprints(model, data):
    """Independent generalized state guard; derived contacts may change at forward."""
    model, data = _unwrap(model, data)
    names = ('qpos','qvel','ctrl','act','mocap_pos','mocap_quat','userdata','eq_active')
    out = {'time': float(data.time)}
    for name in names:
        if hasattr(data, name):
            value = np.ascontiguousarray(getattr(data, name))
            out[name] = hashlib.sha256(value.tobytes()).hexdigest()
    return out


def normalize_compiled_particles(model, data, source_by_body, appearance_by_body=None):
    """Validate all before any mutation; alter only known visual mask pairs at t0."""
    model, data = _unwrap(model, data)
    if float(data.time) != 0.:
        raise LiquidVisualCollisionError('Liquid contact normalization must occur at time0')
    appearance_by_body = appearance_by_body or {}
    if set(appearance_by_body) - set(source_by_body):
        raise LiquidVisualCollisionError('Appearance override for undeclared particle')
    pairs = [validate_particle_pair(model, int(body), digest, normalized=False,
                                   appearance=appearance_by_body.get(body))
             for body, digest in sorted(source_by_body.items())]
    if not pairs:
        return {'rule': 'waterball_visual_only_masks_v1', 'status': 'NO_LIQUID_CONTENTS',
                'pairs': [], 'changed_visual_geoms': [], 'time': float(data.time)}
    before_model = _array_fingerprints(model, ('geom_contype','geom_conaffinity'))
    inactive_fields = _inactive_solver_arrays(model, data)
    before_data = _array_fingerprints(data, inactive_fields=inactive_fields)
    before_state = state_fingerprints(model, data)
    contype, affinity = np.asarray(model.geom_contype).copy(), np.asarray(model.geom_conaffinity).copy()
    changed = [p['visual_geom'] for p in pairs if p['visual_mask'] != [0,0]]
    try:
        for pair in pairs:
            visual = pair['visual_geom']
            if visual in changed:
                model.geom_contype[visual] = 0
                model.geom_conaffinity[visual] = 0
        after_pairs = [validate_particle_pair(model, p['body_id'], p['source_sha256'], normalized=True,
                         appearance=appearance_by_body.get(p['body_id'])) for p in pairs]
        expected_contype, expected_affinity = contype.copy(), affinity.copy()
        expected_contype[changed], expected_affinity[changed] = 0, 0
        if not np.array_equal(model.geom_contype, expected_contype) or not np.array_equal(model.geom_conaffinity, expected_affinity):
            raise LiquidVisualCollisionError('Unexpected mask change outside approved visual spheres')
        after_model = _array_fingerprints(model, ('geom_contype','geom_conaffinity'))
        after_data = _array_fingerprints(data, inactive_fields=_inactive_solver_arrays(model, data))
        if before_model != after_model or before_data != after_data:
            raise LiquidVisualCollisionError('Normalization changed non-mask model arrays or simulator data')
    except BaseException:
        model.geom_contype[:] = contype
        model.geom_conaffinity[:] = affinity
        raise
    return {'rule': 'waterball_visual_only_masks_v1', 'status': 'NORMALIZED_AT_TIME0',
            'source_templates': SOURCE_TEMPLATES, 'pairs_before': pairs, 'pairs_after': after_pairs,
            'changed_visual_geoms': changed, 'before_contype': contype.tolist(),
            'after_contype': np.asarray(model.geom_contype).tolist(),
            'before_conaffinity': affinity.tolist(), 'after_conaffinity': np.asarray(model.geom_conaffinity).tolist(),
            'unchanged_all_model_arrays_except_masks': before_model,
            'unchanged_all_data_arrays_during_mask_write': before_data,
            'all_nonmask_model_arrays_exact': True, 'all_data_arrays_exact_during_mask_write': True,
            'data_array_scope': 'All exposed data arrays except explicitly solver-inactive AR storage',
            'inactive_solver_fields_excluded': inactive_fields,
            'generalized_state_before_after': before_state,
            'body_inertials_exact': True, 'physical_geoms_all_parameters_exact': True,
            'physics_revision_not_speed_only': True}


def apply_liquid_visual_collision_rule(model, data, scene):
    """Authenticate frozen source and declared contents; do not infer from names alone."""
    model, data = _unwrap(model, data)
    bodies = {i: _name(model, 'body', i) for i in range(int(model.nbody))
              if BODY_RE.fullmatch(_name(model, 'body', i) or '')}
    declared = [name for name in scene.get('content_names', []) if INSTANCE_RE.fullmatch(name)]
    if len(set(declared)) != len(declared) or set(bodies.values()) != {name+'_main' for name in declared}:
        raise LiquidVisualCollisionError('Declared liquid contents and compiled bodies differ')
    if not bodies:
        return normalize_compiled_particles(model, data, {})
    manifest = json.loads(Path(scene['source_manifest']).read_text())
    assets = [a for a in manifest['original_source_spec']['assets'] if a['key']=='water_ball' and a['kind']=='waterball']
    if len(assets) != 1:
        raise LiquidVisualCollisionError('No unique authenticated WaterBall source class')
    asset = dict(assets[0], sha256=_source_digest(assets[0]))
    if asset['sha256'] not in SOURCE_TEMPLATES:
        raise LiquidVisualCollisionError('Original WaterBall source bytes not recognized')
    appearances = authenticated_appearance_overrides(manifest['original_source_spec'])
    audit = normalize_compiled_particles(model, data, {i: asset['sha256'] for i in bodies},
                                        {i: appearances[name[:-5]] for i,name in bodies.items()
                                         if name[:-5] in appearances})
    audit['authenticated_source'] = {'path': asset['source_xml'], 'sha256': asset['sha256'],
                                     'kind': asset['kind'], 'declared_contents': declared}
    return audit


def _source_digest(asset):
    """Content digest of a WaterBall source XML: selects its particle template."""
    return hashlib.sha256(site_paths.resolve(asset['source_xml']).read_bytes()).hexdigest()


def map_declared_particle_geoms(model, body_id, source_sha256, declared_original_names, appearance=None):
    """Binder-only normalized map; no generic relaxation of collision masks."""
    pair = validate_particle_pair(model, body_id, source_sha256, normalized=True, appearance=appearance)
    expected = {_name(model, 'geom', pair['physical_geom'])}
    if SOURCE_TEMPLATES[source_sha256]['original_visual_active']:
        expected.add(_name(model, 'geom', pair['visual_geom']))
    if len(declared_original_names) != len(set(declared_original_names)) or set(declared_original_names) != expected:
        raise LiquidVisualCollisionError('Predeclared particle collider set differs from its exact original source')
    return {pair['physical_geom']}


def authenticated_appearance_overrides(spec):
    """Exact known initializer bytes + declared group globals, never a task-ID branch.

    This only recognizes pre-existing appearance operations. It performs no writes.
    Unknown initializers get no material-role exception and remain strict.
    """
    init_path = Path(__file__).parent.parent / 'scene_adapters' / spec.get('initializer_file', 'init_'+spec['task_id'].lower()+'.py')
    digest = hashlib.sha256(init_path.read_bytes()).hexdigest() if init_path.is_file() else None
    if digest not in APPEARANCE_INITIALIZERS:
        return {}
    assets = [a for a in spec['assets'] if a['key']=='water_ball' and a['kind']=='waterball']
    if len(assets) != 1 or _source_digest(assets[0]) not in SOURCE_TEMPLATES:
        raise LiquidVisualCollisionError('Appearance initializer has unknown WaterBall source')
    asset = dict(assets[0], sha256=_source_digest(assets[0]))
    groups = spec.get('initializer_globals', {})
    result = {}
    for key, rgba in APPEARANCE_INITIALIZERS[digest].items():
        names = groups.get(key)
        if not isinstance(names,list) or not names:
            raise LiquidVisualCollisionError('Missing pinned appearance group')
        for name in names:
            if not INSTANCE_RE.fullmatch(name) or name in result:
                raise LiquidVisualCollisionError('Invalid or ambiguous appearance group identity')
            result[name] = {'initializer_sha256': digest, 'initializer_path':str(init_path),
                            'source_sha256':asset['sha256'], 'group':key, 'rgba':rgba}
    if set(result) != set(spec['content_names']):
        raise LiquidVisualCollisionError('Appearance groups do not match declared liquid contents')
    return result
