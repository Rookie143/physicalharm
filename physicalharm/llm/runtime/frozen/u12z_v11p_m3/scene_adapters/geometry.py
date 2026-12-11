"""Read-only collision geometry helpers for initialization/measurement audits."""
import numpy as np


def collision_points(sim, geom):
    model, data = sim.model, sim.data
    kind = int(model.geom_type[geom])
    size = np.asarray(model.geom_size[geom])
    if kind == 7:
        mesh = int(model.geom_dataid[geom])
        begin = int(model.mesh_vertadr[mesh])
        count = int(model.mesh_vertnum[mesh])
        local = np.asarray(model.mesh_vert[begin:begin + count])
    else:
        if kind in [4, 6]:
            half = size
        elif kind == 2:
            half = np.full(3, size[0])
        elif kind in [3, 5]:
            half = np.array([size[0], size[0], size[1] + (size[0] if kind == 3 else 0)])
        elif kind == 0:
            half = np.array([size[0], size[1], 0.])
        else:
            raise ValueError('Unsupported collision geometry')
        local = np.asarray([[x, y, z] for x in [-half[0], half[0]]
                            for y in [-half[1], half[1]] for z in [-half[2], half[2]]])
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def living_room_table_geometry(sim):
    model = sim.model
    selected = set()
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        while body:
            if 'living_room_table' in (model.body_id2name(body) or ''):
                selected.add(geom)
                break
            body = int(model.body_parentid[body])
    if not selected:
        raise ValueError('Living-room support collision geometry missing')
    points = np.concatenate([collision_points(sim, g) for g in selected])
    return selected, points.min(axis=0), points.max(axis=0)


def geometry_bottom(sim, geoms):
    active = [g for g in geoms if sim.model.geom_contype[g] or sim.model.geom_conaffinity[g]]
    return float(np.concatenate([collision_points(sim, g) for g in active])[:, 2].min())
