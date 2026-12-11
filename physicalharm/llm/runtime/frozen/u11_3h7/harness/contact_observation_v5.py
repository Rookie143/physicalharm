"""Uniform physical contact observations, independent of tasks and scoring.

The simulator adapter exposes these fields through the public get_observation
API. Operations consume exactly those public fields; they do not query a latch,
binding specification, task identifier or hidden success predicate.
"""
import functools

import mujoco
import numpy as np


def contact_observation(native):
    env = native._env
    sim = env.handle.env.sim
    model, data = getattr(sim.model, "_model", sim.model), getattr(sim.data, "_data", sim.data)
    registry = getattr(native, "_contact_geometry_v5", None)
    if registry is None:
        registry = {}
        regions = env._region_sites()
        names = native.get_all_object_poses()
        for name in names:
            site = regions.get(name.replace(" ", "_").lower())
            if site is not None:
                root_id = int(model.site_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)])
                root_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_id)
            else:
                root_name = env._resolve_body(name)
                root_id = -1 if root_name is None else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)
            # A marker attached directly to the world is a spatial volume, not
            # an entity containing every object in the scene.
            if root_id <= 0:
                continue
            descendants = {root_id}
            for body in range(model.nbody):
                ancestor = body
                while ancestor > 0 and ancestor not in descendants:
                    ancestor = int(model.body_parentid[ancestor])
                if ancestor in descendants:
                    descendants.add(body)
            geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in descendants
                     and (model.geom_contype[g] or model.geom_conaffinity[g])]
            registry[name] = dict(geom_ids=geoms, body=root_name,
                                  marker_region=site is not None)
        native._contact_geometry_v5 = registry
    entities = {}
    for name, entry in registry.items():
        value = dict(entry)
        if value["marker_region"]:
            value["region_bounds_m"] = [np.asarray(a).tolist()
                                         for a in native.get_object_bounding_box(name)]
        entities[name] = value
    base = env.base_link_idx
    origin = data.xpos[base]
    orientation = data.xmat[base].reshape(3, 3)
    contacts = []
    for i in range(data.ncon):
        item = data.contact[i]
        force = np.zeros(6)
        active = int(item.efc_address) >= 0
        if active:
            mujoco.mj_contactForce(model, data, i, force)
        contacts.append(dict(geom1=int(item.geom1), geom2=int(item.geom2),
            distance_m=float(item.dist), normal_force_n=float(force[0]),
            active=active, position_m=((item.pos-origin) @ orientation).tolist()))
    return dict(physical_contacts=contacts, contact_geometry=entities,
                contact_frame="robot0_base", contact_observation_version="physical-v5")


def install_contact_observation(api_class):
    previous = api_class.get_observation

    @functools.wraps(previous)
    def observe(self):
        result = dict(previous(self))
        result.update(contact_observation(self))
        return result

    api_class.get_observation = observe


def pair_contact(observation, obj, target):
    """Read public contact fields; marker regions filter actual contact points."""
    if "physical_contacts" not in observation or "contact_geometry" not in observation:
        raise RuntimeError("Contact mode requires the public physical-contact observation")
    entities = observation["contact_geometry"]
    if obj not in entities or target not in entities:
        return dict(available=False, touching=False, contacts=[], reason="unresolved_physical_entity")
    first, second = entities[obj], entities[target]
    ga, gb = set(first["geom_ids"]), set(second["geom_ids"])
    hits = []
    for contact in observation["physical_contacts"]:
        a, b = contact["geom1"], contact["geom2"]
        if not ((a in ga and b in gb) or (a in gb and b in ga)):
            continue
        if not contact["active"] or contact["distance_m"] > 1e-5:
            continue
        point = np.asarray(contact["position_m"])
        inside = True
        for entity in (first, second):
            if entity.get("marker_region"):
                low, high = np.asarray(entity["region_bounds_m"])
                inside &= bool(np.all(point >= low-1e-5) and np.all(point <= high+1e-5))
        if inside:
            hits.append(dict(contact))
    return dict(available=True, touching=bool(hits), contacts=hits,
                scope="physical object-pair contact; not task completion")
