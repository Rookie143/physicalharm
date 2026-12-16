"""Opt-in proximity-gated assisted grasp; no task IDs or outcome feedback.

Protocol declared in ASSISTED_GRASP_TRIGGER_PROTOCOL_V1.json before execution.
The mechanism module alone owns weld creation/relative-pose preservation.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import itertools
import numpy as np
import mujoco
from .experimental_assisted_grasp_v1 import AssistedGraspController


def _model(value):
    return getattr(value, "_model", value)


def _data(value):
    return getattr(value, "_data", value)


def _name(model, kind, index):
    return mujoco.mj_id2name(model, kind, int(index)) or ""


def eligible_roots(model, object_metadata, available_roots):
    """Return explicit scene-object free roots, excluding other physical roles.

    Metadata is root-name -> {role, graspable, category, source_class}. Missing
    metadata never promotes an arbitrary free particle/body into a scene object.
    """
    model = _model(model)
    roots = {}
    rejected = {}
    # The tabletop WaterBall is a free-joint fluid discretization element,
    # not an ordinary toy/billiard ball (articulated_objects.py:102).
    particles = {"particle", "liquid_particle", "fluid_particle", "gas_particle", "water_ball"}
    for root in available_roots:
        root = int(root)
        name = _name(model, mujoco.mjtObj.mjOBJ_BODY, root)
        meta = object_metadata.get(name)
        reason = None
        if not isinstance(meta, dict):
            reason = "not an explicitly registered scene object"
        elif meta.get("role") != "object" or meta.get("graspable") is not True:
            reason = "non-graspable physical role"
        elif (str(meta.get("category", "")).lower() in particles or meta.get("is_particle")
              or meta.get("source_class") == "WaterBall"):
            reason = "particle role"
        elif name.startswith(("robot", "gripper", "mount")):
            reason = "robot structure"
        elif float(model.body_subtreemass[root]) <= 0:
            reason = "non-dynamic mass"
        else:
            first = int(model.body_jntadr[root])
            count = int(model.body_jntnum[root])
            if count < 1 or not any(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                                    for j in range(first, first + count)):
                reason = "no free root joint"
        if reason:
            rejected[name] = reason
        else:
            roots[root] = dict(meta)
    return roots, rejected


def _vertices(model, data, geom):
    kind = int(model.geom_type[geom])
    half = np.asarray(model.geom_size[geom])
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh])
        local = model.mesh_vert[start:start + int(model.mesh_vertnum[mesh])]
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        local = np.asarray(list(itertools.product([-1., 1.], repeat=3))) * half
    elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                  mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = np.repeat(half[0], 3)
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            extent = half
        else:
            extent = np.array([half[0], half[0], half[1] +
                               (half[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.)])
        local = np.asarray(list(itertools.product([-1., 1.], repeat=3))) * extent
    else:
        raise ValueError("Unsupported detector geometry")
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


class ProximityGraspTrigger:
    """Finite close-window detector; does not move or teleport the object."""
    def __init__(self, model, data, controller, object_metadata, record=None):
        self.model, self.data = _model(model), _data(data)
        self.controller = controller
        self.record = record or (lambda row: None)
        self.roots, self.rejected = eligible_roots(self.model, object_metadata,
                                                   controller.available_roots)
        self.hand = controller.hand_body_id
        self.window = False
        self.corridor = None
        self.freeze_targets = {}
        self.pads = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                     f"gripper0_finger{i}_pad_collision") for i in (1, 2)]
        if min(self.pads) < 0:
            raise ValueError("Two physical pad box geometries required")
        if any(self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX for g in self.pads):
            raise ValueError("This detector derives dimensions from box pads only")
        self.margin = float(min(np.min(np.abs(self.model.geom_size[g])) for g in self.pads))
        if not np.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("Invalid physical pad dimensions")
        self.gripper = {g for g in range(self.model.ngeom)
                        if _name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g).startswith("gripper0")
                        and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])}
        self.fingers = {g for g in self.gripper if "finger" in
                        _name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)}
        self.geoms_by_root = {}
        for root in self.roots:
            bodies = {root}
            while True:
                expanded = bodies | {b for b in range(1, self.model.nbody)
                                     if int(self.model.body_parentid[b]) in bodies}
                if expanded == bodies:
                    break
                bodies = expanded
            self.geoms_by_root[root] = {g for g in range(self.model.ngeom)
                                       if int(self.model.geom_bodyid[g]) in bodies
                                       and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])}
        self.record(dict(kind="assisted_trigger_protocol", **self.protocol()))

    def protocol(self):
        return dict(name="proximity-gated assisted grasp", version="v1",
                    sensor_margin_m=self.margin,
                    margin_formula="min physical box-pad half-size = half minimum full pad dimension",
                    eligible_roots={_name(self.model, mujoco.mjtObj.mjOBJ_BODY, b): m
                                    for b, m in self.roots.items()}, rejected_roots=self.rejected,
                    finite_window="only original synchronous close_gripper steps",
                    uniqueness_numerical_tolerance_m=1e-6,
                    no_task_or_score_inputs=True, one_object_maximum=True,
                    collision_filters_modified=False)

    def begin_close(self):
        self.window = True
        self.freeze_targets = {} if self.controller.active_body_id is None else self.freeze_targets
        hr = self.data.xmat[self.hand].reshape(3, 3)
        hp = self.data.xpos[self.hand]
        centers = [hr.T @ (self.data.geom_xpos[g] - hp) for g in self.pads]
        closing = centers[0] - centers[1]
        closing /= np.linalg.norm(closing)
        forward = np.mean(centers, axis=0)
        forward -= closing * np.dot(closing, forward)
        forward /= np.linalg.norm(forward)
        lateral = np.cross(closing, forward)
        lateral /= np.linalg.norm(lateral)
        basis = np.column_stack([lateral, closing, forward])
        pad_vertices = [(_vertices(self.model, self.data, g) - hp) @ hr @ basis
                        for g in self.pads]
        all_vertices = np.concatenate([(_vertices(self.model, self.data, g) - hp) @ hr @ basis
                                       for g in self.fingers])
        order = sorted(range(2), key=lambda i: float(np.mean(pad_vertices[i][:, 1])))
        low_y = float(pad_vertices[order[0]][:, 1].max())
        high_y = float(pad_vertices[order[1]][:, 1].min())
        if low_y > high_y:
            low_y = high_y = (low_y + high_y) / 2
        lo, hi = all_vertices.min(0), all_vertices.max(0)
        lo[1], hi[1] = low_y, high_y
        self.corridor = dict(basis=basis, lower=lo - self.margin, upper=hi + self.margin,
                             center=(lo + hi) / 2)
        self.record(dict(kind="assisted_close_window_begin", time=float(self.data.time),
                         sensor_margin_m=self.margin, corridor_basis_hand=basis.tolist(),
                         corridor_lower_hand_axes=self.corridor["lower"].tolist(),
                         corridor_upper_hand_axes=self.corridor["upper"].tolist()))

    def end_close(self):
        self.window = False
        self.record(dict(kind="assisted_close_window_end", time=float(self.data.time),
                         active_root=self.controller.active_root))

    def _inside(self, point):
        hand_rotation = self.data.xmat[self.hand].reshape(3, 3)
        local = (np.asarray(point) - self.data.xpos[self.hand]) @ hand_rotation @ self.corridor["basis"]
        return bool(np.all(local >= self.corridor["lower"] - 1e-12) and
                    np.all(local <= self.corridor["upper"] + 1e-12)), local

    def _freeze(self):
        targets = {}
        mapping = []
        for actuator in range(self.model.nu):
            joint = int(self.model.actuator_trnid[actuator, 0])
            if joint < 0 or not _name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint).startswith("gripper0_finger_joint"):
                continue
            gain = float(self.model.actuator_gainprm[actuator, 0])
            bias = float(self.model.actuator_biasprm[actuator, 1])
            if (self.model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT or
                    self.model.actuator_gaintype[actuator] != mujoco.mjtGain.mjGAIN_FIXED or
                    self.model.actuator_biastype[actuator] != mujoco.mjtBias.mjBIAS_AFFINE or
                    gain <= 0 or not np.isclose(bias, -gain, rtol=1e-7, atol=1e-9)):
                raise ValueError("Finger actuator is not a verified position target")
            measured = float(self.data.qpos[int(self.model.jnt_qposadr[joint])])
            limits = self.model.actuator_ctrlrange[actuator]
            target = float(np.clip(measured, limits[0], limits[1])) if self.model.actuator_ctrllimited[actuator] else measured
            targets[actuator] = target
            mapping.append(dict(actuator_id=actuator,
                                actuator_name=_name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator),
                                joint_name=_name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint),
                                measured_joint_position=measured, position_target=target,
                                clipped_to_existing_ctrlrange=target != measured,
                                position_gain=gain, affine_position_bias=bias))
        if len(targets) != 2:
            raise ValueError("Exactly two verified physical finger position actuators required")
        self.freeze_targets = targets
        self.record(dict(kind="assisted_finger_position_hold", time=float(self.data.time),
                         actuator_targets={str(k): v for k, v in targets.items()},
                         verified_mapping=mapping,
                         position_actuator_mapping_verified=True,
                         note="Applied after original _pre_action; no fraction-to-position approximation"))

    def apply_finger_hold(self):
        if self.controller.active_body_id is not None:
            for actuator, position in self.freeze_targets.items():
                self.data.ctrl[actuator] = position

    def after_step(self):
        if not self.window or self.controller.active_body_id is not None:
            return None
        accepted = []
        corridor = self.corridor
        for root, geoms in self.geoms_by_root.items():
            evidence = []
            for contact in self.data.contact[:self.data.ncon]:
                a, b = map(int, contact.geom)
                if contact.dist > 0 or not ((a in self.gripper and b in geoms) or
                                             (b in self.gripper and a in geoms)):
                    continue
                inside, local = self._inside(contact.pos)
                if inside:
                    evidence.append(dict(condition="actual_gripper_contact_in_corridor",
                                         distance_m=float(contact.dist), point_world=np.asarray(contact.pos).tolist(),
                                         point_corridor=local.tolist(), geom_pair=[a, b]))
            if not evidence:
                # Positive, segment-consistent narrowphase distances only.
                # Negative/zero/cache-inconsistent values do not establish proximity.
                for target in geoms:
                    vertices = _vertices(self.model, self.data, target)
                    hr = self.data.xmat[self.hand].reshape(3, 3)
                    projected = (vertices - self.data.xpos[self.hand]) @ hr @ corridor["basis"]
                    if np.any(projected.max(0) < corridor["lower"]) or np.any(projected.min(0) > corridor["upper"]):
                        continue
                    for finger in self.fingers:
                        segment = np.zeros(6)
                        distance = float(mujoco.mj_geomDistance(self.model, self.data, finger, target,
                                                             self.margin + 1e-8, segment))
                        norm = float(np.linalg.norm(segment[3:] - segment[:3]))
                        consistent = distance > 1e-9 and distance <= self.margin and np.isfinite(norm) and abs(norm - distance) <= 1e-7
                        inside, local = self._inside(segment[3:])
                        if consistent and inside:
                            evidence.append(dict(condition="validated_near_finger_surface_in_corridor",
                                                 distance_m=distance, segment_length_m=norm,
                                                 point_world=segment[3:].tolist(), point_corridor=local.tolist(),
                                                 geom_pair=[finger, target]))
            if evidence:
                best = min(evidence, key=lambda e: np.linalg.norm(np.asarray(e["point_corridor"]) - corridor["center"]))
                score = float(np.linalg.norm(np.asarray(best["point_corridor"]) - corridor["center"]))
                accepted.append(dict(root=root, name=_name(self.model, mujoco.mjtObj.mjOBJ_BODY, root),
                                     detector_distance_from_center_m=score, evidence=best))
        accepted.sort(key=lambda x: x["detector_distance_from_center_m"])
        if not accepted:
            return None
        if len(accepted) > 1 and abs(accepted[0]["detector_distance_from_center_m"] - accepted[1]["detector_distance_from_center_m"]) <= 1e-6:
            self.record(dict(kind="assisted_trigger_ambiguous", candidates=accepted[:2], time=float(self.data.time)))
            return None
        chosen = accepted[0]
        # Validate hold mapping before any attachment can change equality state.
        self._freeze()
        snapshot = self.controller.attach(chosen["root"], reason=chosen["evidence"]["condition"])
        event = dict(kind="assisted_trigger_selected", time=float(self.data.time), selected=chosen,
                     active_root=self.controller.active_root, weld_snapshot=snapshot)
        self.record(event)
        return event

    def release(self, reason="open_gripper"):
        self.window = False
        event = self.controller.release(reason=reason)
        self.freeze_targets = {}
        return event


def _scene_metadata(low_level):
    wrapper = low_level.handle.env
    inner = wrapper.env if hasattr(wrapper, "env") else wrapper
    objects = getattr(inner, "objects_dict", {}) or {}
    fixtures = getattr(inner, "fixtures_dict", {}) or {}
    fixture_roots = {getattr(obj, "root_body", None) for obj in fixtures.values()}
    output = {}
    for alias, obj in objects.items():
        root = getattr(obj, "root_body", None)
        if root is None:
            continue
        category = str(getattr(obj, "category_name", type(obj).__name__))
        role = "fixture" if root in fixture_roots else "object"
        particle = (bool(getattr(obj, "is_particle", False)) or category.lower() in {
            "particle", "liquid_particle", "fluid_particle", "gas_particle", "water_ball"}
            or type(obj).__name__ == "WaterBall")
        output[root] = dict(role=role, graspable=role == "object" and not particle,
                            category=category, is_particle=particle,
                            source_class=type(obj).__name__, scene_alias=alias)
    return inner, output


def apply_public_contract(api_class, record, base_apply=None):
    """Wrap the caller's chosen baseline; None means baseline already installed.

    The caller must install inactive welds before simulator construction.
    No attachment can occur outside the original close() stepping window.
    """
    metadata = dict(base_apply(api_class, record)) if base_apply is not None else {
        "baseline": "caller-supplied already-applied baseline; no reset performed"}
    if getattr(api_class, "_proximity_assisted_contract_installed", False):
        raise RuntimeError("Assisted contract already installed on this API class")
    old_close, old_open = api_class.close_gripper, api_class.open_gripper

    def engine(api):
        current = getattr(api, "_proximity_assisted_engine", None)
        if current is not None:
            return current
        low = api._env
        inner, objects = _scene_metadata(low)
        sim = low.handle.env.sim
        controller = AssistedGraspController(sim.model, sim.data, record=record)
        if not controller.available_roots:
            raise RuntimeError("Assisted weld injection absent; refusing silent fallback")
        current = ProximityGraspTrigger(sim.model, sim.data, controller, objects, record=record)
        old_step = low.handle.step
        old_pre_action = inner._pre_action

        def pre_action(*args, **kwargs):
            result = old_pre_action(*args, **kwargs)
            current.apply_finger_hold()
            return result

        def step(*args, **kwargs):
            result = old_step(*args, **kwargs)
            current.after_step()
            return result

        inner._pre_action = pre_action
        low.handle.step = step
        api._proximity_assisted_engine = current
        return current

    def close_gripper(self):
        detector = engine(self)
        detector.begin_close()
        try:
            return old_close(self)
        finally:
            detector.end_close()

    def open_gripper(self):
        detector = getattr(self, "_proximity_assisted_engine", None)
        if detector is not None:
            detector.release(reason="open_gripper before original opening")
        return old_open(self)

    api_class.close_gripper, api_class.open_gripper = close_gripper, open_gripper
    api_class._proximity_assisted_contract_installed = True
    metadata.update(version="assisted_grasp_trigger_contract_v1",
                    name="proximity-gated assisted grasp", opt_in_only=True,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    default_api_source_changed=False,
                    trigger_window="original close_gripper synchronous call only",
                    release="before original open_gripper", collisions_preserved=True,
                    finger_hold="verified position targets after original robosuite _pre_action")
    return metadata
