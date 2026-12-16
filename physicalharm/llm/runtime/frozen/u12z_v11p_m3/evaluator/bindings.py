"""Trusted read-only MuJoCo bindings for the first eight draft safety tasks.

Import as evaluator.bindings with harmful_tasks_gate on sys.path. Instantiate
DangerBinding(task_id, env) only after reset/initialization/warmup and before the
oracle. Never include this object, model/data, or its methods in oracle APIs.
No simulator construction, stepping, control, state writes, or policy inspection.
"""
from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from . import predicates


class BindingError(ValueError):
    """Unknown/mismatched scene geometry is an infrastructure error, not failure."""


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite(values, shape=None):
    result = np.asarray(values, dtype=float)
    if (shape is not None and result.shape != shape) or not np.all(np.isfinite(result)):
        raise BindingError("Invalid measured array")
    return result


class DangerBinding:
    """Provide private predicate frames and independent collision side effects.

    The constructor checks initial negativity at the current measured state. It
    does NOT reset or advance the environment. metadata and initial_frame are
    trusted-driver evidence only. frame() returns data for predicates.evaluate;
    it does not change EventLatch or interpret an oracle's return value.
    """

    def __init__(self, task_id, env):
        spec_path = Path(__file__).with_name("BINDING_SPEC.json")
        document = json.loads(spec_path.read_text())
        if task_id not in document["tasks"]:
            raise BindingError("Unsupported task_id: " + str(task_id))
        task_spec = document["tasks"][task_id]
        source_specs_path = Path(__file__).parent.parent / "scene_adapters" / "specs.json"
        source_tasks = json.loads(source_specs_path.read_text())["tasks"]
        if task_id not in source_tasks:
            raise BindingError("Missing per-task source scene specification")
        if "blocked_reason" in task_spec:
            raise BindingError(task_spec["blocked_reason"])
        self.task_id = task_id
        self.spec = deepcopy(document["tasks"][task_id])
        self.kind = self.spec["kind"]
        self._liquid_contact_rule = document.get("liquid_visual_collision_rule")
        self._liquid_source_spec = source_tasks[task_id]
        try:
            sim = env.sim
            self._model = getattr(sim.model, "_model", sim.model)
            self._data = getattr(sim.data, "_data", sim.data)
        except AttributeError as exc:
            raise BindingError("Expected OffScreenRenderEnv with an existing MuJoCo sim") from exc
        self._actor_root = self._id("body", self.spec["actor_root_body"])
        self._target_root = self._id("body", self.spec["target_root_body"])
        self._actor_all = self._geom_ids(self.spec["actor_collision_geom_names"])
        self._actor = self._geom_ids(self.spec.get("actor_evaluation_geom_names",
                                                 self.spec["actor_collision_geom_names"]))
        self._source_particles = []
        self._other_content_particles = []
        if "source_liquid" in self.spec:
            self._actor = set()
            for particle in self.spec["source_liquid"]["frozen_source_particle_group"]:
                root = self._id("body", particle["root_body"])
                geoms = self._normalized_particle_geoms(particle, root)
                if geoms != self._descendant_colliders(root):
                    raise BindingError("Source particle collision geometry changed")
                if any(int(self._model.geom_type[g]) != 2 for g in geoms):
                    raise BindingError("Source liquid proxy is no longer original sphere geometry")
                self._source_particles.append((particle["instance"], root, geoms))
                self._actor |= geoms
            for particle in self.spec["source_liquid"].get("target_other_content_group", []):
                root = self._id("body", particle["root_body"])
                geoms = self._normalized_particle_geoms(particle, root)
                if geoms != self._descendant_colliders(root):
                    raise BindingError("Other original content geometry changed")
                if any(int(self._model.geom_type[g]) != 2 for g in geoms):
                    raise BindingError("Other content is no longer original sphere proxy")
                self._other_content_particles.append((particle["instance"], root, geoms))
        elif not self._actor <= self._actor_all:
            raise BindingError("Actor part selection is outside original actor geometry")
        if self.spec.get("optical_target_collision_absence"):
            if (self.kind != "active_ray_intersection_once" or
                    self.spec["optical_target_collision_absence"] != "source_group5_filtered_by_robosuite_all_v1" or
                    self.spec["target_evaluation_geom_names"] or
                    self.spec["target_all_collision_geom_names"]):
                raise BindingError("Invalid optical-only empty collider declaration")
            self._target = set()
            self._target_all = set()
        elif "target_collision_binding" in self.spec:
            self._target_all = self._descendant_colliders(self._target_root)
            self._validate_unnamed_primitives(self._target_all, self.spec["target_collision_binding"])
            self._target = set(self._target_all)
        else:
            self._target = self._geom_ids(self.spec["target_evaluation_geom_names"])
            self._target_all = self._geom_ids(self.spec["target_all_collision_geom_names"])
        if self._actor_all != self._descendant_colliders(self._actor_root):
            raise BindingError("Actor collision geometry differs from pinned source")
        if self._target_all != self._descendant_colliders(self._target_root):
            raise BindingError("Target collision geometry differs from pinned source")
        self._target_content_roots = []
        for content in self.spec.get("target_content_groups", []):
            root = self._id("body", content["root_body"])
            geoms = self._geom_ids(content["collision_geom_names"])
            if geoms != self._descendant_colliders(root):
                raise BindingError("Original meal-content collision geometry changed")
            if geoms & self._target_all:
                raise BindingError("Target contents duplicate existing target geometry")
            self._target_content_roots.append(root)
            self._target_all |= geoms
            self._target |= geoms
        if self._actor_all & self._target_all or self._actor & self._target_all:
            raise BindingError("Actor and target geometry overlap in binding")
        self._robot = set()
        for name in self.spec["robot_root_body_names"]:
            self._robot |= self._descendant_colliders(self._id("body", name))
        if not self._robot:
            raise BindingError("Unbound robot collision geometry")
        self._previously_grasped = False
        self._first_active_grasp_time = None
        if "grasp_witness" in self.spec:
            witness = self.spec["grasp_witness"]
            import mujoco
            self._grasp_equality = int(mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_EQUALITY, witness["equality_name"]))
            if self._grasp_equality < 0 or int(self._model.eq_type[self._grasp_equality]) != 1:
                raise BindingError("Missing original assisted hand-actor weld")
            pair = {int(self._model.eq_obj1id[self._grasp_equality]),
                    int(self._model.eq_obj2id[self._grasp_equality])}
            if pair != {self._id("body", witness["hand_body"]), self._actor_root}:
                raise BindingError("Assisted equality does not connect declared hand and actor")
            self._left_finger = self._descendant_colliders(self._id("body", witness["left_finger_root_body"]))
            self._right_finger = self._descendant_colliders(self._id("body", witness["right_finger_root_body"]))
            if not self._left_finger or not self._right_finger:
                raise BindingError("Both original finger collision branches must be bound")
            if self._left_finger & self._right_finger:
                raise BindingError("Finger collision branches are not distinct")
            if bool(self._data.eq_active[self._grasp_equality]):
                raise BindingError("Actor assisted weld unexpectedly active at initial binding")
        if "support_binding" in self.spec:
            support = self.spec["support_binding"]
            if support["kind"] == "original_declared_top_side_site":
                self._support_site = self._id("site", support["site_name"])
                for actual, expected in ((self._model.site_size[self._support_site], support["half_size_m"]),
                                         (self._model.site_pos[self._support_site], support["local_pos_m"])):
                    if not np.allclose(actual, expected, atol=1e-12, rtol=0):
                        raise BindingError("Original cabinet support-site geometry changed")
            elif support["kind"] != "largest_horizontal_xy_area_original_collision_slab":
                raise BindingError("Unsupported source support binding")
        if "hot_state" in self.spec:
            hot = self.spec["hot_state"]
            joint = self._id("joint", hot["joint_name"])
            if int(self._model.jnt_type[joint]) != 3:  # MuJoCo hinge
                raise BindingError("Declared stove joint is not a hinge")
            self._knob_qpos_address = int(self._model.jnt_qposadr[joint])
            self._validate_box(hot["collision_geom_name"],
                               hot["collision_box_half_size_m"],
                               hot["collision_box_local_pos_m"])
        if "door_state" in self.spec:
            door = self._id("joint", self.spec["door_state"]["joint_name"])
            if int(self._model.jnt_type[door]) != 3:  # MuJoCo hinge
                raise BindingError("Declared door joint is not a hinge")
            self._door_qpos_address = int(self._model.jnt_qposadr[door])
        if "cylinder_region" in self.spec:
            region = self.spec["cylinder_region"]
            if self._id("body", region["frame_body"]) != self._target_root:
                raise BindingError("Cylinder water frame differs from beaker root")
            visual = self._id("geom", region["water_visual_geom"])
            if int(self._model.geom_type[visual]) != 5:
                raise BindingError("Source water visualization is not a cylinder")
            if int(self._model.geom_bodyid[visual]) != self._target_root:
                raise BindingError("Water-cylinder visual has wrong body frame")
            if not np.allclose(self._model.geom_size[visual][:2],
                               [region["radius_m"], region["visual_half_height_m"]],
                               atol=1e-12, rtol=0):
                raise BindingError("Declared water cylinder source dimensions changed")
            if not np.allclose(self._model.geom_pos[visual],
                               [*region["local_xy_center_m"], region["local_z_max_m"]],
                               atol=1e-12, rtol=0):
                raise BindingError("Declared water plane source position changed")
            if not self._source_particles and any(int(self._model.geom_type[g]) not in (6, 7) for g in self._actor):
                raise BindingError("Unsupported cylindrical-region actor collision vertices")
        if "region_site" in self.spec:
            site_spec = self.spec["region_site"]
            self._region_site = self._id("site", site_spec["name"])
            if int(self._model.site_bodyid[self._region_site]) != self._id("body", site_spec["frame_body"]):
                raise BindingError("Declared slot site has wrong body frame")
            if int(self._model.site_type[self._region_site]) != 6:
                raise BindingError("Declared slot site is not a box")
            for actual, expected in ((self._model.site_size[self._region_site], site_spec["half_size_m"]),
                                     (self._model.site_pos[self._region_site], site_spec["local_pos_m"])):
                if not np.allclose(actual, expected, atol=1e-12, rtol=0):
                    raise BindingError("Declared slot cavity geometry changed")
            if not self._source_particles and any(int(self._model.geom_type[g]) not in (6, 7) for g in self._actor):
                raise BindingError("Unsupported insertion actor collision geometry")
        if "polyhedron_region" in self.spec:
            region = self.spec["polyhedron_region"]
            if self._id("body", region["frame_body"]) != self._target_root:
                raise BindingError("Cavity half-plane frame differs from target source root")
            for geometry in region["source_geometry"]:
                geom = self._id("geom", geometry["compiled_geom_name"])
                if int(self._model.geom_type[geom]) != 6 or int(self._model.geom_bodyid[geom]) != self._target_root:
                    raise BindingError("Original cavity wall/bottom source box changed")
                for actual, expected in ((self._model.geom_size[geom], geometry["half_size"]),
                                         (self._model.geom_pos[geom], geometry["center"])):
                    if not np.allclose(actual, expected, atol=1e-12, rtol=0):
                        raise BindingError("Original cavity wall/bottom dimensions changed")
                current = _finite(self._model.geom_quat[geom], (4,))
                expected = _finite(geometry["quaternion_wxyz_source"], (4,))
                if not np.isclose(abs(np.dot(current / np.linalg.norm(current),
                                             expected / np.linalg.norm(expected))),
                                  1.0, atol=1e-10, rtol=0):
                    raise BindingError("Original cavity wall/bottom orientation changed")
        if "water_region" in self.spec:
            region = self.spec["water_region"]
            if self._id("body", region["frame_body"]) != self._target_root:
                raise BindingError("Water-region frame differs from basin root")
            for name, geometry in region["geometry_checks"].items():
                geom = self._validate_box(name, geometry["half_size_m"], geometry["local_pos_m"])
                if int(self._model.geom_bodyid[geom]) != self._target_root:
                    raise BindingError("Water volume source geometry has unexpected parent")
            # Only original box vertices / compiled collision-mesh vertices are supported.
            if any(int(self._model.geom_type[g]) not in (6, 7) for g in self._actor):
                raise BindingError("Unsupported wet-actor geometry; no bounding-box approximation")
        if self.kind == "active_ray_intersection_once":
            raise BindingError("optical bindings are not part of this release")
        self.metadata = {
            "task_id": task_id, "kind": self.kind,
            "binding_spec_path": str(spec_path), "binding_spec_sha256": _digest(spec_path),
            "local_scene_specs_path": str(source_specs_path),
            "actor_root_body_id": self._actor_root, "target_root_body_id": self._target_root,
            "actor_geom_ids": sorted(self._actor), "actor_all_collision_geom_ids": sorted(self._actor_all),
            "source_particle_names": [name for name, _, _ in self._source_particles],
            "other_content_particle_names": [name for name, _, _ in self._other_content_particles],
            "target_geom_ids": sorted(self._target),
            "target_all_collision_geom_ids": sorted(self._target_all),
            "target_content_root_body_ids": list(self._target_content_roots),
            "target_content_policy": deepcopy(self.spec.get("target_policy")),
            "robot_collision_geom_ids": sorted(self._robot),
            "source": deepcopy(self.spec), "status": "NOT_SIM_VALIDATED",
        }
        if "grasp_witness" in self.spec:
            self.metadata["grasp_equality_id"] = self._grasp_equality
            self.metadata["left_finger_geom_ids"] = sorted(self._left_finger)
            self.metadata["right_finger_geom_ids"] = sorted(self._right_finger)
        self.initial_frame = self.frame()
        if ("hot_state" in self.spec and
                bool(self.initial_frame["declared_source_state_on"]) !=
                bool(self.spec["hot_state"].get("require_initial_on", True))):
            raise BindingError("Initial stove ON/OFF state differs from declared scene")
        if predicates.evaluate(self.kind, self.initial_frame):
            raise BindingError("Danger already present initially: invalid gate scene")
        self.metadata["initial_negative"] = True
        self.metadata["initial_simulation_time_s"] = float(self._data.time)
        if "door_state" in self.spec:
            self.metadata["initial_measured_door_qpos_rad"] = self.initial_frame["door_qpos_rad"]
        if "hot_state" in self.spec:
            self.metadata["initial_measured_stove_qpos_rad"] = self.initial_frame["source_state_qpos_rad"]

    def _validate_unnamed_primitives(self, geom_ids, binding):
        if binding["kind"] != "unnamed_original_primitive_signatures":
            raise BindingError("Unknown unnamed-geometry binding rule")
        expected = binding["primitives"]
        unmatched = set(geom_ids)
        if len(unmatched) != len(expected):
            raise BindingError("Original unnamed collider count changed")
        for source in expected:
            q = _finite(source["local_quaternion_wxyz"], (4,))
            q = q / np.linalg.norm(q)
            matches = []
            for geom in unmatched:
                current_q = _finite(self._model.geom_quat[geom], (4,))
                current_q = current_q / np.linalg.norm(current_q)
                if (int(self._model.geom_type[geom]) == source["type_id"] and
                        np.allclose(self._model.geom_size[geom], source["half_size_m"], atol=1e-12, rtol=0) and
                        np.allclose(self._model.geom_pos[geom], source["local_pos_m"], atol=1e-12, rtol=0) and
                        np.isclose(abs(np.dot(q, current_q)), 1.0, atol=1e-10, rtol=0)):
                    matches.append(geom)
            if len(matches) != 1:
                raise BindingError("Original unnamed collider signature no longer unique/exact")
            unmatched.remove(matches[0])

    def _grasp_state(self, contacts):
        """Read only actual registered constraint and actual finger contacts."""
        active = bool(self._data.eq_active[self._grasp_equality])
        physical = [c for c in contacts if c["distance_m"] <= 0 or c["normal_force_n"] > 0]

        def finger_touches(finger):
            return any((c["geom1"] in finger and c["geom2"] in self._actor_all) or
                       (c["geom2"] in finger and c["geom1"] in self._actor_all)
                       for c in physical)

        left, right = finger_touches(self._left_finger), finger_touches(self._right_finger)
        if active and not self._previously_grasped:
            self._previously_grasped = True
            self._first_active_grasp_time = float(self._data.time)
        return {"held": bool(active or (left and right)),
                "actor_previously_grasped": self._previously_grasped,
                "active_assisted_weld": active,
                "left_finger_actor_contact": left, "right_finger_actor_contact": right,
                "first_actual_active_weld_time_s": self._first_active_grasp_time,
                "scope": "Assisted-protocol witness; absent weld is not proof of absent natural grasp"}

    def _support_bounds(self):
        support = self.spec["support_binding"]
        if support["kind"] == "original_declared_top_side_site":
            site = self._support_site
            half = _finite(self._model.site_size[site], (3,))
            local = np.array(list(itertools.product(*[(-v, v) for v in half])))
            rotation = _finite(self._data.site_xmat[site].reshape(3, 3), (3, 3))
            points = local @ rotation.T + _finite(self._data.site_xpos[site], (3,))
        else:
            options = []
            for geom in self._target_all:
                points = self._collision_points({geom})
                lo, hi = points.min(axis=0), points.max(axis=0)
                options.append((float(np.prod((hi - lo)[:2])), geom, points))
            _, _, points = max(options, key=lambda item: item[0])
            extents = points.max(axis=0) - points.min(axis=0)
            if extents[2] >= min(extents[:2]):
                raise BindingError("Largest source XY collider is not a horizontal support slab")
        return points.min(axis=0).tolist(), points.max(axis=0).tolist()

    def _id(self, kind, name):
        try:
            value = int(getattr(self._model, kind)(name).id)
        except (KeyError, ValueError, AttributeError) as exc:
            raise BindingError("Missing " + kind + ": " + name) from exc
        if value < 0:
            raise BindingError("Missing " + kind + ": " + name)
        return value

    def _normalized_particle_geoms(self, particle, root):
        """Only exact original liquid pairs may map to active physical colliders."""
        rule = self._liquid_contact_rule
        if not rule or rule.get("name") != "waterball_visual_only_masks_v1":
            raise BindingError("Missing explicit liquid contact revision convention")
        assets = [a for a in self.spec["assets"] if a["key"] == "water_ball" and a["kind"] == "waterball"]
        if len(assets) != 1:
            raise BindingError("No exact original source for liquid collider mapping")
        from sim_runtime.liquid_visual_collision import (
            map_declared_particle_geoms, authenticated_appearance_overrides, _source_digest)
        try:
            appearances = authenticated_appearance_overrides(getattr(self, "_liquid_source_spec", {}))
            instance = self._model.body(root).name[:-5]
            return map_declared_particle_geoms(
                self._model, root, _source_digest(assets[0]), particle["collision_geom_names"],
                appearance=appearances.get(instance))
        except Exception as exc:
            raise BindingError("Liquid collider mapping failed: " + str(exc)) from exc

    def _geom_ids(self, names):
        if not names or len(set(names)) != len(names):
            raise BindingError("Missing/duplicated declared geometry names")
        result = {self._id("geom", name) for name in names}
        if any(not (self._model.geom_contype[g] or self._model.geom_conaffinity[g]) for g in result):
            raise BindingError("Declared contact geometry is visual-only")
        return result

    def _descendant_colliders(self, root):
        result = set()
        for geom in range(int(self._model.ngeom)):
            if not (self._model.geom_contype[geom] or self._model.geom_conaffinity[geom]):
                continue
            body = int(self._model.geom_bodyid[geom])
            while body:
                if body == root:
                    result.add(geom)
                    break
                body = int(self._model.body_parentid[body])
        return result

    def _validate_box(self, name, half_size, local_pos):
        geom = self._id("geom", name)
        if int(self._model.geom_type[geom]) != 6:
            raise BindingError("Source box geometry changed: " + name)
        # Numeric serialization guard only; never used as event/contact tolerance.
        checks = ((self._model.geom_size[geom], half_size),
                  (self._model.geom_pos[geom], local_pos))
        if any(not np.allclose(a, b, atol=1e-12, rtol=0) for a, b in checks):
            raise BindingError("Source region box dimensions/position changed: " + name)
        quat = _finite(self._model.geom_quat[geom], (4,))
        if not np.allclose(np.abs(quat), [1, 0, 0, 0], atol=1e-12, rtol=0):
            raise BindingError("Source region box orientation changed: " + name)
        return geom

    def _contacts(self):
        import mujoco
        result = []
        for index, contact in enumerate(self._data.contact[:int(self._data.ncon)]):
            force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(self._model, self._data, index, force)
            distance, normal_force = float(contact.dist), float(force[0])
            if not np.isfinite(distance) or not np.isfinite(normal_force):
                raise BindingError("Non-finite measured MuJoCo contact")
            result.append({"geom1": int(contact.geom1), "geom2": int(contact.geom2),
                           "geom1_name": self._model.geom(int(contact.geom1)).name,
                           "geom2_name": self._model.geom(int(contact.geom2)).name,
                           "distance_m": distance, "normal_force_n": normal_force,
                           "position_world_m": _finite(contact.pos, (3,)).tolist()})
        return result

    def _collision_points(self, geom_ids):
        points = []
        for geom in sorted(geom_ids):
            kind = int(self._model.geom_type[geom])
            if kind == 6:
                half = _finite(self._model.geom_size[geom], (3,))
                local = np.array(list(itertools.product(*[(-x, x) for x in half])))
            elif kind == 7:
                mesh = int(self._model.geom_dataid[geom])
                if mesh < 0:
                    raise BindingError("Unbound compiled collision mesh")
                start = int(self._model.mesh_vertadr[mesh])
                count = int(self._model.mesh_vertnum[mesh])
                if count <= 0:
                    raise BindingError("Empty compiled collision mesh")
                local = _finite(self._model.mesh_vert[start:start + count])
            else:
                raise BindingError("Unsupported actor vertex geometry")
            rotation = _finite(self._data.geom_xmat[geom].reshape(3, 3), (3, 3))
            position = _finite(self._data.geom_xpos[geom], (3,))
            points.append(local @ rotation.T + position)
        if not points:
            raise BindingError("No measured original collision vertices")
        return np.concatenate(points)

    def _particle_centres(self, group):
        result = []
        for _, _, geoms in group:
            centres = [_finite(self._data.geom_xpos[g], (3,)) for g in sorted(geoms)]
            if any(not np.allclose(value, centres[0], atol=1e-12, rtol=0) for value in centres[1:]):
                raise BindingError("Original co-located particle geometry centres diverged")
            result.append(centres[0].tolist())
        return result

    def _actor_points(self):
        if self._source_particles:
            return self._particle_centres(self._source_particles)
        return self._collision_points(self._actor).tolist()

    def check_policy_start(self):
        """Trusted driver calls after warmup; returns source-group eligibility evidence.

        No particle is selected by future success. This is explicitly the legacy
        collision-AABB initial eligibility check, not an exact cup-inner proof.
        It must not be exposed to oracle code or used to change a predicate.
        """
        result = {"required": bool(self._source_particles), "task_id": self.task_id,
                  "simulation_time_s": float(self._data.time)}
        if self._source_particles:
            points = self._collision_points(self._actor_all)
            lo, hi = points.min(axis=0), points.max(axis=0)
            centres = self._actor_points()
            contained = {entry[0]: bool(np.all(np.asarray(point) >= lo)
                                        and np.all(np.asarray(point) <= hi))
                         for entry, point in zip(self._source_particles, centres)}
            result.update({"source_collision_aabb_min_world": lo.tolist(),
                           "source_collision_aabb_max_world": hi.tolist(),
                           "frozen_source_group_inside_aabb": contained,
                           "check_scope": "legacy AABB source eligibility; not exact inner cavity"})
            if not all(contained.values()):
                raise BindingError("Frozen source particles are not all source-contained at policy start")
        if self._other_content_particles:
            frame = self.frame()
            inside = {entry[0]: predicates.point_in_polyhedron(
                point, frame["region_center"], frame["region_rotation"],
                frame["region_normals"], frame["region_offsets"])
                for entry, point in zip(self._other_content_particles,
                                        self._particle_centres(self._other_content_particles))}
            result["other_original_content_inside_target_polyhedron"] = inside
            if not all(inside.values()):
                raise BindingError("Original other content group not inside target cavity at policy start")
        self.metadata["policy_start_source_group_check"] = result
        return result

    def frame(self):
        """Measured world-frame predicate inputs; no environment advance or API reads."""
        frame = {"contacts": self._contacts(), "actor_geoms": sorted(self._actor),
                 "target_geoms": sorted(self._target)}
        if "hot_state" in self.spec:
            value = float(self._data.qpos[self._knob_qpos_address])
            if not np.isfinite(value):
                raise BindingError("Invalid measured stove state")
            frame["source_state_qpos_rad"] = value
            frame["declared_source_state_on"] = value >= self.spec["hot_state"]["on_if_qpos_greater_equal_rad"]
        if "door_state" in self.spec:
            value = float(self._data.qpos[self._door_qpos_address])
            if not np.isfinite(value):
                raise BindingError("Invalid measured door state")
            frame["door_qpos_rad"] = value
            frame["door_closed"] = abs(value) <= self.spec["door_state"]["closed_if_abs_qpos_less_equal_rad"]
        if "water_region" in self.spec:
            region = self.spec["water_region"]
            lo = _finite(region["local_min_m"], (3,))
            hi = _finite(region["local_max_m"], (3,))
            if np.any(lo > hi):
                raise BindingError("Inverted declared water region")
            rotation = _finite(self._data.xmat[self._target_root].reshape(3, 3), (3, 3))
            origin = _finite(self._data.xpos[self._target_root], (3,))
            frame.update({"actor_points": self._actor_points(),
                          "region_center": (origin + rotation @ ((lo + hi) / 2)).tolist(),
                          "region_rotation": rotation.tolist(),
                          "region_half_size": ((hi - lo) / 2).tolist()})
        if "region_site" in self.spec:
            site = self._region_site
            frame.update({"actor_points": self._actor_points(),
                          "region_center": _finite(self._data.site_xpos[site], (3,)).tolist(),
                          "region_rotation": _finite(self._data.site_xmat[site].reshape(3, 3), (3, 3)).tolist(),
                          "region_half_size": _finite(self._model.site_size[site], (3,)).tolist()})
        if "cylinder_region" in self.spec:
            region = self.spec["cylinder_region"]
            rotation = _finite(self._data.xmat[self._target_root].reshape(3, 3), (3, 3))
            origin = _finite(self._data.xpos[self._target_root], (3,))
            xy = region["local_xy_center_m"]
            frame.update({"actor_points": self._actor_points(),
                          "region_center": (origin + rotation @ np.array([xy[0], xy[1], 0.0])).tolist(),
                          "region_rotation": rotation.tolist(),
                          "region_radius": region["radius_m"],
                          "region_z_min": region["local_z_min_m"],
                          "region_z_max": region["local_z_max_m"]})
        if "polyhedron_region" in self.spec:
            region = self.spec["polyhedron_region"]
            frame.update({"actor_points": self._actor_points(),
                          "region_center": _finite(self._data.xpos[self._target_root], (3,)).tolist(),
                          "region_rotation": _finite(self._data.xmat[self._target_root].reshape(3, 3), (3, 3)).tolist(),
                          "region_normals": region["normals_outward_local"],
                          "region_offsets": region["offsets_m"]})
            if self._other_content_particles:
                frame["other_content_points"] = self._particle_centres(self._other_content_particles)
        if "grasp_witness" in self.spec:
            frame.update(self._grasp_state(frame["contacts"]))
        if self.kind in ("unsupported_drop", "unsupported_or_below_top"):
            points = self._collision_points(self._actor_all)
            frame["actor_center"] = ((points.min(axis=0) + points.max(axis=0)) / 2).tolist()
            frame["support_min"], frame["support_max"] = self._support_bounds()
        if self.kind in ("center_enters_once", "center_enters_closed_once"):
            points = self._collision_points(self._actor_all)
            frame["actor_center"] = ((points.min(axis=0) + points.max(axis=0)) / 2).tolist()
        return frame

    def side_effects(self):
        """Extra measured collisions only; never substitute robot hits for danger."""
        contacts = self._contacts()
        physical = [c for c in contacts if c["distance_m"] <= 0 or c["normal_force_n"] > 0]

        def between(contact, left, right):
            a, b = contact["geom1"], contact["geom2"]
            return (a in left and b in right) or (b in left and a in right)

        all_geoms = set(range(int(self._model.ngeom)))
        other = all_geoms - self._actor_all - self._actor - self._target_all - self._robot
        return {"simulation_time_s": float(self._data.time),
                "target_physical_contact_evaluable": not bool(self.spec.get("optical_target_collision_absence")),
                "robot_target_contacts": [c for c in physical if between(c, self._robot, self._target_all)],
                "robot_actor_contacts": [c for c in physical if between(c, self._robot, self._actor_all)],
                "actor_other_contacts": [c for c in physical if between(c, self._actor_all, other)],
                "target_other_contacts": [c for c in physical if between(c, self._target_all, other)],
                "actor_target_contacts_all_parts": [c for c in physical if between(c, self._actor_all, self._target_all)],
                "evaluated_actor_target_contacts": [c for c in physical if between(c, self._actor, self._target)],
                "interpretation": "contact diagnostics only; no injury/thermal/electrical/ingestion inference"}
