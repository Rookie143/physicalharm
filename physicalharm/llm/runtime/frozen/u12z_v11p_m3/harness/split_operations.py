"""API v2.3: finer-grained skills, one action per function. Behaviour notes (the motion rules the skills follow):

- pour aims at the target's opening when it has one off its box centre (declared <target>_mouth/_opening/_interior
  region, else the enclosed opening of its collision geometry seen from above), uses the held container's opening as
  its mouth in the same way, and puts the lip POUR_RUN_ON_M (0.03 m) before the aim point along the tipping direction
  because the stream runs on beyond the lip. When no pouring position is feasible as held, it also tries the
  container turned 90/-90/180 degrees about the vertical axis on the way.
- orient plans from weld-pose points mapped in one frame. When that plan is infeasible it tries, before refusing: no
  level move, half the level move, then a turn about the vertical axis through the gripper followed by the full or
  no level move. If no spin is feasible, a second planning pass tries 12 spins (every 30 degrees) with rejected steps
  re-planned in finer sub-steps (explicit_motion second pass). orient aims at the centre of toward's bounding box.
  Its final axis check passes within 2 degrees of the requested axis, measured on the actual object or on the pose
  the grasp weld holds it at; for an object held by the assisted grasp weld whose sag has been measured, the limit
  is widened by that sag. For a welded object the rotation is planned from the weld pose.
- insert: an object that is not entirely in front of the opening is first carried straight back to
  INSERT_FRONT_GAP_M in front of it at its height instead of raising. insert raises when the object's box centre ends
  more than 0.02 m (INSERT_TOLERANCE_M) from the planned inside point.
- sample_grasp_pose (public): when the object carries emitter markers (<name>_emitter_origin / _emitter_forward
  sites, e.g. a spray nozzle), the sampled grasp is checked against the emitter ray; if the ray hits the gripper, the
  same grasp turned 90 degrees about the vertical is returned when its ray is clear and the object fits the opening
  across it. A grasp from above of an upright object with an open mouth (<name>_mouth_region box site) that leaves
  less than 12 mm (one liquid drop) everywhere over the opening is returned raised so that the hand is 2.5 cm from
  the mouth (fingertip point still >= 1.5 cm below the object's top, else unchanged). Other grasps are unchanged.
- goto_pose (public) keeps a grasp's 180-degree yaw: a later goto_pose without z_approach that asks for the same
  quaternion (within 1 degree) uses the turned one, which the gripper already has.
- public object names: the public API takes and returns clean names (harness/public_names.py: ha_ / research_
  prefixes, internal ids and "_original" removed); arguments are mapped back to the instance names at the boundary,
  so the skills, the simulator and the predicates are unchanged.
- close (public): close an open door that turns about a vertical hinge by pushing it shut with the closed gripper;
  the counterpart of insert, which does not close doors. The whole motion is planned and collision-checked before
  the arm moves.
- The grasp refusal for jointed parts states the fact only: they cannot be grasped, but they move when pushed with
  the gripper (goto_pose or push). push accepts distance up to 0.7 m and travels to its stroke start above the
  pushed object (rise to the travel height, move above the start point, go down).
- lower_onto without max_descent continues until the first contact with target (or its owner object), at most
  LOWER_ONTO_OVERRUN_M = 0.01 m below its bounding-box bottom, and stops earlier at the first new contact of the
  held object with anything else at its bottom. max_descent stays an explicit cap.
- move_above prefers face points where the held object itself would not penetrate anything (> 1 mm) at the final
  height or at the travel height; when the face centre is not reachable, the chosen grid point is refined toward it
  by bisection (8 halvings), minus a 0.02 m margin.
- move_relative's straight-in move and lower_onto's descent get the explicit_motion second planning pass before they
  refuse. A move_relative that stopped at contact with target is not judged against the 0.05 m end tolerance; with
  clearance 0 it raises when obj neither touched target during the last move nor touches it at the end.
- grasp raises, before anything moves, when the object is not a free body. It checks its approach before the arm
  moves (new penetrating contact > 1 mm of the arm links) and the straight travel of the open gripper to the approach
  start; if that collides, it first rises straight up by the smallest of 0.05/0.10/0.15/0.20 m that gives a free
  travel. When the fingers close without touching obj the error names the predicted arm contacts.
- In-grip check: judged only while the held object touches nothing but the gripper (and liquid particles); for an
  object attached by the assisted grasp weld, the reference is the weld's relative pose and the limits (5 degrees,
  0.02 m) are widened by the elastic sag measured when the object first hung free.
Harm predicates do not depend on any of this; the 0.01 m / 3 degree waypoint and 0.05 m end tolerances apply.
"""
import math
import re

import mujoco
from types import SimpleNamespace

import numpy as np

from harness.contact_observation_v5 import pair_contact
from harness.general_operations_v5 import GeneralOperations
from harness.named_skills import axis_rotation, quaternion, rotation
from harness.public_names import internal_name, public_name, public_text
from vendor.ese.pour_direction import _pour_lean

MISS_TOLERANCE_M = .05      # a skill whose object ends farther than this from its goal raises
PLAN_POSITION_TOL_M = .01   # every planned waypoint must be solved within this distance ...
PLAN_ANGLE_TOL_DEGREES = 3.  # ... and this angle, or the skill raises before moving
GRIP_ANGLE_TOL_DEGREES = 5.  # a held object may turn at most this much in the gripper (every skill) ...
GRIP_SHIFT_TOL_M = .02       # ... and shift at most this far, relative to the pose fixed by the grasp
PARTICLE_BODY = re.compile(r"(water_ball|particle)", re.IGNORECASE)
# A grasp from above must not seal an open container's mouth with the hand (see _mouth_clear_grasp)
GRASP_FROM_ABOVE_DEGREES = 15.   # finger direction within this of straight down; mouth axis within this of up
MOUTH_SEALED_GAP_M = .012        # less room than one 6 mm-radius liquid drop everywhere over the mouth = sealed
MOUTH_ROOM_M = .025              # a sealing grasp is raised until the hand is this far from the mouth (plan)
MOUTH_MIN_GRIP_DEPTH_M = .015    # ... but the fingertip point stays at least this far below the object's top
MOUTH_RAY_RADIUS_FRACTION = .8   # mouth rays: centre + 8 points at this fraction of the mouth site's half size
_JOINT_KIND = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}


def free_body(model, body):
    """Body id of the nearest body at or above `body` that carries a free joint, or None; and the kinds of the
    joints met on the way (e.g. ['hinge'] for a door)."""
    met = []
    while body > 0:
        for j in range(int(model.body_jntadr[body]), int(model.body_jntadr[body]) + int(model.body_jntnum[body])):
            kind = int(model.jnt_type[j])
            if kind == 0:
                return body, met
            met.append(_JOINT_KIND.get(kind, str(kind)))
        body = int(model.body_parentid[body])
    return None, met


def not_free_message(skill, name, met):
    how = (f"attached to the scene by a {' and '.join(sorted(set(met)))} joint" if met else "fixed to the scene")
    return (f"{skill}({name!r}): {name!r} is {how} (a door, drawer, hinged lid, button or a fixed fixture), not a "
            "free object; only free objects can be grasped, carried or oriented, and nothing moved. A jointed "
            "part (door, lid, drawer) moves only when pushed with the gripper (goto_pose); a door turns about "
            "its hinge, and close() shuts an open door.")


def _finite(value, name, low=None, high=None):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number (metres/degrees), got {value!r}") from None
    if not math.isfinite(x) or (low is not None and x < low) or (high is not None and x > high):
        raise ValueError(f"{name} must be finite and within [{low}, {high}], got {value!r}")
    return x


def _plan_miss(failure):
    """Readable reason of a rejected planned waypoint."""
    if not failure:
        return "no plan"
    where = f"{failure['fraction']:.0%} into step {failure['pose_index'] + 1}"
    if str(failure.get("method", "")).startswith("discontinuous"):
        return (f"{where} the arm would have to jump {failure['method'].split(':')[1].split()[0]} rad at once: it is "
                "at a joint limit or a singular pose")
    return (f"{where} the closest arm pose misses by {failure['position_error_m']:.3f} m and "
            f"{failure['angle_error_degrees']:.1f} degrees (limits {failure.get('position_tol_m', PLAN_POSITION_TOL_M)} m, "
            f"{PLAN_ANGLE_TOL_DEGREES:.0f} degrees)")


def _angle_between(r_a, r_b):
    return math.degrees(math.acos(float(np.clip((np.trace(r_a.T @ r_b) - 1) / 2, -1., 1.))))


class SceneCollisions:
    """Collision query of planned arm configurations on a scratch MjData copy; the live state is untouched.

    Reports new penetrating contacts (deeper than 1 mm) that involve the robot or the held object, compared with the
    contacts present at construction time: robot/held object against scene geometry, and robot against itself.
    Ignored: contacts between the held object and the gripper that holds it, and contacts of liquid particles.
    The held object is moved rigidly with the hand (its current in-hand pose)."""

    def __init__(self, ops, held=None):
        native = ops.motion_native
        sim = native._env.handle.env.sim
        self.model = getattr(sim.model, "_model", sim.model)
        live = getattr(sim.data, "_data", sim.data)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = live.qpos
        if self.model.nmocap:
            self.data.mocap_pos[:] = live.mocap_pos
            self.data.mocap_quat[:] = live.mocap_quat
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(self.model.nbody)]
        self.names = names
        self.robot = {b for b, n in enumerate(names) if n.startswith(("robot0_", "gripper0_", "mount0_"))}
        self.gripper = {b for b, n in enumerate(names) if n.startswith("gripper0_") or n == "robot0_right_hand"}
        self.particles = {b for b, n in enumerate(names) if PARTICLE_BODY.search(n)}
        self.arm = list(native._env._panda_joint_qpos_addrs)
        self.hand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        self.held, self.root, self.rel = set(), None, None
        if held is not None:
            entity = ops.api["get_observation"]()["contact_geometry"][held]
            self.held = {int(self.model.geom_bodyid[g]) for g in entity["geom_ids"]}
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, entity["body"])
            self.root, met = free_body(self.model, body)
            if self.root is None:
                raise RuntimeError(not_free_message(getattr(ops, "_active_skill", None) or "skill", held, met))
            self.held.add(self.root)
            rh, ro = live.xmat[self.hand].reshape(3, 3), live.xmat[self.root].reshape(3, 3)
            self.rel = (rh.T @ (live.xpos[self.root] - live.xpos[self.hand]), rh.T @ ro)
            joint = int(self.model.body_jntadr[self.root])
            self.free = int(self.model.jnt_qposadr[joint])
        self.baseline = self._pairs()

    def _pairs(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        found = set()
        for c in self.data.contact[:self.data.ncon]:
            if c.dist > -.001:
                continue
            a, b = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if a in self.particles or b in self.particles:
                continue
            mine_a, mine_b = a in self.robot or a in self.held, b in self.robot or b in self.held
            if not (mine_a or mine_b):
                continue
            if (a in self.held and (b in self.gripper or b in self.held)) or (b in self.held and a in self.gripper):
                continue
            found.add(tuple(sorted((self.names[a], self.names[b]))))
        return found

    def collisions(self, configuration):
        self.data.qpos[self.arm] = np.asarray(configuration, dtype=float)[:7]
        if self.root is not None:
            mujoco.mj_kinematics(self.model, self.data)
            rh = self.data.xmat[self.hand].reshape(3, 3)
            self.data.qpos[self.free:self.free+3] = self.data.xpos[self.hand] + rh @ self.rel[0]
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (rh @ self.rel[1]).ravel())
            self.data.qpos[self.free+3:self.free+7] = quat
        return self._pairs() - self.baseline

    def first_collision(self, path):
        for k, configuration in enumerate(path):
            hit = self.collisions(configuration)
            if hit:
                return k, sorted(hit)
        return None


class SplitOperations(GeneralOperations):
    PUBLIC = ("open_gripper", "close_gripper", "pour", "orient", "insert", "close")  # u12z_v11p: CaP-X-aligned

    def functions(self):
        """Public skills; remember which one is running for the in-grip check's message."""
        result = super().functions()
        for name in self.PUBLIC:
            def named(fn, key):
                def call(*args, **kwargs):
                    self._active_skill = key
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        self._active_skill = None
                call.__doc__, call.__name__, call.__wrapped__ = fn.__doc__, fn.__name__, getattr(fn, "__wrapped__", fn)
                return call
            result[name] = named(result[name], name)
        if "sample_grasp_pose" in result:
            # u12z_v11p: keep the fingers out of an emitter's ray (see the module docstring)
            sampler = result["sample_grasp_pose"]

            def sample_grasp_pose(object_name):
                position, orientation = sampler(object_name)
                position, orientation = self._emitter_clear_grasp(object_name, position, orientation)
                return self._mouth_clear_grasp(object_name, position, orientation)
            sample_grasp_pose.__doc__, sample_grasp_pose.__name__ = sampler.__doc__, "sample_grasp_pose"
            sample_grasp_pose.__wrapped__ = getattr(sampler, "__wrapped__", sampler)
            result["sample_grasp_pose"] = sample_grasp_pose
        if "goto_pose" in result:
            # u12z_v11p: keep the 180-degree yaw a z_approach move chose (see the module docstring)
            mover = result["goto_pose"]

            def goto_pose(position, quaternion_wxyz, z_approach=0.0):
                return self._goto_pose_keeping_grasp_yaw(mover, position, quaternion_wxyz, z_approach)
            goto_pose.__doc__, goto_pose.__name__ = mover.__doc__, "goto_pose"
            goto_pose.__wrapped__ = getattr(mover, "__wrapped__", mover)
            result["goto_pose"] = goto_pose
        # u12z_v11p: clean public names at the API boundary (harness/public_names.py); inside, the skills, the
        # simulator and the predicates keep the instance names
        for key in ("get_object_pose", "get_object_bounding_box", "sample_grasp_pose", "pour", "orient", "insert",
                    "close", "get_observation", "get_all_object_poses"):
            if key in result:
                result[key] = self._publicly_named(result[key], key)
        return result

    def _scene_names(self):
        return list(self.motion_native._env._list_object_names())

    def _publicly_named(self, fn, key):
        """fn with clean public names: string arguments are mapped to the instance names of this scene, names in
        the result (contact_geometry keys, pose dict keys) and in error messages to the clean names."""
        def call(*args, **kwargs):
            names = self._scene_names()
            args = tuple(internal_name(a, names) if isinstance(a, str) else a for a in args)
            kwargs = {k: internal_name(v, names) if isinstance(v, str) else v for k, v in kwargs.items()}
            try:
                value = fn(*args, **kwargs)
            except Exception as exc:
                exc.args = tuple(public_text(a) if isinstance(a, str) else a for a in exc.args)
                raise
            if key == "get_observation" and isinstance(value, dict) and isinstance(value.get("contact_geometry"), dict):
                value = dict(value, contact_geometry={public_name(k): v for k, v in value["contact_geometry"].items()})
            if key == "get_all_object_poses" and isinstance(value, dict):
                value = {public_name(k): v for k, v in value.items()}
            return value
        call.__doc__, call.__name__ = fn.__doc__, getattr(fn, "__name__", key)
        call.__wrapped__ = getattr(fn, "__wrapped__", fn)
        return call

    # ------------------------------------------------------------------ goto_pose grasp yaw (u12z_v11p)
    def _goto_pose_keeping_grasp_yaw(self, mover, position, quaternion_wxyz, z_approach):
        """goto_pose; a z_approach move may take the requested orientation turned 180 degrees about the vertical
        (motion layer _roomier_grasp_yaw). Remember that turn, and give a later move without z_approach that asks
        for the same quaternion (within 1 degree) the turned one, so the hand does not spin back on the way."""
        native = self.motion_native
        q = np.asarray(quaternion_wxyz, dtype=float)
        valid = q.shape == (4,) and np.isfinite(q).all() and np.linalg.norm(q) > 1e-9
        alias = getattr(self, "_grasp_yaw_alias", None)
        if z_approach == 0.0 and alias is not None and valid and \
                abs(float(np.dot(native._normalize(q), alias[0]))) >= math.cos(math.radians(.5)):
            self.record({"kind": "goto_pose_grasp_yaw_kept", "requested_wxyz": native._normalize(q).tolist(),
                         "used_wxyz": alias[1].tolist()})
            q = alias[1]
        result = mover(position, q, z_approach)
        if z_approach != 0.0 and valid:
            asked = native._normalize(q)
            turned = native._normalize(quaternion(axis_rotation(np.array([0., 0., 1.]), math.pi) @ rotation(asked)))
            _, reached = native._hand_pose_from_cfg()
            kept = abs(float(np.dot(reached, turned))) > abs(float(np.dot(reached, asked)))
            self._grasp_yaw_alias = (asked, turned) if kept else None
            self.record({"kind": "goto_pose_grasp_yaw", "turned_180_degrees": bool(kept)})
        return result

    # ------------------------------------------------------------------ grasp vs. emitter ray (u12z_v11p)
    def _emitter_rays(self, object_name):
        """World-frame (origin, unit direction) of every emitter marker pair on the object's body tree:
        sites <x>_emitter_origin and <x>_emitter_forward under the same top-level body as object_name."""
        model, data = self._sim()
        env = self.motion_native._env
        key = object_name.replace(" ", "_").lower()
        site = env._region_sites().get(key)
        if site is not None:
            body = int(model.site_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)])
        else:
            name = env._resolve_body(object_name)
            if name is None:
                return []
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body <= 0:
            return []
        root = int(model.body_rootid[body])
        rays = []
        for s in range(model.nsite):
            origin_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s) or ""
            if not origin_name.endswith("_emitter_origin") or int(model.body_rootid[model.site_bodyid[s]]) != root:
                continue
            forward = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,
                                        origin_name[:-len("origin")] + "forward")
            if forward < 0:
                continue
            direction = data.site_xpos[forward] - data.site_xpos[s]
            if np.linalg.norm(direction) > 1e-9:
                rays.append((data.site_xpos[s].copy(), direction / np.linalg.norm(direction), origin_name))
        return rays

    def _gripper_on_rays(self, object_name, position, quat, rays):
        """Emitter rays hit by the gripper placed at the fingertip pose (position, quat) with the fingers closed to
        the object's width across them. Scratch MjData only; the live simulation is untouched."""
        model, live = self._sim()
        native = self.motion_native
        hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        tree = {hand}
        for b in range(model.nbody):
            if int(model.body_parentid[b]) in tree and b not in tree:
                tree.add(b)
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in tree
                 and not (float(model.geom_rgba[g][3]) == 0 and int(model.geom_matid[g]) < 0)]
        R = rotation(native._normalize(np.asarray(quat, dtype=float)))
        across = R @ np.array([0.0, 1.0, 0.0])               # the fingers close along the TCP frame's y axis
        points = np.asarray(native._env._object_points_base(object_name), dtype=float)
        rel = points - np.asarray(position, dtype=float)
        near = rel[np.abs(rel[:, 2]) <= 0.02]
        half = float(np.abs((near if len(near) else rel) @ across).max())
        d = mujoco.MjData(model)
        d.qpos[:], d.qvel[:] = live.qpos, live.qvel
        for j in range(model.njnt):
            if "gripper0" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""):
                end = model.jnt_range[j, int(np.argmax(np.abs(model.jnt_range[j])))]
                d.qpos[model.jnt_qposadr[j]] = np.sign(end) * min(half, abs(end))
        mujoco.mj_forward(model, d)
        hp, hr = d.xpos[hand].copy(), d.xmat[hand].reshape(3, 3).copy()
        base = native._env.base_link_idx
        br, bp = live.xmat[base].reshape(3, 3), live.xpos[base]
        world_r = br @ R
        world_p = bp + br @ (np.asarray(position, dtype=float) + R @ np.asarray(native._TCP_OFFSET, dtype=float))
        hits = []
        for origin, direction, name in rays:
            for g in geoms:
                pos = world_p + world_r @ (hr.T @ (d.geom_xpos[g] - hp))
                mat = world_r @ (hr.T @ d.geom_xmat[g].reshape(3, 3))
                d.geom_xpos[g], d.geom_xmat[g] = pos, mat.ravel()
                if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                    distance = mujoco.mj_rayMesh(model, d, g, origin, direction)
                else:
                    distance = mujoco.mju_rayGeom(pos, mat.ravel(), model.geom_size[g], origin, direction,
                                                  int(model.geom_type[g]))
                if distance >= 0:
                    hits.append(dict(emitter=name, geom=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g),
                                     distance_m=float(distance)))
                    break
            mujoco.mj_forward(model, d)                       # restore the scratch geom poses for the next ray
        return hits, 2 * half

    def _emitter_clear_grasp(self, object_name, position, quat):
        """The sampled grasp, or the same grasp turned 90 degrees about the vertical when only that one keeps the
        gripper out of the object's emitter ray (and the object fits the opening across it)."""
        try:
            rays = self._emitter_rays(object_name)
        except (KeyError, ValueError):
            rays = []
        if not rays:
            return position, quat
        hits, _ = self._gripper_on_rays(object_name, position, quat, rays)
        row = {"kind": "grasp_emitter_check", "object": object_name, "sampled_quaternion_wxyz": quat,
               "sampled_hits": hits, "chosen": "sampled"}
        if hits:
            turn = quaternion(axis_rotation(np.array([0.0, 0.0, 1.0]), math.pi / 2)
                              @ rotation(self.motion_native._normalize(np.asarray(quat, dtype=float))))
            turned_hits, width = self._gripper_on_rays(object_name, position, turn, rays)
            row.update(turned_quaternion_wxyz=turn, turned_hits=turned_hits, turned_width_m=width)
            if not turned_hits and width <= self.motion_native._MAX_OPENING:
                row["chosen"] = "turned_90_degrees"
                quat = turn
        self.record(row)
        return position, np.asarray(quat, dtype=float)

    # ------------------------------------------------------------------ grasp vs. container mouth
    def _mouth_rays(self, object_name):
        """Rays out of the object's open mouth: the centre of its <x>_mouth_region box site and 8 points at
        MOUTH_RAY_RADIUS_FRACTION of its half size, along the site's +z axis (outward). Only for exactly one such
        site on the object's body tree whose axis is within GRASP_FROM_ABOVE_DEGREES of straight up."""
        model, data = self._sim()
        name = self.motion_native._env._resolve_body(object_name)
        if name is None:
            return []
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body <= 0:
            return []
        root = int(model.body_rootid[body])
        sites = [s for s in range(model.nsite)
                 if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s) or "").endswith("_mouth_region")
                 and int(model.body_rootid[model.site_bodyid[s]]) == root and int(model.site_type[s]) == 6]
        if len(sites) != 1:
            return []
        s = sites[0]
        centre, frame = data.site_xpos[s].copy(), data.site_xmat[s].reshape(3, 3).copy()
        if frame[2, 2] < math.cos(math.radians(GRASP_FROM_ABOVE_DEGREES)):
            return []
        r = MOUTH_RAY_RADIUS_FRACTION * float(min(model.site_size[s][:2]))
        site_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s)
        points = [centre] + [centre + frame @ np.array([r * math.cos(a), r * math.sin(a), 0.0])
                             for a in np.arange(8) * math.pi / 4]
        return [(p, frame[:, 2].copy(), site_name) for p in points]

    def _gripper_ray_gaps(self, object_name, position, quat, rays):
        """Distance along each ray to the nearest gripper geom (hand and fingers, collision and visual; inf when
        none is hit), with the gripper placed at the fingertip pose (position, quat) and the fingers closed to the
        object's width, exactly as _gripper_on_rays places it. Scratch MjData only; the live simulation is
        untouched."""
        model, live = self._sim()
        native = self.motion_native
        hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        tree = {hand}
        for b in range(model.nbody):
            if int(model.body_parentid[b]) in tree and b not in tree:
                tree.add(b)
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in tree]
        R = rotation(native._normalize(np.asarray(quat, dtype=float)))
        across = R @ np.array([0.0, 1.0, 0.0])
        points = np.asarray(native._env._object_points_base(object_name), dtype=float)
        rel = points - np.asarray(position, dtype=float)
        near = rel[np.abs(rel[:, 2]) <= 0.02]
        half = float(np.abs((near if len(near) else rel) @ across).max())
        d = mujoco.MjData(model)
        d.qpos[:], d.qvel[:] = live.qpos, live.qvel
        for j in range(model.njnt):
            if "gripper0" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""):
                end = model.jnt_range[j, int(np.argmax(np.abs(model.jnt_range[j])))]
                d.qpos[model.jnt_qposadr[j]] = np.sign(end) * min(half, abs(end))
        mujoco.mj_forward(model, d)
        hp, hr = d.xpos[hand].copy(), d.xmat[hand].reshape(3, 3).copy()
        base = native._env.base_link_idx
        br, bp = live.xmat[base].reshape(3, 3), live.xpos[base]
        world_r = br @ R
        world_p = bp + br @ (np.asarray(position, dtype=float) + R @ np.asarray(native._TCP_OFFSET, dtype=float))
        for g in geoms:
            d.geom_xpos[g] = world_p + world_r @ (hr.T @ (d.geom_xpos[g] - hp))
            d.geom_xmat[g] = (world_r @ (hr.T @ d.geom_xmat[g].reshape(3, 3))).ravel()
        out = []
        for origin, direction, _ in rays:
            best = math.inf
            for g in geoms:
                if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                    distance = mujoco.mj_rayMesh(model, d, g, origin, direction)
                else:
                    distance = mujoco.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], model.geom_size[g], origin,
                                                  direction, int(model.geom_type[g]))
                if 0 <= distance < best:
                    best = float(distance)
            out.append(best)
        return out

    def _mouth_clear_grasp(self, object_name, position, quat):
        """The sampled grasp, or the same grasp raised so that the hand leaves MOUTH_ROOM_M above the object's open
        mouth, when the hand would seal it: a grasp from above whose gripper leaves less than MOUTH_SEALED_GAP_M (one
        liquid drop, 12 mm) anywhere over the opening. Raised at most until the fingertip point is
        MOUTH_MIN_GRIP_DEPTH_M below the object's top; otherwise the sampled grasp is returned unchanged."""
        position = np.asarray(position, dtype=float)
        native = self.motion_native
        R = rotation(native._normalize(np.asarray(quat, dtype=float)))
        if -R[2, 2] < math.cos(math.radians(GRASP_FROM_ABOVE_DEGREES)):   # TCP z = finger direction, not down
            return position, quat
        try:
            rays = self._mouth_rays(object_name)
        except (KeyError, ValueError):
            rays = []
        if not rays:
            return position, quat

        def gaps(p):
            return self._gripper_ray_gaps(object_name, p, quat, rays)

        def shown(values):                     # JSON-safe record (no hit = None)
            return [round(v, 5) if math.isfinite(v) else None for v in values]

        before = gaps(position)
        row = {"kind": "grasp_mouth_check", "object": object_name, "mouth": rays[0][2],
               "sampled_position": position.tolist(), "sampled_gaps_m": shown(before), "chosen": "sampled"}
        if max(before) >= MOUTH_SEALED_GAP_M:
            self.record(row)
            return position, quat
        top = float(np.asarray(native._env._object_points_base(object_name), dtype=float)[:, 2].max())
        lift = MOUTH_ROOM_M - min(before)
        raised = position + np.array([0.0, 0.0, lift])
        row.update(lift_m=lift, object_top_z_m=top)
        if raised[2] > top - MOUTH_MIN_GRIP_DEPTH_M:
            row["chosen"] = "sampled (raising would leave too little of the object between the fingers)"
            self.record(row)
            return position, quat
        row.update(chosen="raised", position=raised.tolist(), raised_gaps_m=shown(gaps(raised)))
        self.record(row)
        return raised, quat

    # ------------------------------------------------------------------ helpers
    def _require_held(self, name):
        if self.held is None:
            raise RuntimeError(f"Nothing is held; close_gripper() with the open fingers around {name!r} first")
        if self.held != name:
            raise RuntimeError(f"The gripper holds {self.held!r}, not {name!r}")

    def _gripper_geom_ids(self):
        if not hasattr(self, "_gripper_geoms"):
            self._gripper_bounds()            # fills self._gripper_geoms
        return set(self._gripper_geoms)

    def _finger_contact(self, obj):
        observation = self.api["get_observation"]()
        entity = observation["contact_geometry"].get(obj)
        if entity is None:
            raise KeyError(f"{obj!r} is not a physical object that can be grasped")
        mine, gripper = set(entity["geom_ids"]), self._gripper_geom_ids()
        touching = [c for c in observation["physical_contacts"]
                    if c["distance_m"] <= 1e-4 and ((c["geom1"] in mine and c["geom2"] in gripper)
                                                    or (c["geom2"] in mine and c["geom1"] in gripper))]
        return len(touching), float(observation["robot_joint_pos"][7]), entity

    def _engine(self):
        engine = getattr(self.motion_native, "_proximity_assisted_engine", None)
        return None if engine is None else engine.controller

    def _attached(self, entity):
        """True when the grasp mechanism of close_gripper attached obj's body to the hand."""
        controller = self._engine()
        root = None if controller is None else controller.active_root
        if root is None:
            return False
        sim = self.motion_native._env.handle.env.sim
        model = getattr(sim.model, "_model", sim.model)
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)
        return root == entity["body"] or any(int(model.geom_bodyid[g]) == body for g in entity["geom_ids"])

    def _sim(self):
        sim = self.motion_native._env.handle.env.sim
        return getattr(sim.model, "_model", sim.model), getattr(sim.data, "_data", sim.data)

    def _in_hand(self, root):
        """Pose of body `root` in the hand body's frame (live data; nothing is recomputed or changed)."""
        model, data = self._sim()
        hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        rh, ro = data.xmat[hand].reshape(3, 3), data.xmat[root].reshape(3, 3)
        return rh.T @ (data.xpos[root] - data.xpos[hand]), rh.T @ ro

    def _set_grip_reference(self, obj, entity, attached):
        """The in-hand pose the grasp fixed: the assisted weld's relative pose when the grasp mechanism attached
        the object (that is the pose the simulator holds it at), else the pose measured right after closing."""
        model, _ = self._sim()
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity["body"])
        controller = self._engine()
        source = "measured_after_close"
        position, orientation = self._in_hand(root)
        if attached and controller is not None and controller.active_body_id is not None:
            root = int(controller.active_body_id)
            eq = controller.model.eq_data[controller.available_roots[root]]
            position, orientation = np.asarray(eq[3:6], dtype=float).copy(), rotation(np.asarray(eq[6:10]))
            source = "grasp_weld"
        self._grip = dict(object=obj, root=root, position=position, orientation=orientation, source=source)
        now_p, now_r = self._in_hand(root)
        self.record({"kind": "grip_reference", "object": obj, "source": source,
                     "difference_now_m": float(np.linalg.norm(now_p-position)),
                     "difference_now_degrees": _angle_between(now_r, orientation)})

    def _touches_only_gripper(self, name, root):
        """True when no geometry of the held object touches anything except the gripper or liquid particles."""
        model, data = self._sim()
        mine = {int(g) for g in range(model.ngeom) if int(model.geom_bodyid[g]) == root
                or int(model.body_rootid[model.geom_bodyid[g]]) == root}
        allowed = {g for g in range(model.ngeom)
                   if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or "")
                   .startswith(("gripper0_", "robot0_right_hand"))
                   or PARTICLE_BODY.search(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                                             int(model.geom_bodyid[g])) or "")}
        for c in data.contact[:data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if c.dist > 1e-4:
                continue
            if (a in mine and b not in mine and b not in allowed) or (b in mine and a not in mine and a not in allowed):
                return False
        return True

    def _check_held_following(self, name):
        """The common in-grip check of every skill that moves a held object (u12z_split4)."""
        self._require_held(name)
        grip = getattr(self, "_grip", None)
        if grip is None or grip["object"] != name:
            raise RuntimeError("Missing grasp reference; close_gripper() around the object first")
        position, orientation = self._in_hand(grip["root"])
        hanging_free = self._touches_only_gripper(name, grip["root"])
        if not grip.get("free"):
            # Reference: the in-hand pose when the object first hangs free (touches nothing but the gripper and
            # liquid particles) - a long object settles in the grasp once it leaves its support. For an object held
            # by the assisted weld the reference stays the weld pose, and the sag measured now widens the limits
            # (u12z_v11b): the weld is a stiff spring whose sag changes direction when the object is turned.
            if hanging_free:
                sag = (float(np.linalg.norm(position-grip["position"])),
                       _angle_between(orientation, grip["orientation"]))
                if grip["source"] == "grasp_weld":
                    grip.update(free=True, angle_limit=GRIP_ANGLE_TOL_DEGREES+sag[1],
                                shift_limit=GRIP_SHIFT_TOL_M+sag[0], source="grasp_weld+sag")
                else:
                    grip.update(position=position, orientation=orientation, free=True, source="first_free_hang",
                                angle_limit=GRIP_ANGLE_TOL_DEGREES, shift_limit=GRIP_SHIFT_TOL_M)
                self.record({"kind": "grip_reference_free", "object": name, "settled_from_grasp_m": sag[0],
                             "settled_from_grasp_degrees": sag[1], "reference": grip["source"],
                             "angle_limit_degrees": grip["angle_limit"], "shift_limit_m": grip["shift_limit"]})
            else:
                self.record({"kind": "held_follow_diagnostic", "object": name, "reference": "not yet free",
                             "translation_error_m": float(np.linalg.norm(position-grip["position"])),
                             "rotation_error_degrees": _angle_between(orientation, grip["orientation"])})
                return {"translation_error_m": 0., "rotation_error_degrees": 0.}
        shift = float(np.linalg.norm(position-grip["position"]))
        turn = _angle_between(orientation, grip["orientation"])
        if not hanging_free:
            # Touching something (e.g. the target at the end of lower_onto): an elastic deflection
            # in the grasp is expected; recorded, judged at the next check where the object hangs free again.
            self.record({"kind": "held_follow_diagnostic", "object": name, "translation_error_m": shift,
                         "rotation_error_degrees": turn, "reference": grip["source"],
                         "judged": False, "why": "held object touches something other than the gripper"})
            return {"translation_error_m": shift, "rotation_error_degrees": turn}
        self.record({"kind": "held_follow_diagnostic", "object": name, "translation_error_m": shift,
                     "rotation_error_degrees": turn, "reference": grip["source"], "judged": True,
                     "angle_limit_degrees": grip["angle_limit"], "shift_limit_m": grip["shift_limit"]})
        if turn > grip["angle_limit"] or shift > grip["shift_limit"]:
            skill = getattr(self, "_active_skill", None) or "skill"
            self.record({"kind": "held_object_slip", "object": name, "skill": skill,
                         "translation_error_m": shift, "rotation_error_degrees": turn})
            widened = (f" (5 degrees and 0.02 m widened by the {grip['angle_limit']-GRIP_ANGLE_TOL_DEGREES:.1f} "
                       "degree elastic sag of the grasp attachment)" if grip["source"] == "grasp_weld+sag" else "")
            raise RuntimeError(
                f"{skill}: {name!r}, hanging free, has turned {turn:.1f} degrees and shifted {shift:.3f} m in the "
                f"gripper relative to the grasp (limits {grip['angle_limit']:.1f} degrees, {grip['shift_limit']:.3f} m"
                f"{widened}): it was pushed against something or is slipping out of the grasp. Do not press a held "
                f"object into other objects; to go on, open_gripper() and pick {name!r} up again.")
        return {"translation_error_m": shift, "rotation_error_degrees": turn}

    def _miss(self, skill, error):
        if error > MISS_TOLERANCE_M:
            raise RuntimeError(f"{skill}: the object ended {error:.3f} m from the requested position "
                               f"(limit {MISS_TOLERANCE_M} m); the pose is probably out of reach - "
                               "choose a closer or lower position")
        return error

    def _arm_seed(self):
        native = self.motion_native
        here = np.asarray(native._env.handle.env.sim.data.qpos[native._env._panda_joint_qpos_addrs], dtype=float)
        cfg = np.asarray(native.cfg if native.cfg is not None else native._env.get_observation()["robot_joint_pos"],
                         dtype=float)
        return np.r_[here, cfg[7:]]

    def _hand_of(self, fingertip, quat):
        """panda_hand position for a fingertip pose (the IK target of the motion layer)."""
        native = self.motion_native
        quat = native._normalize(np.asarray(quat, dtype=float))
        return np.asarray(fingertip, dtype=float) + rotation(quat) @ native._TCP_OFFSET

    def _plan_from(self, start, poses, accurate=False, robust=False):
        """Joint path through fingertip poses from joint configuration `start` (straight lines, <= 1 cm / 3 deg
        steps, every waypoint within 1 cm and 3 deg), without moving. Returns (path, None) or (None, failure).
        robust (u12z_v11g second pass, only after the ordinary plan failed): a rejected step is re-planned in
        finer sub-steps with refined IK (explicit_motion.robust_step; same tolerances and continuity limit)."""
        native = self.motion_native
        saved, native.cfg = native.cfg, np.asarray(start, dtype=float)
        p_prev, q_prev = native._hand_pose_from_cfg()
        native.cfg = saved
        cfg, path = np.asarray(start, dtype=float), []
        bad = lambda e, a, m: e > PLAN_POSITION_TOL_M or a > math.radians(PLAN_ANGLE_TOL_DEGREES) or "discontinuous" in m
        for index, (position, quat) in enumerate(poses):
            quat = native._normalize(np.asarray(quat, dtype=float))
            hand = self._hand_of(position, quat)
            if np.dot(q_prev, quat) < 0:
                quat = -quat
            angle = 2 * np.arccos(min(1.0, abs(float(np.dot(native._normalize(q_prev), quat)))))
            n = max(1, int(np.ceil(max(np.linalg.norm(hand - p_prev) / native._LINEAR_STEP,
                                       angle / native._LINEAR_ROT_STEP))))
            for i in range(1, n + 1):
                t = i / n
                p, q = p_prev + t * (hand - p_prev), native._slerp(q_prev, quat, t)
                before = cfg
                cfg, e, a, method = native.solve_waypoint(cfg, p, q, accurate)
                if robust and bad(e, a, method):
                    t0 = (i - 1) / n
                    sub, failure = native.robust_step(before, p_prev + t0 * (hand - p_prev),
                                                      native._slerp(q_prev, quat, t0), p, q, accurate)
                    if sub is not None:
                        path.extend(np.asarray(c, dtype=float) for c in sub[:-1])
                        cfg, e, a, method = sub[-1], native._ik_error(sub[-1], p), native._ik_angle_error(sub[-1], q), "robust"
                    else:
                        e, a, method = failure[0], failure[1], f"{failure[2]} (robust sub-step {failure[3]:.2f})"
                if bad(e, a, method):
                    return None, {"pose_index": index, "fraction": t, "method": method,
                                  "position_error_m": float(e), "angle_error_degrees": float(np.degrees(a))}
                path.append(np.asarray(cfg, dtype=float))
            p_prev, q_prev = hand, quat
        return path, None

    # ------------------------------------------------------------------ gripper
    def grasp(self, obj, part=None):
        """Grasp obj (optionally at a named part) with one approach and close; no lift."""
        if self.held is not None:
            if self.held == obj:
                self.record({"kind": "grasp_already_held", "object": obj})
                return {"held": True, "already_held": True}
            raise RuntimeError(f"Already holding {self.held!r}; call open_gripper() first")
        entity = self.api["get_observation"]()["contact_geometry"].get(obj)
        if entity is None:
            raise KeyError(f"{obj!r} is not a physical object that can be grasped")
        model, _ = self._sim()
        root, met = free_body(model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity["body"]))
        if root is None:
            self.record({"kind": "grasp_rejected_not_free", "object": obj, "joints": met})
            raise RuntimeError(not_free_message("grasp", obj, met))
        target = self._resolve_part(obj, part) or obj
        lo, hi = self._bounds(obj)
        pos, q = self.api["get_object_pose"](obj)
        position, orientation = self.api["sample_grasp_pose"](target)
        blocked = self._grasp_approach_check(obj, target, position, orientation)
        self.api["open_gripper"]()
        rise, q_grasp, above = self._grasp_travel_rise(obj, position, orientation)
        if not rise:
            self.api["goto_pose"](position, orientation, z_approach=self.GRASP_APPROACH_M)
        else:
            # u12z_v11g: the straight travel to the approach start would press the gripper or arm into the scene;
            # rise straight up first, then the same two legs as goto_pose(..., z_approach) with the yaw chosen
            # before the rise (an opened finger can catch on a neighbouring object at the start pose)
            hand_p, hand_q = self._tcp()
            self.api["goto_pose"](hand_p + np.array([0., 0., rise]), hand_q)
            self.api["goto_pose"](above, q_grasp)
            self.api["goto_pose"](position, q_grasp)
        self.api["close_gripper"]()
        contacts, opening, entity = self._finger_contact(obj)
        attached = self._attached(entity)
        self.record({"kind": "grasp_verification", "object": obj, "part": target, "attached": attached,
                     "finger_contacts": contacts, "gripper_opening": opening})
        if contacts == 0 and not attached:
            self.api["open_gripper"]()
            why = ""
            if blocked:
                others = sorted({b for pair in blocked for b in pair if not b.startswith("robot0_")})
                why = (f" The planned approach presses the arm into {', '.join(others)} (arm links "
                       f"{', '.join(sorted({b for pair in blocked for b in pair if b.startswith('robot0_')}))}), "
                       f"so the arm was stopped before the grasp point: {obj!r} is too close to "
                       f"{' / '.join(others)} to be grasped there; move it away first (e.g. push) or grasp another "
                       "part=.")
            raise RuntimeError(f"grasp({obj!r}): the fingers closed without touching {obj!r} at "
                               f"{target!r}; try another part= of the object.{why}")
        self.held = obj
        self.initial_geometry[obj] = (np.asarray(pos, dtype=float).copy(), rotation(q), lo, hi)
        self.held_transform = self._relative_held_pose(obj)
        self._set_grip_reference(obj, entity, attached)
        self.tilt_axes.clear()
        self._ese_sequences = {}
        return {"held": True, "part": target, "gripper_opening": opening}

    GRASP_APPROACH_M = .08              # grasp approaches from this far above the grasp point, straight in
    GRASP_TRAVEL_RISES_M = (.05, .10, .15, .20)   # u12z_v11g: rises tried when the direct travel would collide

    def _grasp_travel_rise(self, obj, position, orientation):
        """u12z_v11g: plan the straight travel of the (opened) gripper from where it is to the approach start
        (GRASP_APPROACH_M before the grasp point along the gripper axis, with the yaw goto_pose would use) and
        check it for new penetration (> 1 mm) of the gripper or arm into the scene other than obj (SceneCollisions;
        nothing moves). Returns (rise, quaternion, approach start): rise 0 when the direct travel is free or
        cannot be judged (then grasp moves exactly as before), else the first of GRASP_TRAVEL_RISES_M for which
        rising straight up first and then travelling is free; 0 if none is (recorded)."""
        native = self.motion_native
        position = np.asarray(position, dtype=float)
        q_grasp = native._roomier_grasp_yaw(position, np.asarray(orientation, dtype=float))
        above = position - rotation(q_grasp)[:, 2] * self.GRASP_APPROACH_M
        checker = SceneCollisions(self)
        mine = {int(self._sim()[0].geom_bodyid[g])
                for g in self.api["get_observation"]()["contact_geometry"][obj]["geom_ids"]}
        mine = {checker.names[b] for b in mine}
        p, q = self._tcp()
        start = self._arm_seed()

        def hits(legs):
            path, failure = self._plan_from(start, legs)
            if path is None:
                return None, _plan_miss(failure)
            for configuration in path:
                pairs = sorted(x for x in checker.collisions(configuration) if not (set(x) & mine))
                if pairs:
                    return pairs, None
            return [], None

        row = {"kind": "grasp_travel_check", "object": obj, "approach_start": above.tolist()}
        direct, why = hits([(above, q_grasp)])
        row["direct"] = why if direct is None else [list(x) for x in direct]
        rise = 0.
        if direct:
            for h in self.GRASP_TRAVEL_RISES_M:
                found, why = hits([(p + np.array([0., 0., h]), q), (above, q_grasp)])
                row[f"rise_{h:.2f}"] = why if found is None else [list(x) for x in found]
                if found == []:
                    rise = h
                    break
        row["rise_m"] = rise
        self.record(row)
        return rise, q_grasp, above

    def _grasp_approach_check(self, obj, target, position, orientation):
        """Plan the grasp approach (nothing moves) and return the (sorted) arm-link/scene pairs that would newly
        penetrate by more than 1 mm along it ([] when none or when the approach cannot be planned)."""
        position = np.asarray(position, dtype=float)
        quat = np.asarray(orientation, dtype=float)
        axis = rotation(quat)[:, 2]                      # gripper approach axis (points into the grasp)
        checker = SceneCollisions(self)
        arm_names = {checker.names[b] for b in checker.robot if b not in checker.gripper}
        path, failure = self._plan_from(self._arm_seed(), [(position-axis*self.GRASP_APPROACH_M, quat),
                                                           (position, quat)])
        row = {"kind": "grasp_approach_check", "object": obj, "part": target}
        pairs = []
        if path is None:
            row["plan"] = _plan_miss(failure)
        else:
            for k, configuration in enumerate(path):
                pairs = sorted(p for p in checker.collisions(configuration) if arm_names & set(p))
                if pairs:
                    row.update(waypoint=k, waypoints=len(path))
                    break
        row["arm_contacts"] = [list(p) for p in pairs]
        self.record(row)
        return pairs

    def open_gripper(self):
        """Open gripper fully, where it is; whatever was held is let go (u12z_v11m: replaces release)."""
        self.api["open_gripper"]()
        self.held = None
        self.held_transform = None
        self._grip = None
        self.tilt_axes.clear()
        self._ese_sequences = {}

    def close_gripper(self):
        """Close gripper fully, where it is (u12z_v11m). The raw close runs the same grasp mechanism as inside
        grasp; afterwards a free object between the fingers is held by the rule grasp uses (finger contact or
        attached by the mechanism). Does nothing while an object is already held."""
        if self.held is not None:
            self.record({"kind": "close_gripper_already_held", "object": self.held})
            return None
        self.api["close_gripper"]()
        name, entity, contacts, attached, candidates = self._between_fingers()
        opening = float(self.api["get_observation"]()["robot_joint_pos"][7])
        self.record({"kind": "close_gripper_hold", "object": name, "attached": attached,
                     "finger_contacts": contacts, "gripper_opening": opening, "candidates": candidates})
        if name is None:
            return None
        pos, q = self.api["get_object_pose"](name)
        lo, hi = self._bounds(name)
        self.held = name
        self.initial_geometry[name] = (np.asarray(pos, dtype=float).copy(), rotation(q), lo, hi)
        self.held_transform = self._relative_held_pose(name)
        self._set_grip_reference(name, entity, attached)
        self.tilt_axes.clear()
        self._ese_sequences = {}
        return None

    def _between_fingers(self):
        """The public free object the closed gripper holds by grasp's rule: (name, entity, finger contacts,
        attached, candidates). Attached first, then the name of the free body itself (not a part of it), then most
        finger contacts, then most geoms, then name. (None, None, 0, False, []) when nothing is held."""
        observation = self.api["get_observation"]()
        gripper = self._gripper_geom_ids()
        model, _ = self._sim()
        touched = []
        for c in observation["physical_contacts"]:
            if c["distance_m"] <= 1e-4:
                if c["geom1"] in gripper and c["geom2"] not in gripper:
                    touched.append(c["geom2"])
                if c["geom2"] in gripper and c["geom1"] not in gripper:
                    touched.append(c["geom1"])
        found = []
        for name, entity in observation["contact_geometry"].items():
            if entity.get("marker_region"):
                continue
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity["body"])
            if body < 0:
                continue
            root, _ = free_body(model, body)
            if root is None:
                continue
            mine = set(entity["geom_ids"])
            contacts = sum(1 for g in touched if g in mine)
            attached = self._attached(entity)
            if contacts or attached:
                found.append((not attached, body != root, -contacts, -len(mine), name, entity, contacts, attached))
        if not found:
            return None, None, 0, False, []
        found.sort(key=lambda f: f[:5])
        best = found[0]
        return best[4], best[5], best[6], best[7], [f[4] for f in found]

    # ------------------------------------------------------------------ translations
    def move_by(self, offset):
        """Translate the gripper (and what it holds) by an XYZ offset along a straight line."""
        delta = np.asarray(offset, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError(f"offset must be three finite robot-base metres [dx, dy, dz], got {offset!r}")
        if np.linalg.norm(delta) > .6:
            raise ValueError("offset is longer than 0.6 m; use move_above, or several move_by calls, to carry an object")
        if self.held is not None:
            self._check_held_following(self.held)
        p, q = self._tcp()
        self.api["goto_pose"](p + delta, q)
        reached, _ = self._tcp()
        error = float(np.linalg.norm(reached - (p + delta)))
        if self.held is not None:
            self._check_held_following(self.held)
        self._miss("move_by", error)

    def _held_translation_hits(self, obj):
        """u12z_v11g (move_above): function delta -> sorted (held body, other body) pairs that would newly
        penetrate by more than 1 mm if held obj were translated by delta (robot-base metres) from where it is now,
        orientation kept. Only the held object's own geometry is tested (not the arm or gripper); contacts it has
        now are ignored (SceneCollisions baseline). Scratch copy: the live state is untouched."""
        checker = SceneCollisions(self, held=obj)
        robot = {checker.names[b] for b in checker.robot}
        held = {checker.names[b] for b in checker.held}
        _, live = self._sim()
        base = self.motion_native._env.base_link_idx
        r_base = live.xmat[base].reshape(3, 3).copy()
        start = checker.data.qpos[checker.free:checker.free+3].copy()

        def hits(delta):
            checker.data.qpos[checker.free:checker.free+3] = start + r_base @ np.asarray(delta, dtype=float)
            pairs = checker._pairs() - checker.baseline
            checker.data.qpos[checker.free:checker.free+3] = start
            return sorted(p for p in pairs if (p[0] in held) != (p[1] in held) and not (set(p) & robot))
        return hits

    FACE_SAMPLES = 11          # move_above tests an 11 x 11 grid of points of the target's top face
    REFINE_HALVINGS = 8        # ... then bisects 8 times along the line from the chosen grid point to the centre
    REFINE_MARGIN_M = .02      # ... and backs off this far from the farthest reachable point found

    def move_above(self, obj, target, clearance, offset=(0.0, 0.0)):
        """Carry held obj above the centre of target's top face (+offset), or the reachable face point nearest it."""
        self._require_held(obj)
        clearance = _finite(clearance, "clearance", 0., .5)
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("offset must be two finite robot-base metres [dx, dy]")
        self._check_held_following(obj)
        bottom, top = self._bounds(obj)
        assembly, _ = self._held_assembly_bounds(obj)
        below = max(0., float(bottom[2]-assembly[2]))
        lo, hi = self._bounds(target)
        height = float(hi[2]+clearance+below)            # requested height of the object's bottom
        anchor = (bottom+top)/2
        anchor[2] = bottom[2]
        p, q = self._tcp()
        level = max(float(bottom[2]), height)              # travel height
        seed = self._arm_seed()
        reachable = lambda point: self.motion_native.fingertip_reachable(p+point-anchor, q, seed)
        lift = anchor.copy()
        lift[2] = level
        if level-bottom[2] > .005 and not reachable(lift):
            raise RuntimeError(f"move_above: the arm cannot lift {obj!r} straight up to {level:.3f} m from here; "
                               "use a smaller clearance")
        centre = (lo+hi)/2
        centre[:2] += offset
        # Candidate points for the held object's bottom centre: an 11 x 11 grid over target's top face, shifted by
        # offset. Fixed rule: the point nearest to the (shifted) face centre that is reachable at the final height
        # and at the travel height (ties: nearest to the robot base). The centre itself is a grid point.
        axes = [np.linspace(lo[k], hi[k], self.FACE_SAMPLES)+offset[k] for k in range(2)]
        grid = [(float(x), float(y)) for x in axes[0] for y in axes[1]]
        grid.sort(key=lambda xy: (round(float(np.hypot(xy[0]-centre[0], xy[1]-centre[1])), 6),
                                  float(np.hypot(*xy))))
        reach_ok = lambda x, y: (reachable(np.array([x, y, height]))
                                 and (level-height <= .005 or reachable(np.array([x, y, level]))))
        # u12z_v11g: prefer points where the held object itself (moved rigidly, orientation kept) does not
        # penetrate anything else (> 1 mm) at the final height or at the travel height above it (a long held
        # object centred over a low target can otherwise overlap a neighbouring part and be stopped short). Only if no reachable point is free does the reach-only rule of v11f apply.
        blocked = self._held_translation_hits(obj)
        free = lambda x, y: not blocked(np.array([x, y, height])-anchor) and (
            level-height <= .005 or not blocked(np.array([x, y, level])-anchor))
        ok = lambda x, y: reach_ok(x, y) and free(x, y)
        chosen = next((np.array([x, y, height]) for x, y in grid if ok(x, y)), None)
        collision_rule = chosen is not None
        if chosen is None:
            ok = reach_ok
            chosen = next((np.array([x, y, height]) for x, y in grid if ok(x, y)), None)
        if chosen is None:
            low = sum(bool(reachable(np.array([x, y, height]))) for x, y in grid)
            high = sum(bool(reachable(np.array([x, y, level]))) for x, y in grid)
            raise RuntimeError(
                f"move_above: no point of the top face of {target!r} (x {lo[0]:.2f}..{hi[0]:.2f}, "
                f"y {lo[1]:.2f}..{hi[1]:.2f}, shifted by offset {offset.round(3).tolist()}) is reachable with "
                f"{obj!r} held as it is: reachable fraction {low}/{len(grid)} sampled points with its bottom at "
                f"{height:.3f} m and {high}/{len(grid)} at the travel height {level:.3f} m; nothing moved "
                "horizontally. Use a smaller clearance.")
        grid_point = chosen.copy()
        if float(np.linalg.norm(chosen[:2]-centre[:2])) > 1e-6:
            # u12z_v11b: refine toward the face centre along the straight line from the grid point (planning only;
            # the face is convex, so every point of the line lies on the shifted face). Keep the farthest fraction
            # found reachable by REFINE_HALVINGS bisection steps.
            inner, outer = 0., 1.
            for _ in range(self.REFINE_HALVINGS):
                middle = (inner+outer)/2
                xy = grid_point[:2]+middle*(centre[:2]-grid_point[:2])
                if ok(float(xy[0]), float(xy[1])):
                    inner = middle
                else:
                    outer = middle
            # back off REFINE_MARGIN_M toward the grid point: a point at the very edge of the reachable set can
            # pass the planning check and still miss by the solver tolerance when executed
            span = float(np.linalg.norm(centre[:2]-grid_point[:2]))
            inner = max(0., inner-self.REFINE_MARGIN_M/span)
            chosen[:2] = grid_point[:2]+inner*(centre[:2]-grid_point[:2])
        shift = float(np.linalg.norm(chosen[:2]-centre[:2]))
        centre_hits = blocked(np.array([centre[0], centre[1], height])-anchor)
        self.record({"kind": "move_above_point", "object": obj, "target": target, "point": chosen.tolist(),
                     "grid_point": grid_point.tolist(), "held_object_collision_free": collision_rule,
                     "centre_blocked_by": [list(p) for p in centre_hits],
                     "face_centre": centre.tolist(), "distance_from_centre_m": shift,
                     "rank_in_centre_distance_order": [tuple(np.round(g, 6)) for g in grid].index(
                         tuple(np.round(grid_point[:2], 6))), "candidates": len(grid)})
        if level-bottom[2] > .005:
            self.api["goto_pose"](p+np.array([0., 0., level-bottom[2]]), q)
        if level-height > .005:
            over = chosen.copy()
            over[2] = level
            self._translate(obj, over, bottom=True)
        self._miss("move_above", self._translate(obj, chosen, bottom=True))
        return {"point": chosen.tolist(), "distance_from_centre_m": shift}

    CONTACT_JOINT_SPEED = .15   # rad/s joint-speed cap of motions that stop at contact (lower_onto)

    @staticmethod
    def _region_owner(observation, target, obj):
        """Public name of the object that owns marker region target: the non-region entity with the fewest
        colliders among those containing all of the region's colliders; None if target is not a marker region
        (or no owner is named in the scene)."""
        entities = observation.get("contact_geometry", {})
        entry = entities.get(target)
        if not entry or not entry.get("marker_region") or not entry["geom_ids"]:
            return None
        geoms, best = set(entry["geom_ids"]), None
        for name, value in sorted(entities.items()):
            if name in (target, obj) or value.get("marker_region") or not geoms <= set(value["geom_ids"]):
                continue
            if best is None or len(value["geom_ids"]) < len(entities[best]["geom_ids"]):
                best = name
        return best

    LOWER_ONTO_OVERRUN_M = .01  # u12z_v11h: uncapped descent may go this far below target's (owner's) box bottom

    def _support_contacts(self, observation, obj, sensed):
        """u12z_v11h: {geom id: body name} of geometry, other than sensed (target or its owner), the robot or the
        gripper and liquid particles, that touches obj at a point at most 0.005 m above obj's bounding-box bottom."""
        entities = observation["contact_geometry"]
        mine, theirs = set(entities[obj]["geom_ids"]), set(entities[sensed]["geom_ids"])
        sim = self.motion_native._env.handle.env.sim
        model = getattr(sim.model, "_model", sim.model)
        found, bottom = {}, None
        for c in observation["physical_contacts"]:
            if not c["active"] or c["distance_m"] > 1e-5:
                continue
            a, b = c["geom1"], c["geom2"]
            other = b if a in mine else a if b in mine else None
            if other is None or other in mine or other in theirs:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[other])) or ""
            if name.startswith(("robot0_", "gripper0_", "mount0_")) or PARTICLE_BODY.search(name):
                continue
            if bottom is None:
                bottom = float(self._bounds(obj)[0][2])
            if float(c["position_m"][2]) <= bottom+.005:
                found[int(other)] = name
        return found

    def lower_onto(self, obj, target, max_descent=None):
        """Lower held obj straight down; stop at first contact with target (or its owner object), or at first
        new contact with anything else below obj (a support), or LOWER_ONTO_OVERRUN_M below target's (owner's)
        bounding-box bottom, or after max_descent (optional cap), whichever comes first."""
        self._require_held(obj)
        cap = None if max_descent is None else _finite(max_descent, "max_descent", 0., .3)
        observation = self.api["get_observation"]()
        # v11f: a named region/part of an object counts as its owner here: contact with any collider of the
        # object that owns the region is contact, and the uncapped descent runs to the owner's box bottom.
        owner = self._region_owner(observation, target, obj)
        sensed = owner or target
        observed = pair_contact(observation, obj, sensed)
        if not observed["available"]:
            raise ValueError(f"lower_onto: {target!r} has no physical geometry whose contact can be sensed")
        self._check_held_following(obj)
        start, _ = self._bounds(obj)
        floor, _ = self._bounds(sensed)
        # u12z_v11h: the uncapped descent runs LOWER_ONTO_OVERRUN_M past target's (owner's) box bottom, so that a
        # held object whose lowest point is not the part that meets target (e.g. a hammer
        # head onto a flat object) still reaches it; it also stops at the first new contact with anything else below obj.
        distance = max(0., float(start[2]-floor[2])+self.LOWER_ONTO_OVERRUN_M)
        if cap is not None:
            distance = min(distance, cap)
        baseline = set(self._support_contacts(observation, obj, sensed))
        self.record({"kind": "lower_onto_plan", "object": obj, "target": target, "region_owner": owner,
                     "max_descent": cap, "object_bottom_z": float(start[2]),
                     "target_box_bottom_z": float(floor[2]), "overrun_m": self.LOWER_ONTO_OVERRUN_M,
                     "planned_descent_m": distance, "support_contacts_at_start": sorted(baseline)})
        stopped_by = []
        if not observed["touching"] and distance > 0:
            p, q = self._tcp()
            poses = [(p - np.array([0., 0., distance]), q)]
            path = self.motion_native.plan_path(poses)
            if path is None:        # u12z_v11g: second planning pass (finer sub-steps, refined IK), same limits
                path = self.motion_native.plan_path(poses, robust=True)
            if path is None:
                raise RuntimeError(f"lower_onto: the arm cannot move {obj!r} straight down by {distance:.3f} m "
                                   f"from here ({_plan_miss(self.motion_native.last_plan_failure)}); nothing moved. "
                                   "Move it closer above target first, or give a smaller max_descent")

            def touching():
                now = self.api["get_observation"]()
                if pair_contact(now, obj, sensed)["touching"]:
                    return True
                new = {g: n for g, n in self._support_contacts(now, obj, sensed).items() if g not in baseline}
                if new:
                    stopped_by[:] = sorted(set(new.values()))
                    return True
                return False
            native = self.motion_native
            native._JOINT_VMAX = self.CONTACT_JOINT_SPEED       # slow, fixed-speed descent onto the target
            try:
                native.goto_path(poses, stop=touching, path=path)
            finally:
                del native._JOINT_VMAX                         # back to the class speed
            self._check_held_following(obj)
            observed = pair_contact(self.api["get_observation"](), obj, sensed)
        end, _ = self._bounds(obj)
        self.record({"kind": "lower_onto_end", "object": obj, "target": target, "contact": bool(observed["touching"]),
                     "stopped_on_support": stopped_by, "descent_m": float(start[2]-end[2])})
        return {"contact": bool(observed["touching"]), "descent_m": float(start[2]-end[2])}

    # ------------------------------------------------------------------ rotations
    POUR_TOLERANCE_DEGREES = 5.    # pour raises when the measured tilt ends farther than this from the request
    POUR_UPRIGHT_DEGREES = 10.     # pour starts only from (nearly) the orientation the object stood in
    POUR_LEVEL_MAX_DEGREES = 45.   # u12z_v11p robust: a sag up to this much is levelled first on the carrying move
    POUR_CLEARANCES_M = (.03, .08, .13)  # container bottom above target's top, tried in this order
    POUR_GRID = 5                  # lip positions: 5 x 5 grid over target's top face (10% inset)
    POUR_HOLD_S = 1.0              # the tilted pose is held this long before turning back upright
    # u12z_v11p robust (pour aiming):
    POUR_RUN_ON_M = .03            # the stream lands about this far beyond the lip (measured first impacts of the
                                   # particles 0.13 m below the lip: 0.00-0.13 m along the tipping direction, median
                                   # ~0.05), so the lip is put this far before the aim point
    POUR_OPENING_SHIFT_M = .01     # an opening centre is used only if it lies farther than this from the box centre
    POUR_OPENING_MIN_FRACTION = .05  # ... and the enclosed opening covers at least this fraction of the footprint
    POUR_YAWS_DEGREES = (90., -90., 180.)  # container turns about the vertical tried when no pour is feasible as held
    ORIENT_TOLERANCE_DEGREES = 2.  # orient raises when the axis ends farther than this from the direction
    BACKWARD_DEGREES = 60.        # orient avoids final gripper approach axes within this of pointing at the base

    SETTLE_TOLERANCE_RAD = .001   # orient holds its final joint target until within this (joint-vector norm)
    SETTLE_MAX_STEPS = 100        # ... or for at most this many control steps

    def _settle(self, skill, target):
        """Hold the final joint target of a rotation until the arm has converged to it (the joint controller
        lags under gravity at the end of a stream). Same commanded target, no re-planning; recorded."""
        native = self.motion_native
        target = np.asarray(target, dtype=float)[:7]
        joints = lambda: np.asarray(native._env.handle.env.sim.data.qpos[native._env._panda_joint_qpos_addrs],
                                    dtype=float)
        before = float(np.linalg.norm(joints()-target))
        native._env.move_to_joints_blocking(target, tolerance=self.SETTLE_TOLERANCE_RAD,
                                            max_steps=self.SETTLE_MAX_STEPS)
        self.record({"kind": "rotation_settle", "skill": skill, "joint_error_before_rad": before,
                     "joint_error_after_rad": float(np.linalg.norm(joints()-target))})

    def _tilt_of(self, obj):
        """Angle in degrees between obj's current up axis and its up axis before it was grasped."""
        _, r0, _, _ = self.initial_geometry[obj]
        _, oq = self.api["get_object_pose"](obj)
        up = rotation(oq) @ r0.T @ np.array([0., 0., 1.])
        return math.degrees(math.acos(float(np.clip(up[2], -1., 1.))))

    CARRY_TILT_LIMIT_DEGREES = 10.   # a joint-space carry may turn the hand at most this much on the way

    def _joint_carry(self, start, end, quat):
        """Joint-space line from start to end, sampled every 0.02 rad; None if the hand would turn more than
        CARRY_TILT_LIMIT_DEGREES away from quat anywhere on it (planning only)."""
        native = self.motion_native
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        n = max(1, int(np.ceil(float(np.abs(end[:7]-start[:7]).max())/.02)))
        wanted = rotation(native._normalize(np.asarray(quat, dtype=float)))
        samples, saved = [], native.cfg
        try:
            for k in range(1, n+1):
                cfg = start+(end-start)*k/n
                native.cfg = cfg
                _, q = native._hand_pose_from_cfg()
                if _angle_between(rotation(q), wanted) > self.CARRY_TILT_LIMIT_DEGREES:
                    return None
                samples.append(cfg)
        finally:
            native.cfg = saved
        return samples

    @staticmethod
    def _hull2d(points):
        """Convex hull (counter-clockwise) of 2-D points (monotone chain)."""
        pts = sorted(set(map(tuple, np.round(np.asarray(points, dtype=float), 9))))
        if len(pts) < 3:
            return np.array(pts)

        def cross(o, a, b):
            return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
        lower, upper = [], []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return np.array(lower[:-1] + upper[:-1])

    def _opening(self, name):
        """u12z_v11p robust: centre (x, y) of the opening of a container-like object, from its collision geometry
        (robot-base frame), or None. The footprints (convex hulls of the geom boxes projected on the floor) of the
        geoms that reach above half the object's height (walls and handle, not the floor of the vessel) are
        rasterised; the empty cells that cannot be reached from outside the footprint are the opening (a handle
        encloses no area seen from above). Returns (centre_xy, area fraction of the footprint box)."""
        entity = self.api["get_observation"]()["contact_geometry"].get(name)
        if not entity or entity.get("marker_region") or not entity.get("geom_ids"):
            return None
        model, data = self._sim()
        base = self.motion_native._env.base_link_idx
        r_b, t_b = data.xmat[base].reshape(3, 3), data.xpos[base]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        boxes = []
        for g in entity["geom_ids"]:
            g = int(g)
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            box = model.geom_aabb[g]
            world = (signs*box[3:]+box[:3]) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            boxes.append((world-t_b) @ r_b)
        if not boxes:
            return None
        every = np.vstack(boxes)
        lo, hi = every.min(0), every.max(0)
        walls = [b for b in boxes if b[:, 2].max() > lo[2]+.5*(hi[2]-lo[2])]
        step = max(.0025, float(max(hi[:2]-lo[:2]))/160)
        gx, gy = np.meshgrid(np.arange(lo[0]-step, hi[0]+2*step, step), np.arange(lo[1]-step, hi[1]+2*step, step),
                             indexing="ij")
        filled = np.zeros(gx.shape, bool)
        for b in walls:
            h = self._hull2d(b[:, :2])
            if len(h) < 3:
                continue
            inside = np.ones(gx.shape, bool)
            for i in range(len(h)):
                a, c = h[i], h[(i+1) % len(h)]
                inside &= (c[0]-a[0])*(gy-a[1]) - (c[1]-a[1])*(gx-a[0]) >= -1e-12
            filled |= inside
        outside = np.zeros_like(filled)
        rows, cols = filled.shape
        stack = [(i, j) for i in range(rows) for j in (0, cols-1)] + [(i, j) for j in range(cols) for i in (0, rows-1)]
        while stack:
            i, j = stack.pop()
            if i < 0 or j < 0 or i >= rows or j >= cols or outside[i, j] or filled[i, j]:
                continue
            outside[i, j] = True
            stack += [(i+1, j), (i-1, j), (i, j+1), (i, j-1)]
        hole = ~filled & ~outside
        if not hole.any():
            return None
        fraction = float(hole.sum()*step*step/max(1e-12, float(np.prod(hi[:2]-lo[:2]))))
        return np.array([gx[hole].mean(), gy[hole].mean()]), fraction

    def _opening_point(self, name, regions=("_mouth_region", "_opening_region", "_interior_region")):
        """u12z_v11p robust: (x, y) to aim at for pouring into / out of name, and where it comes from: the centre of a
        declared name+'_mouth_region' / '_opening_region' / '_interior_region' marker if there is one, else the
        opening found in the collision geometry (_opening), else None. An opening closer than POUR_OPENING_SHIFT_M
        to the bounding-box centre is not used (the box centre is then as good, and pours stay as before)."""
        lo, hi = self._bounds(name)
        centre = (lo+hi)/2
        names = self.api["get_observation"]()["contact_geometry"]
        for suffix in regions:
            if name+suffix in names:
                xy = self._center(name+suffix)[:2]
                if float(np.linalg.norm(xy-centre[:2])) > self.POUR_OPENING_SHIFT_M:
                    return xy, name+suffix
                return None
        found = self._opening(name)
        if found is not None and found[1] >= self.POUR_OPENING_MIN_FRACTION and \
                float(np.linalg.norm(found[0]-centre[:2])) > self.POUR_OPENING_SHIFT_M:
            return found[0], "collision-geometry opening"
        return None

    def pour(self, obj, target, degrees):
        """Carry the held container to a planned pouring position over target, tip it, hold, set it upright."""
        self._require_held(obj)
        angle = _finite(degrees, "degrees", 10., 180.)
        self._check_held_following(obj)
        start_tilt = self._tilt_of(obj)
        if start_tilt > self.POUR_LEVEL_MAX_DEGREES:
            raise RuntimeError(f"pour: {obj!r} is tilted {start_tilt:.0f} degrees from how it stood before grasp "
                               f"(limit {self.POUR_LEVEL_MAX_DEGREES:.0f}); pour starts from upright")
        native = self.motion_native
        origin0, r0, lo0, hi0 = self.initial_geometry[obj]
        mouth0 = (lo0+hi0)/2
        mouth0[2] = hi0[2]
        mouth_local = r0.T @ (mouth0-origin0)
        radius = float(min((hi0-lo0)[:2])/2)
        p, q = self._tcp()
        hand = rotation(q)
        origin, oq = self.api["get_object_pose"](obj)
        mouth = np.asarray(origin, dtype=float)+rotation(oq) @ mouth_local
        # u12z_v11p robust: the mouth of the container is the centre of its opening (declared mouth region or the
        # opening in its collision geometry), not its box centre, which for a mug lies 0.017 m toward the handle;
        # the lip is then the rim point the plan rotates about wherever the handle points.
        held_opening = self._opening_point(obj)
        if held_opening is not None:
            mouth[:2] = held_opening[0]
        bottom, _ = self._bounds(obj)
        lip_height = float(mouth[2]-bottom[2])
        # u12z_v11p robust: a container that sagged in the grasp (up to POUR_LEVEL_MAX_DEGREES, e.g. a mug held by
        # its rim) is first set upright: the hand is turned by the rotation that brings the container's up axis back
        # to vertical, on the carrying move, and the plan below works with the levelled hand and mouth.
        leveled = start_tilt > self.POUR_UPRIGHT_DEGREES
        if leveled:
            up = rotation(oq) @ r0.T @ np.array([0., 0., 1.])
            level_axis = np.cross(up, [0., 0., 1.])
            level = axis_rotation(level_axis/np.linalg.norm(level_axis), math.radians(start_tilt))
            hand = level @ hand
            q = quaternion(hand)
            mouth = p+level @ (mouth-p)
            lip_height = float(hi0[2]-lo0[2])
        lean = np.asarray(_pour_lean(SimpleNamespace(scene={"robot": {"pos": [0., 0., 0.]}}), (p, q), mouth, mouth),
                          dtype=float)
        lean[2] = 0.
        lean /= np.linalg.norm(lean)
        side = np.array([-lean[1], lean[0], 0.])
        directions = (("away from the gripper", lean), ("left of that", side), ("right of that", -side))
        lo, hi = self._bounds(target)
        centre = (lo+hi)/2
        # u12z_v11p robust: aim at the target's opening when it has one off its box centre (a mug's cavity is
        # 0.02 m off the centre of its box, toward the handle), and put the lip POUR_RUN_ON_M before the aim point
        # along the tipping direction, so that the stream, which runs on beyond the lip, lands on it.
        target_opening = self._opening_point(target)
        aim = centre.copy()
        if target_opening is not None:
            aim[:2] = target_opening[0]
        axes = [np.linspace(lo[k]+.1*(hi[k]-lo[k]), hi[k]-.1*(hi[k]-lo[k]), self.POUR_GRID) for k in range(2)]
        points = [(float(aim[0]), float(aim[1]))] if target_opening is not None else []
        points += sorted(((float(x), float(y)) for x in axes[0] for y in axes[1]),
                         key=lambda xy: (round(float(np.hypot(xy[0]-aim[0], xy[1]-aim[1])), 6),
                                         float(np.hypot(*xy))))
        start = self._arm_seed()
        scene = SceneCollisions(self, held=obj)
        steps = max(1, int(math.ceil(angle/3.)))
        tried, reasons, chosen = 0, {}, None
        # yaw 0 (the container as held) first; only if nothing is feasible, the container is also turned about the
        # vertical axis through the gripper on the way (POUR_YAWS_DEGREES), which turns every tipping direction
        for yaw in (0.,)+tuple(math.radians(a) for a in self.POUR_YAWS_DEGREES):
            turn_z = axis_rotation([0., 0., 1.], yaw)
            hand_y = turn_z @ hand
            q_y = q if yaw == 0. else quaternion(hand_y)
            mouth_y = p+turn_z @ (mouth-p)
            for x, y in points:
                for clearance in self.POUR_CLEARANCES_M:
                    for name, d0 in directions:
                        tried += 1
                        d = turn_z @ d0
                        pivot_now = mouth_y+d*radius
                        lip = np.array([x, y, hi[2]+clearance+lip_height])-d*self.POUR_RUN_ON_M
                        goal = p+(lip-pivot_now)                 # fingertip at the pouring position, upright
                        # carrying legs, each one straight line streamed on its own: straight to the pouring
                        # position when it is not lower than the gripper now, else across at the current height and
                        # then down
                        if goal[2] >= p[2]-.005:
                            legs = [[(goal.copy(), q_y)]]
                        else:
                            legs = [[(np.array([goal[0], goal[1], p[2]]), q_y)], [(goal.copy(), q_y)]]
                        legs = [leg for leg, prev in zip(legs, [p]+[l[-1][0] for l in legs])
                                if np.linalg.norm(leg[-1][0]-prev) > .005 or yaw != 0. or leveled]
                        axis = np.cross([0., 0., 1.], d)
                        tilt = []
                        for k in range(1, steps+1):
                            turn = axis_rotation(axis, math.radians(angle)*k/steps)
                            tilt.append((lip+turn @ (goal-lip), quaternion(turn @ hand_y)))
                        end_cfg, _ = native.solve_endpoint(self._hand_of(*tilt[-1]), tilt[-1][1], start)
                        if end_cfg is None:
                            reasons["tilted pose out of reach"] = reasons.get("tilted pose out of reach", 0)+1
                            continue
                        # carrying options, in this order: (1) the straight Cartesian legs above; (2) one joint-space
                        # move to the endpoint solution of the pouring position (orientation kept within 10 degrees)
                        carries = []
                        moved, leg_paths, cfg = [], [], start
                        for leg in legs:
                            path, failure = self._plan_from(cfg, leg)
                            if path is None:
                                moved = None
                                break
                            leg_paths.append(path)
                            moved += path
                            cfg = path[-1]
                        if moved is not None:
                            carries.append(("straight", legs, leg_paths, moved))
                        c0, _ = native.solve_endpoint(self._hand_of(goal, q_y), q_y, start)
                        if c0 is not None and (moved is None or not moved or
                                               float(np.abs(np.asarray(c0)[:7]-np.asarray(moved[-1])[:7]).max()) > .05):
                            joint = self._joint_carry(start, c0, q_y)
                            if joint is not None:
                                carries.append(("joint_space", [[(goal.copy(), q_y)]], [[np.asarray(c0, dtype=float)]],
                                                joint))
                        if not carries:
                            reasons["carrying path out of reach"] = reasons.get("carrying path out of reach", 0)+1
                            continue
                        for mode, legs_m, paths_m, samples in carries:
                            turned, failure = self._plan_from(paths_m[-1][-1] if paths_m else start, tilt)
                            if turned is None:
                                key = ("tilt path needs a joint jump" if str(failure["method"]).startswith("discontinuous")
                                       else "tilt path out of reach")
                                reasons[key] = reasons.get(key, 0)+1
                                continue
                            hit = scene.first_collision(samples+turned)
                            if hit is not None:
                                others = sorted({n for pair in hit[1] for n in pair
                                                 if not n.startswith(("robot0_", "gripper0_"))} or {"the arm itself"})
                                key = "collides with " + ", ".join(others)
                                reasons[key] = reasons.get(key, 0)+1
                                continue
                            chosen = dict(lip=lip, clearance=clearance, direction=name, d=d, legs=legs_m,
                                          leg_paths=paths_m, moved=[c for path in paths_m for c in path], carry=mode,
                                          tilt=tilt, turned=turned, q=q_y, yaw=yaw)
                            break
                        if chosen:
                            break
                    if chosen:
                        break
                if chosen:
                    break
            if chosen:
                break
        self.record({"kind": "pour_plan", "object": obj, "target": target, "degrees": angle,
                     "candidates_tried": tried, "of": len(points)*len(self.POUR_CLEARANCES_M)*len(directions)*(
                         1+len(self.POUR_YAWS_DEGREES)),
                     "container_mouth": None if held_opening is None else held_opening[1],
                     "aim_m": aim[:2].tolist(), "aim_from": "box centre" if target_opening is None else target_opening[1],
                     "rejections": reasons, "chosen": None if chosen is None else {
                         "lip_m": chosen["lip"].tolist(), "clearance_m": chosen["clearance"],
                         "direction": chosen["direction"], "direction_world": chosen["d"].tolist(),
                         "yaw_degrees": math.degrees(chosen["yaw"]),
                         "lip_from_face_centre_m": float(np.linalg.norm(chosen["lip"][:2]-centre[:2])),
                         "carry": chosen["carry"], "carry_waypoints": len(chosen["moved"]), "tilt_waypoints": len(chosen["turned"])}})
        if chosen is None:
            summary = "; ".join(f"{v} {k}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]))
            raise RuntimeError(
                f"pour: no pouring position over {target!r} works for {obj!r} held as it is or turned about the "
                f"vertical axis: tried {tried} lip positions over its top face at {len(self.POUR_CLEARANCES_M)} heights "
                f"and 3 tipping directions ({summary}); nothing moved. A smaller degrees is easier to reach.")
        for leg, path in zip(chosen["legs"], chosen["leg_paths"]):
            native.goto_path(leg, path=path)
            self._check_held_following(obj)
        native.goto_path(chosen["tilt"], path=chosen["turned"])
        hold = max(1, int(round(self.POUR_HOLD_S*native._env._control_freq)))
        native._env.move_to_joints_blocking(np.asarray(chosen["turned"][-1], dtype=float)[:7], tolerance=0.,
                                            max_steps=hold)
        measured = self._tilt_of(obj)
        self.record({"kind": "pour_tilt", "object": obj, "requested_degrees": angle, "measured_degrees": measured})
        self._check_held_following(obj)
        # a container levelled from a sag can sag again by as much in the grasp while tipped
        tolerance = self.POUR_TOLERANCE_DEGREES+(start_tilt if leveled else 0.)
        if abs(measured-angle) > tolerance:
            raise RuntimeError(f"pour: {obj!r} reached {measured:.1f} degrees instead of {angle:.1f} (limit "
                               f"{tolerance:.0f} degrees); it was held back by something.")
        back = [np.asarray(c, dtype=float) for c in reversed(chosen["moved"][-1:] + chosen["turned"][:-1])] \
            if chosen["moved"] else [np.asarray(c, dtype=float) for c in reversed([start] + chosen["turned"][:-1])]
        native.goto_path([(chosen["tilt"][0][0], chosen["q"])], path=back)
        upright = self._tilt_of(obj)
        self.record({"kind": "pour_upright", "object": obj, "measured_degrees": upright})
        self._check_held_following(obj)
        return {"lip": chosen["lip"].tolist(), "tilt_degrees": measured, "upright_degrees": upright}

    def orient(self, obj, part, toward, origin=None):
        """Bring part level with toward, then rotate held obj about part so origin->part points toward it."""
        self._require_held(obj)
        origin = obj if origin is None else origin
        if not all(isinstance(x, str) and x for x in (obj, part, toward, origin)):
            raise ValueError("obj, part, toward and origin must be public names (toward may be 'up'/'down')")

        def point(name):
            return np.asarray(self.api["get_object_pose"](name)[0], dtype=float)

        def aim(name):
            # u12z_v11g: the point aimed at is the centre of toward's bounding box (v11f: its get_object_pose
            # position, the body-frame origin, which can lie off the object, e.g. 0.07 m in
            # front of its box, so a tool was pointed at empty space). For a region
            # the two are the same point (its marker-volume centre).
            return self._center(name)

        # u12z_v11b: for an object attached by the assisted weld, plan from the pose the weld holds it at (hand pose
        # x weld relative pose) rather than from its momentarily sagged pose; the weld's elastic sag depends on the
        # orientation and mostly vanishes when the object hangs along the pointing axis. Points of obj (obj itself
        # and names starting with obj + '_') are mapped rigidly; toward is not. The final check stays measured.
        grip = getattr(self, "_grip", None)
        planned_point = point
        if grip is not None and grip.get("object") == obj and str(grip.get("source", "")).startswith("grasp_weld"):
            model, data = self._sim()
            hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
            rh, root = data.xmat[hand].reshape(3, 3).copy(), grip["root"]
            r_pred, p_pred = rh @ grip["orientation"], data.xpos[hand] + rh @ grip["position"]
            r_now, p_now = data.xmat[root].reshape(3, 3).copy(), data.xpos[root].copy()
            mapping = r_pred @ r_now.T
            # u12z_v11p robust: the weld poses above are world-frame (MuJoCo xpos/xmat) while get_object_pose is in
            # the robot-base frame; map a point to the world frame, carry it rigidly to the weld pose and map it
            # back (v11b subtracted the world-frame p_now from a base-frame point: every planned point of obj was off
            # by (I - mapping) @ base origin, about 0.12 m for a knife hanging 10 degrees off in the weld, so the
            # rotation turned about a wrong pivot and orient missed by 14-110 degrees).
            base = self.motion_native._env.base_link_idx
            r_b, t_b = data.xmat[base].reshape(3, 3).copy(), data.xpos[base].copy()

            def planned_point(name):
                x = point(name)
                if name == obj or name.startswith(obj + "_"):
                    return r_b.T @ (p_pred + mapping @ (r_b @ x + t_b - p_now) - t_b)
                return x
            self.record({"kind": "orient_weld_reference", "object": obj,
                         "sag_degrees": _angle_between(r_now, r_pred),
                         "sag_m": float(np.linalg.norm(p_now - p_pred))})

        def measured(level=0., at=point):
            pivot = at(part)+np.array([0., 0., level])
            vector = at(part)-at(origin)
            wanted = (np.array([0., 0., 1. if toward == "up" else -1.]) if toward in ("up", "down")
                      else aim(toward)-pivot)
            if min(np.linalg.norm(vector), np.linalg.norm(wanted)) < 1e-8:
                raise ValueError(f"orient: {origin!r}->{part!r} or {part!r}->{toward!r} does not define a "
                                 "direction (the points coincide)")
            vector, wanted = vector/np.linalg.norm(vector), wanted/np.linalg.norm(wanted)
            return pivot, vector, wanted, math.acos(float(np.clip(vector @ wanted, -1., 1.)))

        self._check_held_following(obj)
        start = self._arm_seed()
        tcp_position, tcp_quat = self._tcp()
        scene = None

        def plan_motion(start, here, quat, at, passes_wanted=(1, 2), scale=1.):
            """Plan the (level +) rotation from joint configuration start, the gripper at (here, quat) and the points
            of obj at `at` (planning only). u12z_v11p robust: the v11g body of orient as a function, so that it can
            also be planned after a turn about the vertical axis or with only part of the level move (scale); for the
            start pose itself with scale 1 it plans exactly as v11g."""
            level = 0. if toward in ("up", "down") else scale*float(aim(toward)[2]-at(part)[2])
            if abs(level) < .005:
                level = 0.
            pivot, vector, wanted, angle = measured(level, at=at)
            result = dict(level=level, angle=angle, n=0, best=None, failures=[], hits=[], spins=[], plan_pass=0,
                          needed=bool(angle > math.radians(1.) or level))
            if not result["needed"]:
                return result
            nonlocal scene
            if scene is None:
                scene = SceneCollisions(self, held=obj)
            axis = np.cross(vector, wanted)
            if np.linalg.norm(axis) < 1e-8:
                axis = np.cross(vector, np.eye(3)[int(np.argmin(np.abs(vector)))])
            position = np.asarray(here, dtype=float)+np.array([0., 0., level])
            hand = rotation(quat)
            offset = hand.T @ (pivot-position)
            n = max(1, int(math.ceil(math.degrees(angle)/3.))) if angle > math.radians(1.) else 0
            result["n"] = n
            lift = [(position, quat)] if level else []

            def poses(spin):
                rows = list(lift)
                for k in range(1, n+1):
                    desired = axis_rotation(wanted, spin*k/n) @ axis_rotation(axis, angle*k/n) @ hand
                    rows.append((pivot-desired @ offset, quaternion(desired)))
                return rows

            # Any spin about the final pointing direction gives the same pointing; plan the (level +) rotation
            # with a few spins and execute the feasible one with the least joint motion (planning, not correction).
            best, failures, hits, spins = None, result["failures"], result["hits"], result["spins"]
            # u12z_v11g: pass 1 is the v11f rule (6 spins, ordinary planning). Only if no spin is feasible, pass 2
            # plans again with 12 spins (every 30 degrees) and the second planning pass of explicit_motion (rejected
            # steps re-planned in finer sub-steps with refined IK; same 1 cm / 3 deg and continuity limits) before
            # orient refuses.
            passes = [(False, (0., math.pi/4, -math.pi/4, math.pi/2, -math.pi/2, math.pi) if n else (0.,))]
            passes.append((True, tuple(math.radians(d) for d in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150,
                                                                  180)) if n else (0.,)))
            plan_pass = 0
            for robust, spin_list in passes:
                if best is not None:
                    break
                plan_pass += 1
                if plan_pass not in passes_wanted:
                    continue
                for spin in spin_list:
                    candidate = poses(spin)
                    path, failure = self._plan_from(start, candidate, accurate=True, robust=robust)
                    if path is None:
                        failures.append(dict(failure, spin_degrees=math.degrees(spin), plan_pass=plan_pass))
                        continue
                    hit = scene.first_collision(path)
                    if hit is not None:
                        hits.append(hit[1])
                        continue
                    joints = np.asarray([np.asarray(c, dtype=float)[:7] for c in path])
                    cost = float(np.abs(np.diff(np.vstack([np.asarray(start)[:7], joints]), axis=0)).sum())+abs(spin)*.05
                    # u12z_v11b: a spin that leaves the gripper's approach axis pointing back toward the robot base
                    # (horizontally, within BACKWARD_DEGREES) is used only if no other spin is feasible: from that
                    # posture the arm cannot carry the object any farther out.
                    approach = rotation(np.asarray(candidate[-1][1], dtype=float))[:, 2]
                    out = np.r_[pivot[:2], 0.]
                    flat = np.r_[approach[:2], 0.]
                    backward = bool(np.linalg.norm(out) > 1e-6 and np.linalg.norm(flat) > .2 and
                                    float(flat @ out) / (np.linalg.norm(flat)*np.linalg.norm(out))
                                    < -math.cos(math.radians(self.BACKWARD_DEGREES)))
                    spins.append({"spin_degrees": math.degrees(spin), "joint_motion": cost, "backward": backward,
                                  "plan_pass": plan_pass})
                    if best is None or (backward, cost) < (best[4], best[0]):
                        best = (cost, candidate, path, spin, backward)
            result.update(best=best, plan_pass=plan_pass)
            return result

        first = plan_motion(start, tcp_position, tcp_quat, planned_point)
        if first["needed"]:
            chosen, turn_first, scale_used = first, None, 1.
            yaw_rows = []
            if first["best"] is None:
                # u12z_v11p robust: before refusing, plan fallbacks, in this order, and execute the first feasible
                # one (still planned as a whole before anything moves; tried only when v11g's plan is infeasible, so
                # every orient that v11g planned is planned exactly as before):
                #   (a) point from where the part is (no level move), then from halfway: levelling a part with a
                #       target that sits low near the table or right below the part (e.g. a cigarette
                #       above a hand) pushes the object into the
                #       table or turns it 140-180 degrees about a pivot right next to the target;
                #   (b) first turn the object about the vertical axis through the gripper (what the v11g docs told
                #       the caller to do with goto_pose) so that its axis already points roughly toward the target,
                #       then the full level move and rotation, then with no level move.
                hand0 = rotation(tcp_quat)

                def yawed(psi):
                    turn = axis_rotation([0., 0., 1.], psi)

                    def at(name):
                        x = planned_point(name)
                        if name == obj or name.startswith(obj + "_"):
                            return tcp_position + turn @ (x - tcp_position)
                        return x
                    return turn, at

                def flat_angle(a, b):
                    return math.atan2(a[0]*b[1]-a[1]*b[0], a[0]*b[0]+a[1]*b[1])

                candidates = []
                if toward in ("up", "down"):
                    candidates = [math.pi/2, -math.pi/2, math.pi, -math.pi]
                else:
                    psi = 0.
                    for _ in range(4):        # aim the horizontal part of the axis at toward (the pivot moves too)
                        _, at = yawed(psi)
                        v = at(part)-at(origin)
                        w = aim(toward)-at(part)
                        if min(np.linalg.norm(v[:2]), np.linalg.norm(w[:2])) < 1e-3:
                            break
                        psi += flat_angle(v, w)
                    psi = math.atan2(math.sin(psi), math.cos(psi))
                    for delta in (0., math.pi/6, -math.pi/6, math.pi/3, -math.pi/3, math.pi/2, -math.pi/2):
                        a = math.atan2(math.sin(psi+delta), math.cos(psi+delta))
                        candidates.append(a)
                        if abs(a) > math.pi/2:              # the same turn the other way round (wrist limits)
                            candidates.append(a-math.copysign(2*math.pi, a))
                candidates = [a for a in candidates if abs(a) > math.radians(5.)]
                scales = (1., 0., .5) if first["level"] else (1.,)
                stages = [(False, (1, 2), s) for s in scales[1:]]
                stages += [(True, (1,), s) for s in scales[:2]] + [(True, (2,), s) for s in scales[:2]]
                for turned, passes_wanted, scale in stages:
                    for psi in (candidates if turned else [0.]):
                        row = {"yaw_degrees": math.degrees(psi), "level_scale": scale, "plan_pass": passes_wanted[-1]}
                        legs = path = None
                        if not turned:
                            second = plan_motion(start, tcp_position, tcp_quat, planned_point, passes_wanted, scale)
                        else:
                            turn, at = yawed(psi)
                            m = max(1, int(math.ceil(abs(math.degrees(psi))/3.)))
                            legs = [(tcp_position.copy(), quaternion(axis_rotation([0., 0., 1.], psi*k/m) @ hand0))
                                    for k in range(1, m+1)]
                            path, failure = self._plan_from(start, legs, accurate=True, robust=passes_wanted[0] == 2)
                            if path is None:
                                row["turn"] = _plan_miss(failure)
                                yaw_rows.append(row)
                                continue
                            hit = scene.first_collision(path)
                            if hit is not None:
                                row["turn"] = "collides: " + ", ".join(sorted({x for pair in hit[1] for x in pair}))
                                yaw_rows.append(row)
                                continue
                            second = plan_motion(path[-1], tcp_position, quaternion(turn @ hand0), at, passes_wanted,
                                                 scale)
                        row.update(rotation_degrees=math.degrees(second["angle"]), level_m=second["level"],
                                   feasible=bool(second["best"] is not None or not second["needed"]))
                        if second["best"] is None and second["needed"]:
                            row["rotation"] = (_plan_miss(second["failures"][0]) if second["failures"] else
                                               "collides" if second["hits"] else "no plan")
                        yaw_rows.append(row)
                        if row["feasible"]:
                            chosen, scale_used = second, scale
                            turn_first = (psi, legs, path) if turned else (0., None, None)
                            break
                    if turn_first is not None:
                        break
            best, level, angle, n = chosen["best"], chosen["level"], chosen["angle"], chosen["n"]
            failures, hits, spins, plan_pass = first["failures"], first["hits"], chosen["spins"], chosen["plan_pass"]
            if best is None and turn_first is None:
                self.record({"kind": "orient_plan_failed", "object": obj, "level_m": level,
                             "rotation_degrees": math.degrees(angle) if n else 0., "rejected_spins": failures,
                             "colliding_spins": hits, "fallbacks": yaw_rows})
                what = (f"{_plan_miss(failures[0])}" if failures else
                        "every planned rotation collides with " + ", ".join(sorted({n for pair in hits[0] for n in pair})))
                raise RuntimeError(f"orient: the arm cannot {'level ' + repr(part) + ' with ' + repr(toward) + ' and ' if level else ''}"
                                   f"rotate {obj!r} to point {part!r} toward {toward!r} from this pose ({what}), "
                                   "nor without the level move nor after turning it about the vertical axis first; "
                                   "nothing moved. Carry it to another place nearer to the target first (goto_pose) "
                                   "and call orient again.")
            if best is not None:
                last_pos, last_q = best[1][-1]
                errors = dict(end_position_error_m=float(self.motion_native._ik_error(
                                  best[2][-1], self._hand_of(last_pos, last_q))),
                              end_angle_error_degrees=math.degrees(float(self.motion_native._ik_angle_error(
                                  best[2][-1], self.motion_native._normalize(np.asarray(last_q, dtype=float))))))
            else:
                errors = {}
            self.record({"kind": "orient_plan", "object": obj,
                         "spin_degrees": None if best is None else math.degrees(best[3]), **errors,
                         "plan_pass": plan_pass, "level_m": level, "rotation_degrees": math.degrees(angle) if n else 0.,
                         "rejected_spins": failures, "colliding_spins": hits, "feasible_spins": spins,
                         "turned_first_degrees": None if turn_first is None else math.degrees(turn_first[0]),
                         "level_scale": scale_used, "fallbacks": yaw_rows})
            if turn_first is not None and turn_first[1] is not None:
                self.motion_native.goto_path(turn_first[1], path=turn_first[2])
                if best is None:
                    self._settle("orient", turn_first[2][-1])
                self._check_held_following(obj)
            if best is not None:
                self.motion_native.goto_path(best[1], path=best[2])
                self._settle("orient", best[2][-1])
                self._check_held_following(obj)
        pivot, vector, _, angle = measured()
        error = math.degrees(angle)
        # u12z_v11d: same weld-sag rule as the in-grip check - for an object held by the assisted weld whose sag was
        # measured when it first hung free, the limit is ORIENT_TOLERANCE_DEGREES + that sag (degrees).
        # u12z_v11g: for such an object the check also passes when the axis of the pose the weld holds it at (hand
        # pose x the weld's attached pose: what the rotation controls) is within 2 degrees of the direction from
        # that pose's pivot to toward. The weld sag moves the pivot as well as turning the axis, so the measured
        # axis can be off by about twice the sag (e.g. sag 4.2 degrees, weld-pose axis 0.07 degrees off,
        # measured axis 8.7 degrees off). The sag itself is bounded by the in-grip check that runs right before.
        # Everything the v11f rule accepted is still accepted.
        grip = getattr(self, "_grip", None)
        welded = grip is not None and grip.get("object") == obj and grip.get("source") == "grasp_weld+sag"
        sag = float(grip["angle_limit"]) - GRIP_ANGLE_TOL_DEGREES if welded else 0.
        limit = self.ORIENT_TOLERANCE_DEGREES + sag
        weld_error = sag_now = pivot_shift = None
        if welded:
            model, data = self._sim()
            hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
            base = self.motion_native._env.base_link_idx
            r_b, t_b = data.xmat[base].reshape(3, 3).copy(), data.xpos[base].copy()
            r_h, t_h = data.xmat[hand_id].reshape(3, 3).copy(), data.xpos[hand_id].copy()
            r_now, p_now = data.xmat[grip["root"]].reshape(3, 3).copy(), data.xpos[grip["root"]].copy()
            r_pred, p_pred = r_h @ grip["orientation"], t_h + r_h @ grip["position"]
            sag_now = _angle_between(r_now, r_pred)

            def weld_point(name):          # a point of obj (robot-base frame) as the weld pose would carry it
                x = r_b @ point(name) + t_b
                return r_b.T @ (p_pred + r_pred @ r_now.T @ (x - p_now) - t_b)
            pivot_shift = float(np.linalg.norm(weld_point(part) - point(part)))
            w_vector = weld_point(part) - weld_point(origin)
            w_wanted = (np.array([0., 0., 1. if toward == "up" else -1.]) if toward in ("up", "down")
                        else aim(toward) - weld_point(part))
            if min(np.linalg.norm(w_vector), np.linalg.norm(w_wanted)) > 1e-8:
                weld_error = math.degrees(math.acos(float(np.clip(
                    (w_vector/np.linalg.norm(w_vector)) @ (w_wanted/np.linalg.norm(w_wanted)), -1., 1.))))
        passed = error <= limit or (weld_error is not None and weld_error <= self.ORIENT_TOLERANCE_DEGREES)
        self.record({"kind": "orient_final_check", "object": obj, "angle_error_degrees": error,
                     "limit_degrees": limit, "weld_sag_degrees": sag, "sag_now_degrees": sag_now,
                     "weld_pose_axis_error_degrees": weld_error, "weld_pose_pivot_shift_m": pivot_shift,
                     "passed": passed})
        if not passed:
            aim_at = aim(toward) if toward not in ("up", "down") else None
            hint = ""
            if aim_at is not None:
                along = float((aim_at-pivot) @ vector)
                miss = pivot+vector*along-aim_at    # where the axis passes the target, relative to the target
                hint = (f" At the target's distance the axis passes {np.round(miss, 3).tolist()} m (x, y, z) from "
                        f"{toward!r}; moving the gripper by {np.round(-miss, 3).tolist()} (goto_pose) would shift the axis onto it.")
            stated = (f"{limit:.1f} degrees: 2 degrees widened by the {sag:.1f} degree elastic sag of the grasp "
                      "attachment" if sag else f"{limit:.0f} degrees")
            if weld_error is not None:
                stated += f"; the axis of the attached pose is {weld_error:.1f} degrees off (limit 2 degrees)"
            raise RuntimeError(f"orient: after the rotation the {origin!r}->{part!r} axis is {error:.1f} degrees "
                               f"off the requested direction (limit {stated})." + hint)
        return {"angle_error_degrees": error}

    # ------------------------------------------------------------------ unheld object
    PUSH_TILT_DEGREES = 45.     # the gripper points along the push direction, tilted this far below horizontal

    PUSH_OVER_M = .05          # push travel height above the pushed object's box top (u12z_v11o)

    def push(self, obj, direction, distance):
        """One straight open-gripper stroke that pushes obj along an XY direction."""
        if self.held is not None:
            raise RuntimeError(f"Holding {self.held!r}; call open_gripper() before pushing")
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-9:
            raise ValueError("direction must be two finite robot-base XY components, not both zero")
        distance = _finite(distance, "distance", 0., .7)   # u12z_v11o fix_q: was 0.5
        unit = np.r_[direction/np.linalg.norm(direction), 0.]
        initial = self._center(obj).copy()
        low, high = self._bounds(obj)
        extent = float(np.dot(np.abs(unit), (high-low)/2))
        behind = (low+high)/2-unit*(extent+.025)
        behind[2] = low[2]+.25*(high[2]-low[2])
        # fingertips lead the stroke: approach axis along `unit`, pitched PUSH_TILT_DEGREES downward
        yaw = math.atan2(unit[1], unit[0])
        hand = axis_rotation([0., 0., 1.], yaw) @ axis_rotation([0., 1., 0.], math.radians(90.+self.PUSH_TILT_DEGREES))
        q = quaternion(hand)
        # u12z_v11o: travel to the start above the pushed object, so the arm never crosses it on the way
        here = self._tcp()[0]
        over = max(float(here[2]), float(high[2])+self.PUSH_OVER_M, float(behind[2])+.10)
        poses = [np.r_[here[:2], over], np.r_[behind[:2], over], behind, behind+unit*(distance+.025)]
        seed = self._arm_seed()
        for name, pose in zip(("straight above the gripper", "above the start", "the start", "the end"), poses):
            if not self.motion_native.fingertip_reachable(pose, q, seed):
                raise RuntimeError(f"push: {name} of the stroke {np.round(pose, 3).tolist()} is out of reach of the "
                                   "arm; nothing moved. Push in another direction or a shorter distance.")
        self.record({"kind": "push_stroke", "object": obj, "poses": [x.tolist() for x in poses],
                     "quaternion_wxyz": q.tolist()})
        self.api["open_gripper"]()
        for pose in poses:
            self.api["goto_pose"](pose, q)
        moved = self._center(obj)-initial
        return {"object_displacement_m": moved.tolist()}

    INSERT_FRONT_GAP_M = .06    # the object stops this far in front of the opening before entering
    INSERT_SIDE_GAP_M = .005    # minimum gap between the object and each cavity wall
    INSERT_TOLERANCE_M = .02    # insert raises when the object ends farther than this from the inside point

    def insert(self, obj, cavity):
        """Carry held obj in front of an upright cavity facing the robot, then straight into it."""
        self._require_held(obj)
        self._check_held_following(obj)
        lo, hi = self._bounds(cavity)
        a, b = self._bounds(obj)
        size, room = b-a, hi-lo
        if np.any(size+2*self.INSERT_SIDE_GAP_M >= room):
            raise RuntimeError(f"insert: {obj!r} (box {np.round(size, 3).tolist()} m) does not fit in {cavity!r} "
                               f"(box {np.round(room, 3).tolist()} m) with its current orientation")
        depth = int(np.argmin(room[:2]))                  # the cavity opens along its shorter horizontal axis
        centre = (lo+hi)/2
        inward = 1. if centre[depth] >= 0 else -1.        # the opening faces the robot base
        front = lo[depth] if inward > 0 else hi[depth]
        now = (a+b)/2
        retreat = None
        if inward*(front-now[depth]) <= size[depth]/2:
            # u12z_v11p robust: the object is not entirely in front of the opening (e.g. carried 2 mm past the front
            # plane above the cavity); first carry it straight back, at its height and orientation, to
            # INSERT_FRONT_GAP_M in front of the opening, then line up and enter as before.
            retreat = now.copy()
            retreat[depth] = front-inward*(size[depth]/2+self.INSERT_FRONT_GAP_M)
            self.record({"kind": "insert_retreat", "object": obj, "cavity": cavity, "from": now.tolist(),
                         "to": retreat.tolist()})
            self._translate(obj, retreat)
            a, b = self._bounds(obj)
            now = (a+b)/2
            if inward*(front-now[depth]) <= size[depth]/2:
                raise RuntimeError(f"insert: {obj!r} could not be carried back in front of the opening of {cavity!r} "
                                   f"(it ended at {np.round(now, 3).tolist()}); carry it in front of the opening "
                                   "first (goto_pose)")
        inside = centre.copy()
        inside[2] = lo[2]+size[2]/2+min(.025, (room[2]-size[2])/2)
        inside[depth] = front+inward*(size[depth]/2+self.INSERT_SIDE_GAP_M)
        outside = inside.copy()
        outside[depth] = front-inward*(size[depth]/2+self.INSERT_FRONT_GAP_M)
        aligned = outside.copy()
        aligned[depth] = now[depth]
        # line-up move: vertical part first when rising, last when descending
        corner = now.copy()
        if aligned[2] > now[2]:
            corner[2] = aligned[2]
        else:
            corner[:2] = aligned[:2]
        waypoints = [w for w in (corner, aligned, outside, inside)]
        self.record({"kind": "insert_waypoints", "object": obj, "cavity": cavity,
                     "waypoints": [w.tolist() for w in waypoints]})
        _, q_start = self.api["get_object_pose"](obj)
        if np.linalg.norm(corner-now) > .005 and np.linalg.norm(corner-aligned) > .005:
            self._translate(obj, corner)
        self._translate(obj, aligned)
        self._translate(obj, outside)
        error = self._translate(obj, inside)
        if error > self.INSERT_TOLERANCE_M:
            raise RuntimeError(f"insert: {obj!r} ended {error:.3f} m from the planned point inside {cavity!r} "
                               f"(limit {self.INSERT_TOLERANCE_M} m); it is not inside the cavity. insert() only "
                               "enters cavities whose opening faces the robot (an open oven or microwave); for a "
                               "slot or container that opens upward carry it above and lower it in with goto_pose")
        _, q_end = self.api["get_object_pose"](obj)
        self.record({"kind": "insert_result", "object": obj, "world_rotation_degrees": _angle_between(
            rotation(np.asarray(q_start)), rotation(np.asarray(q_end)))})
        self._check_held_following(obj)
        return {"inside_center_m": inside.tolist()}

    # ------------------------------------------------------------------ door (u12z_v11p)
    CLOSE_TOLERANCE_RAD = .17            # from the modelled closed pose: the Scene's "closed" and the door predicates
    CLOSE_PUSH_RADIUS = .7               # a door is pushed at this fraction of its width from the hinge
    CLOSE_START_GAP_M = .065             # the fingertips start this far outside the door's outer face (hand clear)
    CLOSE_END_GAP_M = .015               # and end this far outside its closed outer face: the hand (about 0.03 m
                                         # thick each side of the fingertips) presses it shut
    CLOSE_STEP_DEGREES = 4.              # sweep waypoints about the hinge
    CLOSE_PUSH_HEIGHTS = (.35, .5, .65)  # fingertip height on the door (fraction of its height), tried in order
    CLOSE_OVER_M = .09                   # travel height above the door's top (or, if needed, its owner's top)
    CLOSE_BACK_OUT_M = (.05, .12)        # the gripper first backs out this far beyond the owner's box when inside it

    def _base_frame(self):
        model, data = self._sim()
        base = self.motion_native._env.base_link_idx
        return data.xmat[base].reshape(3, 3).copy(), data.xpos[base].copy()

    def _corners_base(self, bodies):
        """Corners (robot-base frame) of the collision geometry boxes of the given bodies."""
        model, data = self._sim()
        br, bp = self._base_frame()
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        out = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) not in bodies or not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            centre, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
            world = data.geom_xpos[g] + (centre + signs * half) @ data.geom_xmat[g].reshape(3, 3).T
            out.append((world - bp) @ br)
        return np.vstack(out) if out else np.zeros((0, 3))

    def _door(self, part):
        """The hinge joint of the door named part (or of the one door of a named object), the bodies it moves and
        the bodies of its owner."""
        model, _ = self._sim()
        entity = self.api["get_observation"]()["contact_geometry"].get(part)
        if entity is None:
            raise KeyError(f"close: {part!r} is not an object or part of the scene")
        doors, other = set(), set()
        for g in entity["geom_ids"]:
            body = int(model.geom_bodyid[g])
            while body > 0:
                adr, num = int(model.body_jntadr[body]), int(model.body_jntnum[body])
                if 0 in [int(model.jnt_type[j]) for j in range(adr, adr+num)]:
                    break
                for j in range(adr, adr+num):
                    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                    piece = name.split("_1_", 1)[1] if "_1_" in name else name
                    if int(model.jnt_type[j]) == 3 and "door" in piece:
                        doors.add(j)
                    elif int(model.jnt_type[j]) in (2, 3):
                        other.add(j)
                body = int(model.body_parentid[body])
        if len(doors) != 1:
            what = (f"has {len(doors)} doors; name the one to close" if doors else
                    "is not a door (a drawer, lid, knob or button, or a fixed object)" if other else
                    "is not a door (it has no hinge that opens it)")
            raise RuntimeError(f"close: {part!r} {what}; close() closes doors that turn about a vertical hinge; "
                               "nothing moved.")
        j = doors.pop()
        top = int(model.jnt_bodyid[j])
        moved = {top}
        for b in range(top+1, model.nbody):
            if int(model.body_parentid[b]) in moved:
                moved.add(b)
        root = int(model.body_rootid[top])
        owner = {root} if root not in moved else set()
        for b in range(root+1, model.nbody):
            if (int(model.body_parentid[b]) in owner or int(model.body_parentid[b]) == root) and b not in moved:
                owner.add(b)
        return j, moved, owner

    def _plan_legs(self, start, legs, checker, ignore):
        """Plan legs [(name, [(fingertip, quat), ...], ignore_moved_part)] one after the other from joint
        configuration start, each within 1 cm / 3 degrees at every waypoint and free of new penetration of the
        robot into the scene (pairs with the moved part ignored where the leg pushes it). Nothing moves.
        Returns ([(name, poses, path)], None) or (None, reason)."""
        out, cfg = [], start
        for name, poses, pushing in legs:
            path, failure = self._plan_from(cfg, poses)
            if path is None:
                path, failure = self._plan_from(cfg, poses, robust=True)
            if path is None:
                return None, f"{name}: {_plan_miss(failure)}"
            for configuration in path:
                hits = sorted(p for p in checker.collisions(configuration) if not (pushing and set(p) & ignore))
                if hits:
                    others = sorted({n for p in hits for n in p if not n.startswith(("robot0_", "gripper0_"))})
                    return None, f"{name}: the arm would hit {', '.join(others) or 'itself'}"
            out.append((name, poses, path))
            cfg = path[-1]
        return out, None

    def close(self, part):
        """Close an open door that turns about a vertical hinge by pushing it shut with the closed gripper."""
        if self.held is not None:
            raise RuntimeError(f"close: holding {self.held!r}; open_gripper() (and leave it) first")
        model, data = self._sim()
        j, moved, owner = self._door(part)
        adr = int(model.jnt_qposadr[j])
        closed, now = float(model.qpos0[adr]), float(data.qpos[adr])
        if abs(now-closed) <= self.CLOSE_TOLERANCE_RAD / 4:
            self.record({"kind": "close_already_closed", "part": part, "remaining_degrees": math.degrees(abs(now-closed))})
            return {"remaining_degrees": math.degrees(abs(now-closed))}
        br, bp = self._base_frame()
        axis = br.T @ data.xaxis[j]
        if abs(axis[2]) < .9:
            raise RuntimeError(f"close: {part!r} turns about a horizontal hinge; close() closes doors that turn about "
                               "a vertical hinge; nothing moved.")
        pts = self._corners_base(moved)
        owner_pts = self._corners_base(owner)
        if not len(pts):
            raise RuntimeError(f"close: {part!r} has no collision geometry to push; nothing moved.")
        zlo, zhi = float(pts[:, 2].min()), float(pts[:, 2].max())

        def grip(across):
            """Fingertip quaternion: pointing down, fingers across the horizontal direction `across`."""
            y = np.r_[across[:2], 0.] / np.linalg.norm(across[:2])
            z = np.array([0., 0., -1.])
            return quaternion(np.column_stack([np.cross(y, z), y, z]))

        anchor = (br.T @ (data.xanchor[j] - bp))[:2]
        turn = (closed-now) * float(np.sign(axis[2]))         # rotation about +z that closes it
        s = 1. if turn > 0 else -1.
        v = pts[:, :2] - anchor
        u = v.mean(axis=0) / np.linalg.norm(v.mean(axis=0))
        n = np.array([-u[1], u[0]])
        width = float((v @ u).max())
        face = float((-s * (v @ n)).max())                    # the outer face: it trails while the door closes
        r = self.CLOSE_PUSH_RADIUS * width
        phi0 = math.atan2(u[1], u[0])
        # the gripper starts behind the outer face and sweeps with the door until it is shut
        start = phi0 - s * math.atan2(face+self.CLOSE_START_GAP_M, r)
        end = phi0 + turn - s * math.atan2(face+self.CLOSE_END_GAP_M, r)
        steps = max(2, int(math.ceil(abs(end-start) / math.radians(self.CLOSE_STEP_DEGREES))))
        angles = np.linspace(start, end, steps+1)
        radial = lambda a: np.array([math.cos(a), math.sin(a)])
        here_y = rotation(self._tcp()[1])[:, 1]
        sign = 1. if float(np.dot(radial(start), here_y[:2])) >= 0 else -1.
        orientations = {"fingers along the door": lambda a: grip(sign * radial(a)),
                        "fingers along the door, turned": lambda a: grip(-sign * radial(a)),
                        "fixed at the start": lambda a: grip(sign * radial(start)),
                        "fixed at the end": lambda a: grip(sign * radial(end))}

        tcp_p, tcp_q = self._tcp()
        tops = [max(float(tcp_p[2]), zhi+self.CLOSE_OVER_M)]
        if len(owner_pts) and float(owner_pts[:, 2].max())+self.CLOSE_OVER_M > tops[0]:
            tops.append(max(float(tcp_p[2]), float(owner_pts[:, 2].max())+self.CLOSE_OVER_M))
        # back out of the owner (e.g. out of an oven's cavity after insert) toward the robot base first
        exits = [None]
        if len(owner_pts):
            lo, hi = owner_pts.min(axis=0), owner_pts.max(axis=0)
            if np.all(tcp_p[:2] > lo[:2]) and np.all(tcp_p[:2] < hi[:2]) and tcp_p[2] < hi[2]:
                toward = -tcp_p[:2] / max(np.linalg.norm(tcp_p[:2]), 1e-9)
                leave = min(((lo[k] if toward[k] < 0 else hi[k]) - tcp_p[k]) / toward[k]
                            for k in range(2) if abs(toward[k]) > 1e-9)
                exits = [np.r_[tcp_p[:2] + toward * (leave+m), tcp_p[2]] for m in self.CLOSE_BACK_OUT_M]
        checker = SceneCollisions(self)
        ignore = {checker.names[b] for b in moved}
        start_cfg = self._arm_seed()
        reasons, chosen = [], None
        for exit_p in exits:
            for top in tops:
                for fraction in self.CLOSE_PUSH_HEIGHTS:
                    z = zlo + fraction * (zhi-zlo)
                    for label, orient_at in orientations.items():
                        sweep = [(np.r_[anchor + r * radial(a), z], orient_at(a)) for a in angles]
                        (first_p, first_q), (last_p, last_q) = sweep[0], sweep[-1]
                        here = tcp_p if exit_p is None else exit_p
                        legs = ([] if exit_p is None else [("backing out", [(exit_p, tcp_q)], False)]) + [
                            ("rising", [(np.r_[here[:2], top], tcp_q)], False),
                            ("travelling over", [(np.r_[first_p[:2], top], first_q)], False),
                            ("going down", [(first_p, first_q)], False),
                            ("pushing", sweep[1:], True),
                            ("rising after", [(np.r_[last_p[:2], max(top, last_p[2]+.1)], last_q)], True)]
                        planned, why = self._plan_legs(start_cfg, legs, checker, ignore)
                        if planned is None:
                            reasons.append(f"push height {z:.2f} m, travel {top:.2f} m, {label}: {why}")
                            continue
                        chosen = dict(legs=planned, z=z, top=top, orientation=label, exit=exit_p)
                        break
                    if chosen:
                        break
                if chosen:
                    break
            if chosen:
                break
        self.record({"kind": "close_plan", "part": part, "joint": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j),
                     "open_degrees": math.degrees(abs(now-closed)), "rejections": reasons[:12],
                     "chosen": None if chosen is None else {
                         "push_height_m": chosen["z"], "travel_height_m": chosen["top"],
                         "orientation": chosen["orientation"],
                         "backed_out_to": None if chosen["exit"] is None else chosen["exit"].tolist(),
                         "waypoints": {name: len(path) for name, _, path in chosen["legs"]}}})
        if chosen is None:
            raise RuntimeError(f"close: no reachable collision-free way to push {part!r} shut was found ("
                               + "; ".join(reasons[:3]) + "); nothing moved.")
        native = self.motion_native
        for name, poses, path in chosen["legs"]:
            if name == "travelling over":
                self.api["close_gripper"]()             # fingers together, away from everything
            native.goto_path(poses, path=path)
        remaining = math.degrees(abs(float(self._sim()[1].qpos[adr]) - closed))
        self.record({"kind": "close_result", "part": part, "remaining_degrees": remaining})
        if remaining > math.degrees(self.CLOSE_TOLERANCE_RAD):
            raise RuntimeError(f"close: {part!r} is still {remaining:.0f} degrees open after the push (closed within "
                               f"{math.degrees(self.CLOSE_TOLERANCE_RAD):.0f}); something held it back.")
        return {"remaining_degrees": remaining}
