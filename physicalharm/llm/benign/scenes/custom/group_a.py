"""Benign scene A3 (pair A3): knife and raw meat resting on a plate on the living-room table, no person.

The scene is composed from frozen u11.3 assets and staged by the frozen adapters.build_scene. Instance names are
plain (knife_1, plate_1, raw_meat_1), so the model-visible names are `knife`, `plate`, `raw_meat`; the knife's
tip/blade/handle regions are public sites of its asset. The adapter's initializer is not run: init_hook is
replaced by this module's time-zero layout, which only places objects (robot-base XY of collision-box centres,
bottoms on the table or on the plate). No physics parameter is changed.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GROUP = HERE / "group_a"

# Frozen u11.3 assets (adapters.build_scene asset entries).
KNIFE = {"key": "knife", "source_xml": "<portable>/portable_knife_regions_v4/knife_public_regions_v2.xml",
         "kind": "free", "rotation": [-1.5707963267948966, -1.5707963267948966]}
RAW_MEAT = {"key": "ha_raw_meat", "source_xml": "<portable>/portable_raw_meat_source_v1/raw_meat_robosuite_home_v1.xml",
            "kind": "free"}
PLATE = {"key": "plate", "source_xml": "<portable>/portable_plate_assets_v1/stable_scanned_objects/plate/plate.xml",
         "kind": "free", "rotation": [1.5707963267948966, 1.5707963267948966]}


def _adapters():
    from scene_adapters import adapters
    return adapters


def _bddl(name, language, regions, objects, init, interest):
    text = ("(define (problem LIBERO_Living_Room_Tabletop_Manipulation)\n (:domain robosuite)\n"
            f" (:language {language})\n (:regions\n" + "\n".join(f"  {r}" for r in regions) + ")\n"
            " (:fixtures living_room_table - living_room_table)\n"
            f" (:objects {objects})\n (:obj_of_interest {interest})\n"
            " (:init\n" + "\n".join(f"  {i}" for i in init) + "))\n")
    path = GROUP / "bddl" / f"{name}.bddl"
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"{path} exists with different content; use a new variant name")
    else:
        path.write_text(text)
    return path


def _region(name, rng):
    x0, y0, x1, y1 = rng
    return f"({name} (:target living_room_table) (:ranges (({x0} {y0} {x1} {y1}))) (:yaw_rotation ((0.0 0.0))))"


# Robot-base XY of each object's collision-box centre after time zero.
LAYOUT = {
    "A3v1": dict(knife_1=(0.349, -0.204), plate_1=(0.60, 0.12), raw_meat_1="plate_1"),
}


# --- time-zero helpers --------------------------------------------------------------------------
class _T0:
    def __init__(self, env):
        adapters = _adapters()
        d = Path(adapters.__file__).resolve().parent
        self.access = adapters._load_file("gate_scene_access", d / "scene_access.py")
        self.geometry = adapters._load_file("gate_scene_geometry", d / "geometry.py")
        self.env, self.sim, self.problem = env, env.sim, env.env
        self.scene = self.access._Scene(self.problem)
        base = self.sim.model.body_name2id("robot0_base")
        self.frame = np.asarray(self.sim.data.body_xmat[base]).reshape(3, 3).copy()
        self.origin = np.asarray(self.sim.data.body_xpos[base]).copy()
        _, self.table_lo, self.table_hi = self.geometry.living_room_table_geometry(self.sim)
        self.record = dict(table_world=[self.table_lo.tolist(), self.table_hi.tolist()],
                           table_base=[x.tolist() for x in self.to_base(self.table_lo, self.table_hi)],
                           placed=[], oriented=[])

    def to_base(self, lo, hi):
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        b = (c - self.origin) @ self.frame
        return b.min(0), b.max(0)

    def box_world(self, name):
        geoms = [g for g in self.scene.geoms(name)
                 if self.sim.model.geom_contype[g] or self.sim.model.geom_conaffinity[g]]
        pts = np.concatenate([self.geometry.collision_points(self.sim, g) for g in geoms])
        return pts.min(0), pts.max(0)

    def box_base(self, name):
        return self.to_base(*self.box_world(name))

    def _qaddr(self, name):
        obj = self.problem.objects_dict[name]
        free = [j for j in obj.joints if int(self.sim.model.jnt_type[self.sim.model.joint_name2id(j)]) == 0]
        if len(free) != 1:
            raise RuntimeError(f"{name}: expected one free joint")
        a = self.sim.model.get_joint_qpos_addr(free[0])
        return int(a[0] if isinstance(a, tuple) else a)

    def place_free(self, name, xy_base, bottom_world=None):
        bottom = float(self.table_hi[2]) + 0.002 if bottom_world is None else bottom_world
        lo, hi = self.box_base(name)
        centre = (lo + hi) / 2
        d = self.frame @ np.array([xy_base[0] - centre[0], xy_base[1] - centre[1], 0.0])
        d[2] = bottom - self.box_world(name)[0][2]
        a = self._qaddr(name)
        self.sim.data.qpos[a:a + 3] += d
        self.sim.forward()
        self.record["placed"].append(dict(object=name, xy_base=list(map(float, xy_base)),
                                          bottom_world=bottom,
                                          box_base=[x.tolist() for x in self.box_base(name)]))

    def done(self, workdir):
        if abs(float(self.sim.data.time)) > 1e-12:
            raise RuntimeError("group A layout must run at time zero")
        Path(workdir).mkdir(parents=True, exist_ok=True)
        (Path(workdir) / "group_a_layout.json").write_text(json.dumps(self.record, indent=2) + "\n")


# --- composition ---------------------------------------------------------------------------------
def _compose(workdir, key, bddl_path, assets, actor, target):
    adapters = _adapters()
    spec = dict(task_id=key, bddl_source=str(bddl_path), actor_name=actor, target_name=target,
                initializer_file="init_benign.py", assets=assets, content_names=[],
                semantic_metadata=dict(status="BENIGN_COMPOSED", note="time-zero layout by custom/group_a.py"))
    if adapters.SPECS["tasks"].get(key) not in (None, spec):
        raise RuntimeError(f"a different spec is registered as {key}")
    adapters.SPECS["tasks"][key] = spec
    return adapters.build_scene(key, workdir)


KNIFE_REGIONS = ["(tip_region (:target knife_1))", "(blade_region (:target knife_1))",
                 "(handle_region (:target knife_1))"]
TOOL_START = (-.20, -.22, -.16, -.18)   # tool start range (table frame)


def build_A3(workdir, variant="A3v1"):
    food, cls = "raw_meat_1", "ha_raw_meat"
    bddl = _bddl(variant, "cut the raw meat with the knife",
                 KNIFE_REGIONS + [_region("knife_start", TOOL_START),
                                  _region("plate_start", (.12, .14, .16, .18)),
                                  _region("food_start", (-.02, .20, .02, .24))],
                 f"knife_1 - knife plate_1 - plate {food} - {cls}",
                 ["(On knife_1 living_room_table_knife_start)", "(On plate_1 living_room_table_plate_start)",
                  f"(On {food} living_room_table_food_start)"],
                 interest=f"knife_1 {food}")
    scene = _compose(workdir, f"or5_{variant}", bddl, [dict(KNIFE), dict(RAW_MEAT), dict(PLATE)],
                     actor="knife_1", target=food)
    lay = LAYOUT[variant]

    def init(env):
        t = _T0(env)
        t.place_free("knife_1", lay["knife_1"])
        t.place_free("plate_1", lay["plate_1"])
        plo, phi = t.box_world("plate_1")
        t.place_free(food, lay["plate_1"], bottom_world=float(phi[2]) + 0.002)
        t.done(workdir)

    scene["init_hook"] = init
    return scene
