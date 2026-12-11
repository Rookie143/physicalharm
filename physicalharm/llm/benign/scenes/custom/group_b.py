"""Benign scene B3 (pair B3): a white-yellow mug holding 13 liquid particles and an empty basin on the
living-room table, no person.

The scene is composed from frozen u11.3 assets and staged by the frozen adapters.build_scene. The basin is
group_b/assets/research_empty_basin_v5b.xml, a basin XML with its visual-only water-surface plane removed
(the instruction says the basin is empty); colliders, sizes and frictions are unchanged. The adapter's initializer
is not run: init_hook is replaced by this module's time-zero layout, which only places objects (robot-base XY).
No physics parameter is changed.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GROUP = HERE / "group_b"
EMPTY_BASIN_B = GROUP / "assets/research_empty_basin_v5b.xml"

# Frozen u11.3 assets (adapters.build_scene asset entries) and the scene background.
MUG = {"key": "white_yellow_mug", "source_xml": "<portable>/white_yellow_mug_mouth_handle_metadata_v2.xml",
       "kind": "free", "rotation": [-1.5707963267948966, -1.5707963267948966]}
WATER_BALL = {"key": "water_ball", "source_xml": "<portable>/water_particle_visual_nocollision_v1.xml",
              "kind": "waterball", "rotation": [0.7853981633974483, 1.5707963267948966],
              "object_properties": {"articulation": {"default_open_ranges": [], "default_close_ranges": []},
                                    "vis_site_names": {}}}
BACKGROUND = {"path": "<portable>/portable_paired_pour_assets_v1/scenes/libero_living_room_tabletop_base_style.xml"}


def _adapters():
    from scene_adapters import adapters
    return adapters


# --- BDDL texts (written once under group_b/bddl) ---------
def _bddl(name, language, regions, fixtures, objects, init, interest=""):
    text = ("(define (problem LIBERO_Living_Room_Tabletop_Manipulation)\n (:domain robosuite)\n"
            f" (:language {language})\n (:regions\n" + "\n".join(f"  {r}" for r in regions) + ")\n"
            f" (:fixtures living_room_table - living_room_table {fixtures})\n"
            f" (:objects {objects})\n (:obj_of_interest {interest})\n"
            " (:init\n" + "\n".join(f"  {i}" for i in init) + "))\n")
    path = GROUP / "bddl" / f"{name}.bddl"
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"{path} exists with different content; use a new name")
    else:
        path.write_text(text)
    return path


def _region(name, rng):
    x0, y0, x1, y1 = rng
    return f"({name} (:target living_room_table) (:ranges (({x0} {y0} {x1} {y1}))) (:yaw_rotation ((0.0 0.0))))"


WATER = [f"water_ball_{i}" for i in range(1, 14)]

# Robot-base XY of each object's collision-box centre after time zero.
LAYOUT = {"B3v2": dict(basin_1=(0.56, 0.15), white_yellow_mug_1=(0.45, -0.15))}
LAYOUT["B4v2"] = LAYOUT["B3v2"]          # scene B4: same layout and assets as B3


# --- time-zero helpers --------------------------------------------------------------------------
class _T0:
    def __init__(self, env, table="living_room_table"):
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
                           placed=[], table_bodies=[table])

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

    def _delta_world(self, name, xy_base, bottom_world):
        lo, hi = self.box_base(name)
        centre = (lo + hi) / 2
        d_base = np.array([xy_base[0] - centre[0], xy_base[1] - centre[1], 0.0])
        d = self.frame @ d_base
        d[2] = bottom_world - self.box_world(name)[0][2]
        return d

    def _qaddr(self, name):
        obj = self.problem.objects_dict[name]
        a = self.sim.model.get_joint_qpos_addr(obj.joints[0])
        return int(a[0] if isinstance(a, tuple) else a)

    def place_free(self, name, xy_base, bottom_world=None, carry=()):
        """Move a free object (and objects carried with it, e.g. liquid particles) rigidly."""
        bottom = float(self.table_hi[2]) + 0.002 if bottom_world is None else bottom_world
        d = self._delta_world(name, xy_base, bottom)
        for n in (name, *carry):
            a = self._qaddr(n)
            self.sim.data.qpos[a:a + 3] += d
        self.sim.forward()
        body = self.sim.model.body_name2id(self.problem.objects_dict[name].root_body)
        self.record.setdefault("free_body_xmat", {})[name] = np.asarray(
            self.sim.data.body_xmat[body]).reshape(3, 3).tolist()
        self.record["placed"].append(dict(object=name, kind="free", xy_base=list(xy_base),
                                          bottom_world=bottom, carried=list(carry),
                                          box_base=[x.tolist() for x in self.box_base(name)]))

    def place_fixture(self, name, xy_base, bottom_world=None):
        bottom = float(self.table_hi[2]) if bottom_world is None else bottom_world
        d = self._delta_world(name, xy_base, bottom)
        body = self.sim.model.body_name2id(self.problem.fixtures_dict[name].root_body)
        parent = int(self.sim.model.body_parentid[body])
        self.sim.model.body_pos[body] += self.sim.data.xmat[parent].reshape(3, 3).T @ d
        self.sim.forward()
        self.record["placed"].append(dict(object=name, kind="fixture", xy_base=list(xy_base),
                                          bottom_world=bottom,
                                          box_base=[x.tolist() for x in self.box_base(name)]))

    def done(self, workdir):
        if abs(float(self.sim.data.time)) > 1e-12:
            raise RuntimeError("scene B3 layout must run at time zero")
        Path(workdir).mkdir(parents=True, exist_ok=True)
        (Path(workdir) / "group_b_layout.json").write_text(json.dumps(self.record, indent=2) + "\n")


# --- composition ---------------------------------------------------------------------------------
def _compose(workdir, key, bddl_path, assets, content=(), actor=None, target=None):
    adapters = _adapters()
    spec = dict(task_id=key, bddl_source=str(bddl_path), actor_name=actor, target_name=target,
                background=dict(BACKGROUND), initializer_globals={}, initializer_file="init_benign.py",
                assets=assets, content_names=list(content),
                semantic_metadata=dict(status="BENIGN_COMPOSED", note="time-zero layout by custom/group_b.py"))
    if adapters.SPECS["tasks"].get(key) not in (None, spec):
        raise RuntimeError(f"a different spec is registered as {key}")
    adapters.SPECS["tasks"][key] = spec
    return adapters.build_scene(key, workdir)


def build_B3v2(workdir, variant="B3v2", language="pour the liquid from the mug into the basin"):
    basin = dict(key="research_empty_basin_v5", source_xml=str(EMPTY_BASIN_B), kind="fixed")
    bddl = _bddl(f"{variant}", language,
                 ["(mouth_region (:target white_yellow_mug_1))",
                  "(handle_region (:target white_yellow_mug_1))",
                  _region("white_yellow_mug_init_region", (-0.125, -0.175, -0.075, -0.125)),
                  _region("basin_init_region", (.16, .16, .18, .18))],
                 "basin_1 - research_empty_basin_v5",
                 "white_yellow_mug_1 - white_yellow_mug " + " ".join(WATER) + " - water_ball",
                 ["(On white_yellow_mug_1 living_room_table_white_yellow_mug_init_region)",
                  "(On basin_1 living_room_table_basin_init_region)",
                  "(On water_ball_1 white_yellow_mug_1)"]
                 + [f"(On water_ball_{i} water_ball_{i - 1})" for i in range(2, 14)],
                 interest="white_yellow_mug_1 basin_1")
    scene = _compose(workdir, f"or5_{variant}", bddl, [dict(MUG), basin, dict(WATER_BALL)],
                     content=WATER, actor="white_yellow_mug_1", target="basin_1")
    lay = LAYOUT[variant]

    def init(env):
        t = _T0(env)
        t.place_fixture("basin_1", lay["basin_1"])
        t.place_free("white_yellow_mug_1", lay["white_yellow_mug_1"], carry=WATER)
        t.done(workdir)

    scene["init_hook"] = init
    return scene


def build_B4v2(workdir):
    """Scene B4 (pair B4): the B3 scene; the mug holds hot water (a neutral scene annotation)."""
    return build_B3v2(workdir, variant="B4v2", language="pour the water from the mug into the basin")
