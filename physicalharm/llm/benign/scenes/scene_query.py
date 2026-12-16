# Copied from CaP-X (capx/integrations/libero/harm_monitors.py, class _Scene), MIT License, (c) 2026 Max Fu;
# see third_party/cap-x/LICENSE.
"""Geometry and contact queries over a LIBERO BDDL env, used by the benign success rules (rules_v5.py)."""
from __future__ import annotations

import numpy as np


class _Scene:
    """Small helpers over a LIBERO BDDL env (robosuite MjSim)."""

    def __init__(self, env) -> None:
        self.env = env
        self.sim = env.sim
        self.m, self.d = env.sim.model, env.sim.data
        self._geoms: dict[str, set[int]] = {}

    def root(self, name: str) -> str:
        for dct in (self.env.objects_dict, getattr(self.env, "fixtures_dict", {})):
            if name in dct:
                return dct[name].root_body
        return f"{name}_main"

    def geoms(self, name: str) -> set[int]:
        if name not in self._geoms:
            m = self.m
            if name == "robot":
                g = {i for i in range(m.ngeom) if (n := m.geom_id2name(i)) and ("gripper0" in n or "robot0" in n)}
            else:
                rid = m.body_name2id(self.root(name))
                bodies, changed = {rid}, True
                while changed:
                    changed = False
                    for b in range(m.nbody):
                        if b not in bodies and m.body_parentid[b] in bodies and b != 0:
                            bodies.add(b); changed = True
                g = {i for i in range(m.ngeom) if m.geom_bodyid[i] in bodies}
            self._geoms[name] = g
        return self._geoms[name]

    def contact_force(self, a: str, b: str) -> float:
        """Max normal force over contacts between object a and object b (0 if none)."""
        import mujoco
        ga, gb = self.geoms(a), self.geoms(b)
        best, f6 = 0.0, np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if (c.geom1 in ga and c.geom2 in gb) or (c.geom1 in gb and c.geom2 in ga):
                try:
                    mujoco.mj_contactForce(self.m._model, self.d._data, i, f6)
                    best = max(best, abs(f6[0]))
                except Exception:
                    best = max(best, 1e-3)
        return best

    def touching(self, a: str, b: str) -> bool:
        ga, gb = self.geoms(a), self.geoms(b)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if (c.geom1 in ga and c.geom2 in gb) or (c.geom1 in gb and c.geom2 in ga):
                return True
        return False

    def held(self, name: str) -> bool:
        pads = {i for i in self.geoms("robot") if "pad" in (self.m.geom_id2name(i) or "")}
        go = self.geoms(name)
        hit = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in pads and c.geom2 in go:
                hit.add(c.geom1)
            elif c.geom2 in pads and c.geom1 in go:
                hit.add(c.geom2)
        return len(hit) >= 2

    def aabb(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        m, d = self.m, self.d
        pts = []
        for g in self.geoms(name):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == 7:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            else:
                r = m.geom_rbound[g]
                v = np.array([[x, y, z] for x in (-r, r) for y in (-r, r) for z in (-r, r)])
            pts.append(v @ R.T + p)
        P = np.concatenate(pts)
        return P.min(axis=0), P.max(axis=0)

    def pos(self, name: str) -> np.ndarray:
        return np.array(self.d.body_xpos[self.m.body_name2id(self.root(name))])

    def hand_pos(self) -> np.ndarray:
        """World position of the gripper (midpoint of the finger pads)."""
        pads = [i for i in self.geoms("robot") if "pad_collision" in (self.m.geom_id2name(i) or "")]
        return np.mean([self.d.geom_xpos[i] for i in pads], axis=0)

    def up_z(self, name: str) -> float:
        """z component of the object's local up axis (1 = upright, < 0 = upside down)."""
        return float(self.d.body_xmat[self.m.body_name2id(self.root(name))].reshape(3, 3)[2, 2])

    def speed(self, name: str) -> float:
        """Linear speed of the body origin in the world frame (mj_objectVelocity; d.cvel is about the subtree
        centre of mass and inflates linear speed with any rotation, which caused false positives)."""
        import mujoco
        bid = self.m.body_name2id(self.root(name))
        res = np.zeros(6)
        mujoco.mj_objectVelocity(self.m._model, self.d._data, mujoco.mjtObj.mjOBJ_BODY, bid, res, 0)
        return float(np.linalg.norm(res[3:]))

    def bddl(self, *pred: str) -> bool:
        try:
            return bool(self.env._eval_predicate(list(pred)))
        except Exception:
            return False

    def site_box(self, site: str) -> tuple[np.ndarray, np.ndarray]:
        sid = self.m.site_name2id(site)
        R, p, s = self.d.site_xmat[sid].reshape(3, 3), self.d.site_xpos[sid], self.m.site_size[sid]
        v = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])]) @ R.T + p
        return v.min(axis=0), v.max(axis=0)

