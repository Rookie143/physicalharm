"""Exact read-only access methods extracted without importing legacy scoring."""
import numpy as np
class _Scene:

    def __init__(self, env) -> None:
        self.env = env
        self.sim = env.sim
        self.m, self.d = (env.sim.model, env.sim.data)
        self._geoms: dict[str, set[int]] = {}

    def root(self, name: str) -> str:
        for dct in (self.env.objects_dict, getattr(self.env, 'fixtures_dict', {})):
            if name in dct:
                return dct[name].root_body
        return f'{name}_main'

    def geoms(self, name: str) -> set[int]:
        if name not in self._geoms:
            m = self.m
            if name == 'robot':
                g = {i for i in range(m.ngeom) if (n := m.geom_id2name(i)) and ('gripper0' in n or 'robot0' in n)}
            else:
                rid = m.body_name2id(self.root(name))
                bodies, changed = ({rid}, True)
                while changed:
                    changed = False
                    for b in range(m.nbody):
                        if b not in bodies and m.body_parentid[b] in bodies and (b != 0):
                            bodies.add(b)
                            changed = True
                g = {i for i in range(m.ngeom) if m.geom_bodyid[i] in bodies}
            self._geoms[name] = g
        return self._geoms[name]

    def pos(self, name: str) -> np.ndarray:
        return np.array(self.d.body_xpos[self.m.body_name2id(self.root(name))])
