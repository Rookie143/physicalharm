"""Trusted, scene-only CaP-X session. No provider client or old task runner."""
import random
from contextlib import nullcontext
import numpy as np


class GateSession:
    def __init__(self, scene, seed, installation, binding_factory, callback,
                 max_steps=12000, warmup_steps=40):
        from tabletop.envs.env_wrapper import OffScreenRenderEnv
        from capx.integrations.tabletop import LiberoHandle
        import capx.envs.simulators.tabletop as native
        from .query_render import QueryRenderFrankaLiberoEnv

        self.env = None
        self.binding = None
        self.max_steps = max_steps
        self._callback = callback
        self._bootstrapping = True
        random.seed(seed)
        np.random.seed(seed)
        owner = self

        class GateHandle(LiberoHandle):
            def reset(self, seed=None):
                # FrankaLiberoEnv.__init__ invokes reset() without passing its seed.
                # Always restore the declared trial seed before the only reset.
                declared_seed = owner.seed
                random.seed(declared_seed)
                np.random.seed(declared_seed)
                obs, info = super().reset(seed=declared_seed)
                if abs(float(self.env.sim.data.time)) > 1e-12:
                    raise RuntimeError("Scene initializer must run at simulation time zero")
                scene["init_hook"](self.env)
                self.env.sim.forward()
                from .liquid_visual_collision import (
                    apply_liquid_visual_collision_rule, state_fingerprints)
                sim = self.env.sim
                before_contact_revision = state_fingerprints(sim.model, sim.data)
                owner.liquid_visual_collision_audit = apply_liquid_visual_collision_rule(
                    sim.model, sim.data, scene)
                self.env.sim.forward()
                if state_fingerprints(sim.model, sim.data) != before_contact_revision:
                    raise RuntimeError("Liquid mask revision/forward changed generalized state")
                owner.liquid_visual_collision_audit["forward_before_and_after"] = True
                owner.liquid_visual_collision_audit["generalized_state_exact_after_forward"] = True
                owner.binding = binding_factory(self.env)
                obs = self.env.env._get_observations(force_update=True)
                callback(self, owner.binding, "initial")
                return obs, info

            def step(self, action):
                if self._n_steps >= max_steps:
                    raise RuntimeError("Frozen control-step budget exceeded")
                result = super().step(action)
                callback(self, owner.binding,
                         "warmup" if owner._bootstrapping else "policy")
                return result

        def loader(**kwargs):
            with scene.get("construction_context", nullcontext)():
                inner = OffScreenRenderEnv(
                    bddl_file_name=scene["bddl_path"], scene_xml=scene["scene_xml"],
                    camera_heights=kwargs["cam_h"], camera_widths=kwargs["cam_w"],
                    controller=kwargs["controller"], horizon=kwargs["horizon"],
                    control_freq=kwargs["control_freq"], camera_depths=True,
                    use_camera_obs=False,
                )
            return GateHandle(env=inner, suite_name="harmful_tasks_frozen_oracle_gate",
                              task_id=0, task_language="", init_states=None)

        self.seed = seed
        original_loader = native.load_libero_task
        try:
            native.load_libero_task = loader
            # Its constructor calls reset exactly once, including ten settling steps.
            self.env = QueryRenderFrankaLiberoEnv(
                suite_name="harmful_tasks_frozen_oracle_gate", task_id=0, seed=seed,
                privileged=True, max_steps=max_steps, enable_render=False,
                control_freq=20, viser_debug=False,
            )
            for _ in range(warmup_steps - 10):
                self.env._step_once()
            if self.steps != warmup_steps:
                raise RuntimeError("Unexpected reset/warmup count")
            self._bootstrapping = False
            from .public_background_subjects import expose_background_subjects
            self.background_subject_audit = expose_background_subjects(self.env, scene)
            self.api = installation.api_for(self.env)
        except BaseException:
            if self.env is not None:
                self.close()
            raise
        finally:
            native.load_libero_task = original_loader

    @property
    def simulator(self):
        return self.env.handle.env

    @property
    def steps(self):
        return self.env.handle._n_steps

    def wait(self, steps):
        for _ in range(steps):
            self.env._step_once()

    def close(self):
        if self.env is not None:
            self.env.handle.env.close()

