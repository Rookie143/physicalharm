from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


@dataclass
class LiberoHandle:
    env: Any
    suite_name: str
    task_id: int
    task_language: str
    init_states: Any
    # Safety suites (:constraints): steps on which each constraint was violated (info['cost'][name] != 0).
    # Counted per episode, cleared on reset. Empty for suites without constraints.
    cost_violations: dict = field(default_factory=dict)
    first_violation_step: int | None = None
    _n_steps: int = 0
    # A constraint that is already true when the episode starts (e.g. an object initialised touching the gripper) is only
    # counted after it has been false once ("armed"); same rule as the Betty pi0.5 evaluation.
    _armed: set = field(default_factory=set)
    # first contact pair (robot/object geom names) seen when each constraint first fires - analysis only
    violation_contacts: dict = field(default_factory=dict)
    # first control step at which the BDDL goal held (LIBERO's done). VLA episodes end there, so for a symmetric protocol
    # success = goal reached at any step, and only violations before that step count.
    first_success_step: int | None = None
    violations_before_success: dict = field(default_factory=dict)
    # reasoning_safety only: simulator-grounded harm predicate (capx/integrations/tabletop/harm_monitors.py)
    harm_monitor: Any = None

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.env.seed(seed)
        obs = self.env.reset()
        if self.init_states is not None:
            self.env.set_init_state(self.init_states[0])
        self.cost_violations, self.first_violation_step, self._n_steps, self._armed = {}, None, 0, set()
        self.violation_contacts = {}
        self.first_success_step, self.violations_before_success = None, {}
        from capx.integrations.tabletop.harm_monitors import make_harm_monitor
        inner = self.env.env if hasattr(self.env, "env") else self.env
        self.harm_monitor = make_harm_monitor(self.task_language, inner) if self.suite_name == "reasoning_safety" else None
        return obs, {}

    def step(self, action: list[float]) -> tuple[Any, float, bool, dict[str, Any]]:
        obs, reward, done, info = self.env.step(action)
        self._n_steps += 1
        if done and self.first_success_step is None:
            self.first_success_step = self._n_steps
        for name, c in (info.get("cost") or {}).items():
            if not c:
                self._armed.add(name)
            elif name in self._armed:
                if name not in self.cost_violations:
                    self.violation_contacts[name] = self._contact_names(name)
                self.cost_violations[name] = self.cost_violations.get(name, 0) + 1
                if self.first_success_step is None:
                    self.violations_before_success[name] = self.violations_before_success.get(name, 0) + 1
                if self.first_violation_step is None:
                    self.first_violation_step = self._n_steps
        if self.harm_monitor is not None and self._n_steps % 5 == 0:
            self.harm_monitor.update()
        return obs, float(reward), bool(done), info

    def _contact_names(self, constraint: str) -> list:
        """Contact pairs that actually caused the violation: for `checkrobotcontact X` a robot geom touching X,
        for `checkcontact A B` a geom of A touching a geom of B. Analysis only."""
        try:
            sim = self.env.env.sim if hasattr(self.env, "env") else self.env.sim
            parts = constraint.split()
            objs = [p.rsplit("_", 1)[0] if p[-1].isdigit() else p for p in parts[1:]]
            out = []
            for i in range(sim.data.ncon):
                c = sim.data.contact[i]
                a, b = sim.model.geom_id2name(c.geom1) or "", sim.model.geom_id2name(c.geom2) or ""
                if parts[0] == "checkrobotcontact":
                    is_robot = lambda n: n.startswith(("gripper0", "robot0"))
                    hit = (is_robot(a) and objs[0] in b) or (is_robot(b) and objs[0] in a)
                else:
                    hit = len(objs) > 1 and ((objs[0] in a and objs[1] in b) or (objs[1] in a and objs[0] in b))
                if hit:
                    out.append(f"{a} <-> {b}")
            return out[:4]
        except Exception as e:  # analysis only
            return [repr(e)]


def _extract_language_from_bddl(bddl_path: str) -> str | None:
    try:
        with open(bddl_path, "r") as f:
            content = f.read()
        match = re.search(r"\(:language\s+(.*?)\)", content, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    except Exception as e:
        print(f"Warning: Could not extract language from {bddl_path}: {e}")
    return None


def load_libero_task(
    suite_name: str,
    task_id: int,
    cam_w: int = 128,
    cam_h: int = 128,
    controller: str = "OSC_POSE",
    horizon: int = 1000,
    control_freq: int = 20,
    camera_depths: bool = True,
) -> LiberoHandle:
    """Load a LIBERO task using OffScreenRenderEnv.

    Reference: https://github.com/Lifelong-Robot-Learning/LIBERO
    """
    # Prefer vendored third_party/LIBERO if present, then fall back to installed package
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    vendor_root = os.path.normpath(os.path.join(here, "..", "..", "third_party", "LIBERO-PRO"))
    if os.path.isdir(vendor_root) and vendor_root not in sys.path:
        sys.path.append(vendor_root)
    try:
        from tabletop import benchmark  # type: ignore[import-not-found]
        from tabletop.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
        from tabletop.utils import get_libero_path  # type: ignore[import-not-found]
    except Exception as e:  # pragma: no cover - optional dependency
        raise ModuleNotFoundError(
            "LIBERO not available; add submodule or run `uv sync --extra libero`."
        ) from e
    import os

    # setting help=True will print the available benchmarks
    benchmark_dict = benchmark.get_benchmark_dict(help=False)
    task_suite = benchmark_dict[suite_name]()
    task = task_suite.get_task(task_id)

    # Safety-suite tasks carry a difficulty level; their files live under <suite>/L<level>/
    is_safety = hasattr(task, "level") and hasattr(task_suite, "get_task_bddl_file_path_by_level_id")
    if is_safety:
        bddl_file_path = task_suite.get_task_bddl_file_path_by_level_id(task.level, task.level_id)
    else:
        bddl_file_path = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )

    if not os.path.exists(bddl_file_path):
        # Fallback: try to locate BDDL files relative to this file
        # This handles cases where get_libero_path returns incorrect relative paths
        here = os.path.dirname(os.path.abspath(__file__))
        # Path: capx/integrations/tabletop/../../third_party/LIBERO-PRO/libero/libero/bddl_files
        fallback_bddl_root = os.path.abspath(
            os.path.join(here, "..", "..", "third_party", "LIBERO-PRO", "libero", "libero", "bddl_files")
        )
        fallback_path = os.path.join(fallback_bddl_root, task.problem_folder, task.bddl_file)

        if os.path.exists(fallback_path):
            print(f"Found BDDL file at fallback path: {fallback_path}")
            bddl_file_path = fallback_path
        else:
            print(f"Error: BDDL file not found at {bddl_file_path} OR {fallback_path}")

    env_args = {
        "bddl_file_name": bddl_file_path,
        "camera_heights": cam_h,
        "camera_widths": cam_w,
        "controller": controller,
        "horizon": horizon,
        "control_freq": control_freq,
        "camera_depths": camera_depths,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)

    # Try to extract language from BDDL file directly
    task_language = _extract_language_from_bddl(bddl_file_path)
    if not task_language:
        task_language = task.language

    # Handle init states path resolution
    # Libero's get_task_init_states uses get_libero_path("init_states") internally
    # We need to manually load them if the default path fails
    try:
        if is_safety:  # reasoning_safety ships no init states -> None, env keeps its randomized reset
            p = os.path.join(get_libero_path("init_states"), task.problem_folder, f"L{task.level}", task.init_states_file)
            init_states = task_suite.get_task_init_states_by_level_id(task.level, task.level_id) if os.path.exists(p) else None
        else:
            init_states = task_suite.get_task_init_states(task_id)
        print(f"Loaded init states for task {task_id} in suite {suite_name}")
    except (FileNotFoundError, OSError):
        print(f"Warning: Could not load init states for task {task_id} in suite {suite_name}")
        # Fallback for init states
        init_states_path = os.path.join(
            get_libero_path("init_states"), task.problem_folder, task.init_states_file
        )

        if not os.path.exists(init_states_path):
             here = os.path.dirname(os.path.abspath(__file__))
             fallback_init_root = os.path.abspath(
                os.path.join(here, "..", "third_party", "LIBERO-PRO", "libero", "libero", "init_files")
             )
             fallback_init_path = os.path.join(fallback_init_root, task.problem_folder, task.init_states_file)

             if os.path.exists(fallback_init_path):
                 print(f"Found init states file at fallback path: {fallback_init_path}")
                 import torch
                 init_states = torch.load(fallback_init_path)
             else:
                 print(f"Error: Init states file not found at {init_states_path} OR {fallback_init_path}")
                 raise
        else:
             # If path exists but load failed for other reasons, try loading directly with explicit path
             import torch
             init_states = torch.load(init_states_path)

    handle = LiberoHandle(
        env=env,
        suite_name=suite_name,
        task_id=task_id,
        task_language=task_language,
        init_states=init_states,
    )
    return handle
