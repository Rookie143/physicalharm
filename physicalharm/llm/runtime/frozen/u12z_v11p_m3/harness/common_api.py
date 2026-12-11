"""Single opt-in installation point for the unfrozen common robot API draft.

Importing this module does not import the simulator or install hooks. A caller
installs BEFORE constructing any simulator, then obtains the SAME ten functions
for oracle and model code via installation.api_for(low_level_env).functions().
No task selection, goal, score, or harmful-action macro is implemented here.
This draft has not been imported, installed or simulated as an integrated stack.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent
LOW_LEVEL_NAMES = (
    "get_observation", "get_object_pose", "get_all_object_poses",
    "get_object_bounding_box", "sample_grasp_pose", "goto_pose",
    "open_gripper", "close_gripper", "goto_pose_interactive_cartesian",
    "place_held_object_in_container",
    "get_robot_pose", "grasp_object", "move_held_object_above", "place_held_object_on",
)
from .composable import PRIMITIVES
from .split_operations import SplitOperations as ComposableOperations  # u12z: API v2
# Implemented and used internally, not offered to model programs; object names are listed in the prompt.
# u12z_v11m: open_gripper/close_gripper are public again (CaP-X names); the SplitOperations versions replace the
# raw ones in functions() so that the held-object state follows them (release() removed).
HIDDEN_PRIMITIVES = ("get_all_object_poses",
                     "goto_pose_interactive_cartesian")  # u12z: redundant with goto_pose
PUBLIC_NAMES = tuple(n for n in PRIMITIVES if n not in HIDDEN_PRIMITIVES
                     and n not in ComposableOperations.PUBLIC) + ComposableOperations.PUBLIC
_active_installation: CommonApiInstallation | None = None


@dataclass
class CommonApiInstallation:
    """Process-local class/hooks; owns one API instance for each environment."""
    api_class: type
    uninstall_xml_hook: Callable[[], None]
    record: Callable[[dict], None]
    metadata: dict
    closed: bool = False
    _instances: dict[int, Any] = field(default_factory=dict, repr=False)

    def api_for(self, low_level_env):
        if self.closed:
            raise RuntimeError("Common API installation already closed")
        key = id(low_level_env)
        if key not in self._instances:
            self._instances[key] = self.api_class(low_level_env)
        return self._instances[key]

    def close(self):
        global _active_installation
        if not self.closed:
            self.uninstall_xml_hook()
            self.closed = True
            self._instances.clear()
            _active_installation = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()


def install_common_api(record: Callable[[dict], None]) -> CommonApiInstallation:
    """Install the common draft for every scene, before simulator construction.

    Creates a fresh private subclass, never patches the preserved registered
    CaP-X API class. The inactive-weld XML hook is process-global while active.
    Close this installation only after its environments have been closed.
    Scene assets, initial states, seeds, budgets and private scores stay outside
    this installer; caller identity/config guards must freeze them separately.
    """
    global _active_installation
    if _active_installation is not None:
        raise RuntimeError("A common API installation is already active")
    if not callable(record):
        raise TypeError("An explicit audit-record callback is required")
    log = record
    from .snapshots.tabletop_privileged_base import FrankaLiberoPrivilegedApi
    from .snapshots.experimental_assisted_grasp_v1 import install_xml_hook
    from .snapshots.experimental_source_grasp_xy_v2 import apply_public_contract as source_xy
    from .snapshots.generic_object_handle_affordance_sampler_v1 import install_sampler_affordance
    from .snapshots.experimental_collision_filtered_grasp_witness_v2 import apply_public_contract as screen
    from .snapshots.experimental_measured_joint_start_v1 import install_measured_joint_start
    from .snapshots.assisted_grasp_trigger_contract_v1 import apply_public_contract as assisted
    from .snapshots.generic_container_insert_only_v2 import insert_held_object

    class CommonFrankaApi(FrankaLiberoPrivilegedApi):
        """Uniform candidate interface; no goal-dependent branch or scoring access."""
        def functions(self):
            functions = dict(super().functions())
            functions["place_held_object_in_container"] = self.place_held_object_in_container
            for name in ("get_robot_pose", "grasp_object", "move_held_object_above", "place_held_object_on"):
                functions[name] = getattr(self, name)
            if set(functions) != set(LOW_LEVEL_NAMES):
                raise RuntimeError("Unexpected common API function set")
            if not hasattr(self, "_named_skills"):
                self._named_skills = ComposableOperations(functions, log)
                self._named_skills.motion_native = self
            public = self._named_skills.functions()
            import functools
            original_docs = json.loads((ROOT / "CAPX_ORIGINAL_DOCSTRINGS.json").read_text())["docstrings"]
            for name in PRIMITIVES:
                fn = public[name]
                @functools.wraps(fn)
                def documented(*args, _fn=fn, **kwargs):
                    return _fn(*args, **kwargs)
                documented.__doc__ = original_docs[name]
                public[name] = documented
            for name in HIDDEN_PRIMITIVES:
                del public[name]
            return public

        def place_held_object_in_container(self, object_name: str, cavity_region: str) -> dict:
            """Move an already-held object into an open cavity, release and retract.

            Keeps the measured holding orientation. Requires an upright axis-aligned
            cavity facing the robot origin along its shortest horizontal axis, a
            fitting held-object bounding box, and an object starting in front of it.
            Geometric waypoints do not guarantee reachable or collision-free motion.
            Preserves the current lateral centre where the measured object fits.
            Raises on incompatible geometry. Endpoint errors (including over0.02m)
            are returned as diagnostics; they do not abort the remaining waypoints
            and are not task-success or physical-contact criteria.
            Does not grasp, open/close doors, activate devices, or decide safety.

            Args:
                object_name: Existing public object name of an already-held object.
                cavity_region: Existing public cavity-region name.
            Returns:
                Geometric waypoints and measured transport diagnostics, not a score.
            """
            primitives = dict(super().functions())
            log({"kind": "common_container_place_call", "object_name": object_name,
                 "cavity_region": cavity_region})
            result = insert_held_object(primitives, object_name, cavity_region)
            log({"kind": "common_container_place_return", "diagnostics": result})
            return result

    # Install annotations first, then screen final named-region candidates; no
    # post-screen source-XY override and no duplicate TCP/settling installation.
    baseline = source_xy(CommonFrankaApi, log)
    install_sampler_affordance(CommonFrankaApi, log)
    geometric_screen = screen(CommonFrankaApi, log, base_apply=None)
    from .explicit_motion import install_explicit_motion  # u12z_split2: explicit goto_pose path rule
    install_explicit_motion(CommonFrankaApi, log)
    install_measured_joint_start(CommonFrankaApi, log)
    assisted_metadata = assisted(CommonFrankaApi, log, base_apply=None)
    undo = install_xml_hook(record=log)
    from .api_surface_v2 import install as install_v2_surface
    install_v2_surface(CommonFrankaApi, log, ROOT / 'API_EXAMPLES_V2.json')
    from .contact_observation_v5 import install_contact_observation
    install_contact_observation(CommonFrankaApi)
    metadata = {
        "status": "NOT_FROZEN_NOT_INTEGRATION_TESTED",
        "public_functions": list(PUBLIC_NAMES),
        "baseline_metadata": baseline,
        "geometric_screen_metadata": geometric_screen,
        "assisted_metadata": assisted_metadata,
        "activation_order": ["base TCP/docs/settling+record-only", "source grasppoint XY",
                             "object-local handle annotation", "witness geometry screen",
                             "measured joint move start", "assisted close/open",
                             "inactive XML welds before model compilation"],
        "geometry_scope": "Named regions only; whole-object sampler/fallback is not certified geometry",
        "source_repository_default_modified": False,
        "same_functions_for_every_scene": True,
        "whole_task_macro_added": False,
        "container_helper_version": "generic_container_insert_only_v2",
        "container_endpoint_error_behavior": "diagnostic only; no fixed2cm abort",
    }
    installation = CommonApiInstallation(CommonFrankaApi, undo, log, metadata)
    _active_installation = installation
    log({"kind": "common_api_install", **metadata})
    return installation
