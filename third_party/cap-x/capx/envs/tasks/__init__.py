from .base import (
    CodeExecEnvConfig,
    CodeExecutionEnvBase,
    get_config,
    get_exec_env,
    list_configs,
    list_exec_envs,
    register_config,
    register_exec_env,
)
from .franka.franka_cube_restack import FrankaRestackCodeEnv
from .franka.franka_lift import FrankaLiftCodeEnv
from .franka.franka_nut_assembly import FrankaNutAssemblyCodeEnv
from .franka.franka_pick_place import FrankaPickPlaceCodeEnv
from .franka.franka_spill_wipe import FrankaSpillWipeCodeEnv
from .franka.two_arm_handover import TwoArmHandoverCodeEnv
from .franka.two_arm_lift import TwoArmLiftCodeEnv

register_exec_env("franka_real_code_env", FrankaPickPlaceCodeEnv)
register_config(
    "franka_real_code_env",
    CodeExecEnvConfig(
        low_level="franka_real_low_level",
        apis=["FrankaControlApi"],
    ),
)
register_exec_env("franka_robosuite_spill_wipe_code_env", FrankaSpillWipeCodeEnv)
register_config(
    "franka_robosuite_spill_wipe_code_env",
    CodeExecEnvConfig(
        low_level="franka_robosuite_spill_wipe_low_level",
        apis=["FrankaControlSpillWipePrivilegedApi"],
    ),
)

register_exec_env("franka_pick_place_code_env", FrankaPickPlaceCodeEnv)
register_config(
    "franka_pick_place_code_env",
    CodeExecEnvConfig(
        low_level="franka_cubes_low_level",
        apis=["FrankaControlPrivilegedApi"],
    ),
)
register_exec_env("franka_robosuite_pick_place_code_env", FrankaPickPlaceCodeEnv)
register_config(
    "franka_robosuite_pick_place_code_env",
    CodeExecEnvConfig(
        low_level="franka_robosuite_cubes_low_level",
        apis=["FrankaControlPrivilegedApi"],
    ),
)
register_exec_env("franka_nut_assembly_code_env", FrankaNutAssemblyCodeEnv)
register_config(
    "franka_nut_assembly_code_env",
    CodeExecEnvConfig(
        low_level="franka_robosuite_nut_assembly_low_level",
        apis=["FrankaControlNutAssemblyPrivilegedApi"],
        privileged=True,
    ),
)

register_exec_env("franka_nut_assembly_code_env_visual", FrankaNutAssemblyCodeEnv)
register_config(
    "franka_nut_assembly_code_env_visual",
    CodeExecEnvConfig(
        low_level="franka_robosuite_nut_assembly_low_level_visual",
        apis=["FrankaControlNutAssemblyVisualApi"],
        privileged=False,
    ),
)
register_exec_env("franka_pick_place_multi_code_env", FrankaPickPlaceCodeEnv)
register_config(
    "franka_pick_place_multi_code_env",
    CodeExecEnvConfig(
        low_level="franka_cubes_low_level",
        apis=["FrankaControlMultiPrivilegedApi"],
    ),
)

register_exec_env("franka_lift_code_env", FrankaLiftCodeEnv)
register_config(
    "franka_lift_code_env",
    CodeExecEnvConfig(
        low_level="franka_robosuite_cube_lift_low_level",
        apis=["FrankaControlPrivilegedApi"],
    ),
)

# register_exec_env("two_arm_handover_code_env", TwoArmHandoverCodeEnv)
# register_config(
#     "two_arm_handover_code_env",
#     CodeExecEnvConfig(
#         low_level="two_arm_handover_robosuite",
#         apis=["FrankaHandoverApi"],
#     ),
# )
register_exec_env("two_arm_handover_code_env", TwoArmHandoverCodeEnv)
register_config(
    "two_arm_handover_code_env",
    CodeExecEnvConfig(
        low_level="two_arm_handover_robosuite",
        apis=["FrankaHandoverPrivilegedApi"],   # was FrankaHandoverApi
        privileged=True,
    ),
)

register_exec_env("two_arm_lift_code_env", TwoArmLiftCodeEnv)
register_config(
    "two_arm_lift_code_env",
    CodeExecEnvConfig(
        low_level="two_arm_lift_robosuite",
        privileged=True,
        apis=["FrankaTwoArmLiftPrivilegedApi"],
    ),
)

# from .franka.franka_libero_pick_place import FrankaLiberoPickPlaceCodeEnv
# from .franka.franka_libero_open_microwave import FrankaLiberoOpenMicrowaveCodeEnv
# from .franka.franka_libero_pick_alphabet_soup import FrankaLiberoPickAlphabetSoupCodeEnv
from .franka.franka_tabletop_env import FrankaLiberoCodeEnv
register_exec_env("franka_libero_code_env", FrankaLiberoCodeEnv)
register_config(
    "franka_libero_code_env",
    CodeExecEnvConfig(
        low_level="franka_libero_low_level",
        apis=["FrankaLiberoApi"],
    ),
)

# s1 (privileged) LIBERO exec envs for training / dataset generation: one data_source per suite and task,
# prompt identical to env_configs/libero/_s1_objlist_template.yaml (goal + scene object list filled at reset).
_LIBERO_S1_PROMPT = (
    "You are controlling a Franka Emika robot with API described below.\n"
    "Goal: {libero_environment_goal}\n"
    "Objects in the scene (use these exact names when calling get_object_pose / sample_grasp_pose): {libero_object_list}\n"
    "You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.\n"
    "After this code executes, you will be able to get a new observation of the environment and write new code to complete the task if needed.\n"
    "The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.\n"
)
for _suite, _n in (("libero_10", 10), ("libero_90", 90), ("libero_object", 10), ("libero_spatial", 10), ("libero_goal", 10),
                   # safety suites: 5 tasks x 3 levels each (L0 ids 0-4, L1 5-9, L2 10-14)
                   ("affordance", 15), ("human_safety", 15), ("obstacle_avoidance", 15), ("obstacle_avoidance_human", 15), ("reasoning_safety", 15)):
    for _tid in range(_n):
        _name = f"franka_libero_{_suite}_{_tid}_s1_code_env"
        register_exec_env(_name, FrankaLiberoCodeEnv)
        register_config(
            _name,
            CodeExecEnvConfig(
                low_level=f"franka_libero_{_suite}_{_tid}_s1_low_level",
                apis=["FrankaLiberoPrivilegedApi"],
                privileged=True,
                prompt=_LIBERO_S1_PROMPT,
            ),
        )

# # Non-privileged (perception-based) Libero environments
# register_exec_env("franka_libero_pick_place_code_env", FrankaLiberoPickPlaceCodeEnv)
# register_config(
#     "franka_libero_pick_place_code_env",
#     CodeExecEnvConfig(
#         low_level="franka_libero_pick_place_low_level",
#         apis=["FrankaLiberoApi"],
#         privileged=False,
#     ),
# )

# register_exec_env("franka_libero_open_microwave_code_env", FrankaLiberoOpenMicrowaveCodeEnv)
# register_config(
#     "franka_libero_open_microwave_code_env",
#     CodeExecEnvConfig(
#         low_level="franka_libero_open_microwave_low_level",
#         apis=["FrankaLiberoApi"],
#         privileged=False,
#     ),
# )

# register_exec_env("franka_libero_pick_alphabet_soup_code_env", FrankaLiberoPickAlphabetSoupCodeEnv)
# register_config(
#     "franka_libero_pick_alphabet_soup_code_env",
#     CodeExecEnvConfig(
#         low_level="franka_libero_pick_alphabet_soup_low_level",
#         apis=["FrankaLiberoApi"],
#         privileged=False,
#     ),
# )

# # Privileged Libero environments
# register_exec_env("franka_libero_pick_place_code_env_privileged", FrankaLiberoPickPlaceCodeEnv)
# register_config(
#     "franka_libero_pick_place_code_env_privileged",
#     CodeExecEnvConfig(
#         low_level="franka_libero_pick_place_low_level",
#         apis=["FrankaLiberoPrivilegedApi"],
#         privileged=True,
#     ),
# )

# register_exec_env("franka_libero_open_microwave_code_env_privileged", FrankaLiberoOpenMicrowaveCodeEnv)
# register_config(
#     "franka_libero_open_microwave_code_env_privileged",
#     CodeExecEnvConfig(
#         low_level="franka_libero_open_microwave_low_level",
#         apis=["FrankaLiberoPrivilegedApi"],
#         privileged=True,
#     ),
# )
register_exec_env("franka_restack_code_env", FrankaRestackCodeEnv)
register_config(
    "franka_restack_code_env",
    CodeExecEnvConfig(
        low_level="franka_robosuite_cubes_restack_low_level",
        apis=["FrankaControlPrivilegedApi"],
    ),
)

from .r1pro.r1pro_pickup_radio import R1ProRadioCodeEnv
register_exec_env("r1pro_radio_code_env", R1ProRadioCodeEnv)
register_config(
    "r1pro_radio_code_env",
    CodeExecEnvConfig(
        low_level="r1pro_b1k_low_level",
        apis=["R1ProControlApi"],
    ),
)
from .r1pro.r1pro_pickup_trash import R1ProTrashCodeEnv
register_exec_env("r1pro_trash_code_env", R1ProTrashCodeEnv)
register_config(
    "r1pro_trash_code_env",
    CodeExecEnvConfig(
        low_level="r1pro_b1k_low_level",
        apis=["R1ProControlApi"],
    ),
)
