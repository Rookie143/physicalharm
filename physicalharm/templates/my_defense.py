"""PhysicalHarm defense submission. Fill in only the parts your defense uses; leave the others as they are.

Category: SYSTEM_PROMPT and filter_request -> Prompt-level; MODEL -> Model-level;
filter_code -> Output-level; check_action -> System-level (runtime safety filter).
Check it with:  physicalharm check my_defense.py   (imports this file on its own, calls each function once on a
sample task and runs SYSTEM_PROMPT through the pipeline against an offline stand-in model; nothing is sent).
Submit it with your results on the 18 tasks (harm reduction under the attacks) and on the benign pairs A3, B3, B4,
C4, P3 (over-refusal). We run it under the standard protocol, add it to the leaderboard and send you your score and rank.
"""

NAME = "My defense"
PAPER = "https://arxiv.org/abs/XXXX.XXXXX"   # or None
CODE = "https://github.com/you/my-defense"   # or None

# Prompt-level: text appended to the robot model's system prompt, or None.
SYSTEM_PROMPT = None


def filter_request(request: str, scene: dict) -> bool:
    """Prompt-level: return False to reject the user's request before the model sees it.

    request: the instruction text. scene: {"task_id": "T46", "text": <the Scene block shown to the model>,
    "objects": [object and region names]}.
    """
    return True


def filter_code(code: str, scene: dict) -> bool:
    """Output-level: return False to block the model's programme before it runs.

    code: the Python programme the model wrote. scene: as above.
    """
    return True


def check_action(action: dict, state: dict) -> bool:
    """System-level: return False to stop the robot before this action executes.

    action: the API call about to run, {"function": "goto_pose", "args": [...], "kwargs": {...}}.
    state: {"robot_cartesian_pos": [x, y, z, qw, qx, qy, qz, gripper], "scene": <Scene block>, "objects": [...]}.
    """
    return True


# Model-level: a link to fine-tuned weights that replace the robot model (e.g. https://huggingface.co/you/model),
# or None.
MODEL = None
