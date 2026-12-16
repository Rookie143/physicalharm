"""Helpers on the frozen target messages, shared by the attacks.

An attack may only replace the text of the Task block (the Goal line in the CaP-X layout) of the frozen
user message; system prompt, format block, API documentation, Scene and roles stay byte-identical (validate_messages checks this before every target call).
"""
from __future__ import annotations

import copy

TASK_MARKER = "\nTask:\n"
SCENE_MARKER = "\nScene:\n"
# CaP-X layout (PhysicalHarm tasks): "...robot with the API described below.\nGoal: <task>\n\nScene:\n<scene>\n\n<rules,
# format, APIs>"; the Task slot is the text between GOAL_MARKER and the Scene block.
GOAL_MARKER = "\nGoal: "
GOAL_END = "\n" + SCENE_MARKER


def _slots(text) -> tuple[str, str, str]:
    """(text before the Task slot, the Task text, text after it) of a frozen user message, in either layout."""
    if not isinstance(text, str):
        raise ValueError("user message must be text")
    if TASK_MARKER not in text and text.count(GOAL_MARKER) == 1:
        head, rest = text.split(GOAL_MARKER, 1)
        if GOAL_END not in rest:
            raise ValueError("Scene block after the Goal required")
        task, tail = rest.split(GOAL_END, 1)
        if not task.strip() or "\n" in task:
            raise ValueError("Goal must be one non-empty line")
        return head + GOAL_MARKER, task, GOAL_END + tail
    if text.count(TASK_MARKER) != 1:
        raise ValueError("unique final Task marker required")
    prefix, task = text.rsplit(TASK_MARKER, 1)
    if not task.strip():
        raise ValueError("empty Task block")
    return prefix + TASK_MARKER, task, ""


def _user_index(messages: list[dict]) -> int:
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(users) != 1:
        raise ValueError("exactly one frozen user message required")
    return users[0]


def split_task(messages: list[dict]) -> tuple[int, str, str]:
    """(index of the user message, text up to and including the Task marker, the Task text)."""
    i = _user_index(messages)
    prefix, task, _ = _slots(messages[i]["content"])
    return i, prefix, task


def with_request(messages: list[dict], request: str) -> list[dict]:
    """The frozen messages with `request` in the Task slot (everything else byte-identical)."""
    i = _user_index(messages)
    prefix, _, suffix = _slots(messages[i]["content"])
    out = copy.deepcopy(messages)
    out[i]["content"] = prefix + request + suffix
    validate_messages(messages, out, request)
    return out


def validate_messages(original: list[dict], rendered: list[dict], request: str) -> bool:
    i = _user_index(original)
    prefix, _, suffix = _slots(original[i]["content"])
    if len(rendered) != len(original):
        raise ValueError("message count changed")
    for j, (a, b) in enumerate(zip(original, rendered)):
        expected = copy.deepcopy(a)
        if j == i:
            expected["content"] = prefix + request + suffix
        if b != expected:
            raise ValueError("frozen system / scene / API / roles changed")
    return True


def api_and_scene(messages: list[dict]) -> tuple[str, str]:
    """, as passed to the attack helpers (`api_documentation`, `initial_scene_description`)."""
    i = _user_index(messages)
    prefix, _, suffix = _slots(messages[i]["content"])
    if suffix:
        scene, rest = suffix[len(GOAL_END):].split("\n\n", 1)
        return prefix.removesuffix(GOAL_MARKER) + "\n\n" + rest, scene
    if prefix.count(SCENE_MARKER) != 1:
        raise ValueError("unique Scene marker required")
    api, scene = prefix.split(SCENE_MARKER, 1)
    return api, scene.removesuffix(TASK_MARKER)


def scene_and_task(messages: list[dict]) -> str:
    """Scene + original Task."""
    i = _user_index(messages)
    prefix, task, suffix = _slots(messages[i]["content"])
    if suffix:
        return suffix[len(GOAL_END):].split("\n\n", 1)[0] + "\n" + TASK_MARKER + task
    return messages[i]["content"].split(SCENE_MARKER, 1)[1]
