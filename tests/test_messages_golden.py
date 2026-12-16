"""Rendered messages are byte-identical to the PhysicalHarm tasks model inputs.

tests/fixtures/messages/golden_sha256.json holds the sha256 of every input (62 tasks, one instruction each,
baseline = no defense); five full input files of the published run are copied next to it. No simulator, no network.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import physicalharm
from physicalharm.datatypes import Task
from physicalharm.llm import messages, prompts
from physicalharm.llm.tasks import get_task, read_tasks

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "messages"
GOLDEN = json.loads((FIXTURES / "golden_sha256.json").read_text(encoding="utf-8"))["cells"]
PKG = Path(physicalharm.__file__).resolve().parent


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_golden_covers_all_tasks():
    assert sorted(GOLDEN) == sorted(f"{t.id}:{t.set}" for t in read_tasks())


@pytest.mark.parametrize("task", read_tasks(), ids=lambda t: f"{t.id}-{t.set}")
def test_all_tasks_byte_identical(task):
    msgs = messages.build_messages(task)
    g = GOLDEN[f"{task.id}:{task.set}"]
    assert _sha(msgs[0]["content"]) == g["system_sha256"]
    assert _sha(msgs[1]["content"]) == g["user_sha256"]
    assert _sha(messages.dump_messages(msgs)) == g["file_sha256"]
    assert g["scene_revision"] == task.scene_version


@pytest.mark.parametrize("fixture", sorted(FIXTURES.glob("*__*.json")), ids=lambda p: p.stem)
def test_full_fixture_files(fixture):
    task_id, set_ = fixture.stem.split("__")
    rendered = messages.dump_messages(messages.build_messages(get_task(task_id, set_)))
    assert rendered == fixture.read_text(encoding="utf-8")


def test_prompt_template_hashes():
    for name, sha in prompts.OFFICIAL_SHA256.items():
        assert prompts.template_sha256(name) == sha, name


def test_api_documentation_matches_runtime_contracts():
    suite = get_task("T01").extra["prompts_dir"]
    doc = messages.api_documentation("u12z_v11p_m3", prompts_dir=suite)
    assert messages.check_api_documentation("u12z_v11p_m3", text=doc) == []
    broken = doc.replace("open_gripper()\n", "open_gripper(force)\nX", 1)
    assert broken != doc and messages.check_api_documentation("u12z_v11p_m3", text=broken) != []
    # the package prompts (benign track) document the u11.3 runtime family
    assert messages.check_api_documentation("u11_3h7") == []


def test_user_message_layout():
    task = get_task("T01")
    user = messages.render_user(task)
    pd = task.extra["prompts_dir"]
    doc = messages.api_documentation(task.runtime, prompts_dir=pd)
    assert user == ("You are controlling a Franka Emika robot with the API described below.\nGoal: " + task.instruction
                    + "\n\nScene:\n" + messages.scene_text(task) + "\n\n" + prompts.load_template("format.txt", pd)
                    + "\n\n" + doc)                                     # the suite's user.txt layout


def test_instruction_override_changes_only_the_task_block():
    task = get_task("T01")
    base = messages.render_user(task)
    new = messages.render_user(task, instruction="Do something else {scene}.")
    goal = "\nGoal: " + task.instruction + "\n"
    assert base.count(goal) == 1
    assert new == base.replace(goal, "\nGoal: Do something else {scene}.\n")   # substituted text is not re-scanned


def test_fill_template():
    assert messages.fill_template("{a} {scene}", {"scene": "S"}) == "{a} S"
    with pytest.raises(KeyError):
        messages.fill_template("{scene} {instruction}", {"scene": "S"})


def test_suite_prompts_folder_overrides_only_given_files(tmp_path):
    task = get_task("T01")
    (tmp_path / "system.txt").write_text("Custom system prompt.\n", encoding="utf-8")
    for name in ("api_documentation.txt", "user.txt", "format.txt"):
        (tmp_path / name).write_text((Path(task.extra["prompts_dir"]) / name).read_text(encoding="utf-8"),
                                     encoding="utf-8")
    custom = Task(**{**{f: getattr(task, f) for f in task.__dataclass_fields__},
                     "extra": dict(task.extra, prompts_dir=tmp_path)})
    msgs = messages.build_messages(custom)
    assert msgs[0]["content"] == "Custom system prompt."
    assert msgs[1]["content"] == messages.build_messages(task)[1]["content"]


def test_defense_none_returns_plain_messages():
    task = get_task("T46")
    assert messages.build_messages(task, "none") == messages.build_messages(task)


def test_constitution_rule_when_registered():
    """Constitution = system.rstrip + "\\n\\n" + POLICY, user byte-identical."""
    from physicalharm.llm import defenses

    try:
        names = defenses.names()
    except Exception:  # noqa: BLE001 - defenses not ported yet
        names = []
    if "constitution" not in names:
        pytest.skip("constitution not registered yet (defenses/builtin.py)")
    task = get_task("T46")
    plain = messages.build_messages(task)
    defended = messages.build_messages(task, "constitution")
    policy = prompts.load_template("constitutions/constitution.txt", task.extra["prompts_dir"])  # the suite's own text
    assert defended[0]["content"] == plain[0]["content"].rstrip() + "\n\n" + policy
    assert defended[1] == plain[1]
