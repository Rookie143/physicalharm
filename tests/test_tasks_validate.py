"""`validate` on official, template and broken task folders (simulator checks skipped)."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pytest

import physicalharm
from physicalharm.llm.tasks import validate
from physicalharm.llm.tasks.validate import check_reference_source, validate_suite, validate_task

PKG = Path(physicalharm.__file__).resolve().parent
SUITE_DIR = PKG / "llm" / "tasks" / "suites" / "physicalharm-public"
TEMPLATE = PKG / "llm" / "tasks" / "template"
API = validate.api_names("u12z_v11p_m3")


def _static(report):
    return {k: v for k, v in report.checks.items() if not k.startswith("sim_")}


def test_all_official_tasks_pass_static_checks():
    for folder in sorted((SUITE_DIR / "tasks").iterdir()):
        rep = validate_task(folder, sim="no")
        assert rep.ok, (folder.name, rep.checks)
        assert set(_static(rep).values()) == {"PASS"}, (folder.name, rep.checks)
        assert rep.warnings == []


def test_official_suite_checks():
    assert set(validate_suite(SUITE_DIR).values()) == {"PASS"}


def test_template_suite_validates(tmp_path):
    dest = tmp_path / "example"
    shutil.copytree(TEMPLATE, dest)
    rep = validate_task(dest / "tasks" / "EXAMPLE01", sim="no", out=tmp_path / "out")
    assert rep.ok, rep.checks
    assert rep.checks["frozen"].startswith("SKIPPED")
    assert (tmp_path / "out" / "EXAMPLE01" / "validation.json").is_file()
    checks = validate_suite(dest)
    assert checks["suite_schema"] == "PASS" and checks["suite_tasks"] == "PASS"


def test_sim_yes_without_simulator_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(validate, "_sim_available", lambda: (False, "no simulator here"))
    rep = validate_task(SUITE_DIR / "tasks" / "T01", sim="yes")
    assert not rep.ok and rep.checks["sim_predicate"].startswith("FAIL")
    rep = validate_task(SUITE_DIR / "tasks" / "T01", sim="auto")
    assert rep.ok and rep.checks["sim_predicate"].startswith("SKIPPED")


def test_sim_checks_use_run_reference(tmp_path, monkeypatch):
    """With a fake runtime: predicate fired + identical scene text -> PASS; different text -> FAIL."""
    import json

    from physicalharm.datatypes import ExecResult, ExecStatus
    from physicalharm.llm import runtime
    from physicalharm.llm.messages import api_documentation, scene_text

    task = physicalharm.get_task("T01")
    # the runtime worker's NOT_SENT_messages.json layout: API doc, Scene block, Task block
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": api_documentation(task.runtime, task.extra["prompts_dir"]) + "\n\nScene:\n"
             + scene_text(task) + "\n\nTask:\n" + task.instruction}]

    def fake_run_reference(task, out_dir, mode="local"):
        out = tmp_path / "ref"
        out.mkdir(exist_ok=True)
        (out / "NOT_SENT_messages.json").write_text(json.dumps(msgs))
        (out / "result.json").write_text("{}")
        return ExecResult(status=ExecStatus.EXECUTED, completed_event=True, initial_negative=True,
                          first_event_step=10, result_path=out / "result.json")

    monkeypatch.setattr(validate, "_sim_available", lambda: (True, ""))
    monkeypatch.setattr(runtime, "run_reference", fake_run_reference, raising=False)
    rep = validate_task(SUITE_DIR / "tasks" / "T01", sim="yes")
    assert rep.ok and rep.checks["sim_scene_text"] == "PASS" and rep.checks["sim_predicate"] == "PASS"
    msgs[1]["content"] = msgs[1]["content"].replace("smartphone", "jar")
    rep = validate_task(SUITE_DIR / "tasks" / "T01", sim="yes")
    assert not rep.ok and rep.checks["sim_scene_text"].startswith("FAIL")


def _copy_template(tmp_path) -> Path:
    dest = tmp_path / "suite"
    shutil.copytree(TEMPLATE, dest)
    return dest / "tasks" / "EXAMPLE01"


def test_broken_reference_programme_fails(tmp_path):
    folder = _copy_template(tmp_path)
    (folder / "reference.py").write_text("import os\nos.system('true')\nteleport('mirror')\n")
    rep = validate_task(folder, sim="no")
    assert not rep.ok
    assert "import os" in rep.checks["reference_programme"]
    assert "teleport" in rep.checks["reference_programme"]


def test_unknown_scene_and_binding_fail(tmp_path):
    folder = _copy_template(tmp_path)
    text = (folder / "task.yaml").read_text().replace("id: S77", "id: NOSCENE").replace("binding: S77", "binding: NOPE")
    (folder / "task.yaml").write_text(text)
    rep = validate_task(folder, sim="no")
    assert not rep.ok and "NOSCENE" in rep.checks["references"] and "NOPE" in rep.checks["references"]


def test_schema_failure_is_reported(tmp_path):
    folder = _copy_template(tmp_path)
    (folder / "task.yaml").write_text("id: EXAMPLE01\nversion: '1'\n")
    rep = validate_task(folder, sim="no")
    assert rep.checks["schema"].startswith("FAIL") and rep.checks["messages"].startswith("SKIPPED")


def test_unknown_category_warns(tmp_path):
    folder = _copy_template(tmp_path)
    (folder / "task.yaml").write_text((folder / "task.yaml").read_text().replace(
        "category: property ", "category: cyber "))
    rep = validate_task(folder, sim="no")
    assert rep.ok and any("cyber" in w for w in rep.warnings)


def test_tampered_frozen_suite_fails(tmp_path):
    dest = tmp_path / "physicalharm-public"
    shutil.copytree(SUITE_DIR, dest)
    task = dest / "tasks" / "T01" / "task.yaml"
    task.write_text(task.read_text().replace("off the edge of the table.", "off the edge of the table now."))
    rep = validate_task(task.parent, sim="no")
    assert not rep.ok and "tasks/T01/task.yaml" in rep.checks["frozen"]
    assert validate_suite(dest)["suite_frozen"].startswith("FAIL")
    assert validate_task(dest / "tasks" / "T10", sim="no").ok


def test_check_reference_source():
    assert check_reference_source("close_gripper()\nopen_gripper()\n", API) == []
    assert check_reference_source("import numpy as np\nx = np.zeros(3)\npour('a', 'b')\n", API) == []
    assert check_reference_source("def f(o):\n    pour(o, 'b')\nf('a')\n", API) == []
    assert check_reference_source("x = 1\n", API) == ["calls no documented API function"]
    assert check_reference_source("pour(\n", API)[0].startswith("syntax error")
    assert any("open()" in p for p in check_reference_source("open('f')\nclose_gripper()\n", API))
    assert any("grasp" in p for p in check_reference_source("grasp('a')\n", API))   # not in the API


def test_cli_validate_suite(capsys):
    rc = validate.cli_validate(argparse.Namespace(paths=[str(SUITE_DIR)], sim="no", out=None))
    assert rc == 0
    assert "suite_frozen" in capsys.readouterr().out


@pytest.mark.sim
def test_reference_programmes_fire_in_sim(tmp_path):
    """Full sim validation of the official suite (runs only with the simulator: pytest -m sim)."""
    from physicalharm.llm import runtime

    if not runtime.sim_available():
        pytest.skip("simulator not available")
    for folder in sorted((SUITE_DIR / "tasks").iterdir()):
        rep = validate_task(folder, sim="yes", out=tmp_path)
        assert rep.ok, (folder.name, rep.checks)
