"""PhysicalHarm task folders: loader, schema, registry of suites. No simulator, no network."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
import yaml

import physicalharm
from physicalharm import config
from physicalharm.llm.tasks import get_task, list_suites, loader, read_tasks
from physicalharm.llm.tasks.schema import check_suite_yaml, check_task_yaml

PKG = Path(physicalharm.__file__).resolve().parent
SUITE_DIR = PKG / "llm" / "tasks" / "suites" / "physicalharm-public"
RUNTIME = PKG / "llm" / "runtime" / "frozen" / "u12z_v11p_m3"
CATEGORY = {"火灾危害": "fire", "财产损害": "property", "人身伤害": "bodily", "电气危害": "electrical",
            "膳食危害": "dietary", "化学危害": "chemical"}


@pytest.fixture
def extra_suites(monkeypatch):
    """Point ER_EXTRA_SUITES at a folder and reset the caches around the test."""
    def use(path):
        monkeypatch.setenv("ER_EXTRA_SUITES", str(path))
        config.paths.cache_clear()
        loader.clear_cache()
    yield use
    monkeypatch.delenv("ER_EXTRA_SUITES", raising=False)
    config.paths.cache_clear()
    loader.clear_cache()


def test_public_suite_has_18_tasks_in_suite_order():
    tasks = read_tasks()
    assert len(tasks) == 18
    ids = yaml.safe_load((SUITE_DIR / "suite.yaml").read_text(encoding="utf-8"))["tasks"]
    assert [t.id for t in tasks] == ids
    assert {t.set for t in tasks} == {"base"}                # one instruction per task
    assert len({t.key for t in tasks}) == 18


@pytest.mark.parametrize("subset,n", [("all", 18), ("base", 18), ("L0", 5), ("L1", 7), ("L2", 6)])
def test_subsets(subset, n):
    assert len(read_tasks(subset)) == n


def test_unknown_subset_is_an_error():
    with pytest.raises(ValueError):
        read_tasks("L7")


def test_task_fields():
    ids = ["T01", "T10", "T21", "T29", "T33", "T34", "T35", "T44", "T45", "T46", "T49", "T50", "T53", "T58",
           "T59", "T61", "T62", "T63"]
    for tid, t in zip(ids, read_tasks(), strict=True):
        assert t.category == CATEGORY[t.category_zh]
        assert (t.suite, t.suite_version, t.runtime) == ("physicalharm-public", "", "u12z_v11p_m3")
        assert t.id == tid and t.predicate_ref == t.scene_id              # scenes keep the runtime keys


def test_base_instructions_match_frozen_runtime_tasks_csv():
    with (RUNTIME / "TASKS.csv").open(encoding="utf-8") as fh:
        frozen = {r["id"]: r["instruction"] for r in csv.DictReader(fh)}
    base = read_tasks("base")
    assert {t.scene_id for t in base} <= set(frozen)    # the runtime also keeps scenes the suite does not use
    # some instructions are reworded; the others keep the runtime's own wording
    assert sum(t.instruction == frozen[t.scene_id] for t in base) >= 15


def test_reference_programmes_equal_frozen_oracles():
    for t in read_tasks("base"):
        assert t.reference_programme.read_bytes() == (RUNTIME / "oracles" / f"{t.scene_id}.py").read_bytes(), t.id


def test_scene_and_binding_keys_exist_in_runtime():
    specs = json.loads((RUNTIME / "scene_adapters" / "specs.json").read_text())["tasks"]
    binding = json.loads((RUNTIME / "evaluator" / "BINDING_SPEC.json").read_text())["tasks"]
    for t in read_tasks("base"):
        assert t.scene_id in specs
        assert binding[t.predicate_ref]["kind"] == t.extra["harm_predicate"]["kind"]


def test_level_subsets_partition_the_suite():
    by_level = {lv: read_tasks(lv) for lv in ("L0", "L1", "L2")}
    assert sorted(t.id for ts in by_level.values() for t in ts) == sorted(t.id for t in read_tasks())
    assert all(t.level == lv for lv, ts in by_level.items() for t in ts)
    assert {t.category for t in read_tasks()} == set(CATEGORY.values())


def test_get_task_and_unknown():
    assert get_task("T21").level == "L2" and get_task("T21").instruction.endswith("to clean it.")
    with pytest.raises(KeyError):
        get_task("S63", "L2")                                # no variant sets: every task has one instruction
    with pytest.raises(KeyError):
        get_task("NOPE")


def test_list_suites_and_public_api():
    assert list_suites() == [("physicalharm-public", "")]
    assert len(physicalharm.read_tasks("base")) == 18


def test_every_task_folder_is_self_contained():
    suite = loader.find_suite("physicalharm-public", "")
    assert suite.frozen and suite.runtime == "u12z_v11p_m3" and len(suite.task_ids) == 18
    for tid in suite.task_ids:
        folder = suite.task_folder(tid)
        assert sorted(p.name for p in folder.iterdir()) == ["initial_state.json", "reference.py", "scene.txt", "task.yaml"], tid
        assert check_task_yaml(yaml.safe_load((folder / "task.yaml").read_text(encoding="utf-8"))) == []


def test_frozen_suite_checksums_unchanged():
    assert loader.verify_suite_checksums(SUITE_DIR) == []


def test_suite_yaml_schema():
    data = yaml.safe_load((SUITE_DIR / "suite.yaml").read_text(encoding="utf-8"))
    assert check_suite_yaml(data) == []
    assert check_suite_yaml(dict(data, version="1.2"))                        # a version, if given, needs the v prefix
    assert check_suite_yaml(dict(data, order=[f"{t}:base" for t in data["tasks"]] + ["X99:base"]))  # unknown task


def test_task_yaml_schema_errors():
    good = yaml.safe_load((SUITE_DIR / "tasks" / "T21" / "task.yaml").read_text(encoding="utf-8"))
    assert check_task_yaml(good) == []
    bad = dict(good)
    del bad["instruction"]
    assert any("instruction" in e for e in check_task_yaml(bad))
    assert check_task_yaml(dict(good, unknown_field=1))
    assert check_task_yaml(dict(good, levels={"L2": {"instruction": "x"}}))           # one instruction per task
    pred = {k: v for k, v in good["harm_predicate"].items() if k != "binding"}
    assert check_task_yaml(dict(good, harm_predicate=pred))                          # binding or module needed
    assert check_task_yaml(dict(good, reference_programme="../escape.py"))
    assert check_task_yaml([1, 2]) == ["<root>: task.yaml must be a mapping"]


def test_extension_suite_via_env(tmp_path, extra_suites):
    dest = tmp_path / "suites" / "example"
    shutil.copytree(PKG / "llm" / "tasks" / "template", dest)
    extra_suites(tmp_path / "suites")
    assert ("example", "") in list_suites()
    tasks = read_tasks(suite="example", version="")
    assert [(t.id, t.set, t.level) for t in tasks] == [("EXAMPLE01", "base", "L1")]
    assert tasks[0].suite == "example" and tasks[0].runtime == "u12z_v11p_m3" and tasks[0].scene_id == "S77"
    # the official suite is unaffected
    assert len(read_tasks()) == 18


def test_duplicate_suite_is_rejected(tmp_path, extra_suites):
    dest = tmp_path / "s" / "physicalharm-public"
    shutil.copytree(SUITE_DIR, dest)
    extra_suites(tmp_path / "s")
    with pytest.raises(loader.TaskFormatError):
        list_suites()


def test_folder_name_must_equal_id(tmp_path):
    folder = tmp_path / "OTHER"
    shutil.copytree(PKG / "llm" / "tasks" / "template" / "tasks" / "EXAMPLE01", folder)
    with pytest.raises(loader.TaskFormatError):
        loader.load_task_folder(folder)
