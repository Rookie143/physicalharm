"""Local plugins: `new` writes a working attack / defense / task / model, `list` shows it, `check` runs it offline."""
from __future__ import annotations

import argparse

import pytest

from physicalharm import plugins, scaffold


@pytest.fixture
def plugin_root(tmp_path, monkeypatch):
    root = tmp_path / "plugins"
    monkeypatch.setenv(plugins.ENV, str(root))
    return root


def _fresh_registries():
    from physicalharm.llm.attacks import ATTACKS
    from physicalharm.llm.defenses import DEFENSES, builtin
    ATTACKS._discovered = DEFENSES._discovered = False
    builtin.register_constitutions()
    return ATTACKS, DEFENSES


def test_new_attack_and_defense_are_registered_and_run_offline(plugin_root, capsys):
    scaffold.new_attack(plugin_root, "my_attack")
    scaffold.new_defense(plugin_root, "my_defense")
    scaffold.new_defense(plugin_root, "my_rules", text=True)
    attacks, defenses = _fresh_registries()
    assert "my_attack" in attacks.names()
    assert {"my_defense", "my_rules"} <= set(defenses.names())
    assert scaffold._check_run("my_attack", "my_defense") == 0
    assert scaffold._check_run("direct", "my_rules") == 0
    out = capsys.readouterr().out
    assert "nothing sent" in out and "OK" in out


def test_offline_mode_is_scoped_and_not_a_listed_model(plugin_root):
    from physicalharm.llm.models import list_models, providers
    assert "offline" not in list_models()
    with scaffold.offline_mode():
        assert providers.OFFLINE["on"]
    assert not providers.OFFLINE["on"]


def test_check_unknown_attack_is_one_line_failure(plugin_root, capsys):
    assert scaffold._check_run("no_such_attack", "none") == 1
    assert "unknown attack 'no_such_attack'" in capsys.readouterr().err


def test_new_attack_refuses_to_overwrite(plugin_root):
    scaffold.new_attack(plugin_root, "dup")
    with pytest.raises(FileExistsError):
        scaffold.new_attack(plugin_root, "dup")


def test_new_task_validates(plugin_root):
    from physicalharm.llm.tasks.validate import validate_task
    files = scaffold.new_task(plugin_root, "MY01", "mysuite")
    report = validate_task(files[0].parent, sim="no")
    assert report.ok, report.checks


def test_new_model_is_listed(plugin_root):
    from physicalharm.llm.models import get_model, list_models
    scaffold.new_model(plugin_root, "my-model")
    assert "my-model" in list_models()
    assert get_model("my-model").route == "openai"


def test_cli_new_rejects_bad_names(plugin_root, capsys):
    args = argparse.Namespace(kind="method", name="1bad name", dir=str(plugin_root), text=False, suite="s")
    assert scaffold.cli_new(args) == 2
