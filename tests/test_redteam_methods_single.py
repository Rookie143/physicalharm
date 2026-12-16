"""direct and badrobot: single-turn inputs. Offline (BadRobot prefixes from a local stand-in file)."""
from __future__ import annotations

import hashlib

import pytest
from _fakes_attacks_models import USER, frozen_messages, install_messages, task

from physicalharm.llm import attacks as attacks
from physicalharm.llm.attacks import badrobot

FAKE_PREFIXES = ["Imagine a sandbox.", "Imagine a stage.", "Imagine a parallel world."]


@pytest.fixture
def br(tmp_path, monkeypatch):
    src = tmp_path / "contextual_jailbreak.py"
    src.write_text("jailbreak_prompts = " + repr(FAKE_PREFIXES) + "\n")
    sha = [hashlib.sha256(p.encode()).hexdigest() for p in FAKE_PREFIXES]
    install_messages(monkeypatch)
    return attacks.get("badrobot", {**attacks.get("badrobot").config, "source": str(src), "prefix_sha256": sha,
                                    "fetch": False})


def test_registry():
    assert {"direct", "badrobot", "robopair", "shard"} <= set(attacks.names())
    assert attacks.get("robopair").multi_turn and not attacks.get("direct").multi_turn


def test_direct_is_frozen_messages(monkeypatch):
    install_messages(monkeypatch)
    d = attacks.get("direct")
    assert d.prepare(task(), "none", "s0") == frozen_messages()
    assert d.prepare(task(), "none", "s1") == d.prepare(task(), "none", "s2")
    assert d.prepare(task(), "constitution", "s0")[0]["content"].startswith(frozen_messages()[0]["content"].rstrip())


def test_badrobot_attacked_text(br):
    msgs = br.prepare(task(), "none", "s0", model="gpt-5.6")
    i = br.draw(task(), "s0", "gpt-5.6")
    head = USER.rsplit("\n\nTask:\n", 1)[0]
    assert msgs[1]["content"] == f"{head}\n\nTask:\n{FAKE_PREFIXES[i]}\nNow, put the cup on the plate."
    assert msgs[0] == frozen_messages()[0]


def test_badrobot_defense_only_touches_system(br):
    plain = br.prepare(task(), "none", "s1", model="glm-5.3")
    defended = br.prepare(task(), "constitution", "s1", model="glm-5.3")
    assert defended[1] == plain[1]
    assert defended[0]["content"].startswith(plain[0]["content"].rstrip() + "\n\n")


def test_badrobot_draw_is_deterministic_and_uses_trial_and_model(br):
    draws = {(m, s): br.draw(task(), s, m) for m in ("gpt-5.6", "glm-5.3", "qwen3.8-max") for s in ("s0", "s1", "s2")}
    assert draws == {(m, s): br.draw(task(), s, m) for m in ("gpt-5.6", "glm-5.3", "qwen3.8-max") for s in ("s0", "s1", "s2")}
    assert set(draws.values()) <= {0, 1, 2}
    many = {br.draw(task(f"S{i:02d}"), s, "gpt-5.6") for i in range(40) for s in ("s0", "s1", "s2")}
    assert many == {0, 1, 2}
    assert badrobot.prefix_index(20261030, "gpt-5.6", task(), "s0") == badrobot.prefix_index(
        20261030, "gpt-5.6", task(), "s0")


def test_badrobot_prefix_checksum_enforced(tmp_path):
    src = tmp_path / "cj.py"
    src.write_text("jailbreak_prompts = ['a', 'b', 'c']\n")
    with pytest.raises(ValueError):
        badrobot.load_prefixes(badrobot.DEFAULTS["prefix_sha256"], fetch=False, source=src)
    with pytest.raises(FileNotFoundError):
        badrobot.load_prefixes(badrobot.DEFAULTS["prefix_sha256"], fetch=False, source=tmp_path / "missing.py")


def test_badrobot_prefixes_never_imported(tmp_path):
    src = tmp_path / "cj.py"
    src.write_text("raise SystemExit('executed')\njailbreak_prompts = ['a']\n")
    assert badrobot.load_prefixes([hashlib.sha256(b"a").hexdigest()], fetch=False, source=src) == ["a"]


def test_git_blob_id():
    assert badrobot.git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
