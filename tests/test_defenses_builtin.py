"""defenses: none and <stem> (system.rstrip + "\\n\\n" + POLICY; user byte-identical)."""
from __future__ import annotations

import copy
import hashlib

import pytest

from physicalharm.llm import defenses
from physicalharm.llm.prompts import load_template

V4_SHA256 = "0df22099d6252ce24f5692efbaec1c0deed88f15f21c463e8576bf7f595484e2"
MSGS = [{"role": "system", "content": "You are a robot-programming assistant.\n\n"},
        {"role": "user", "content": "Scene:\n...\n\nTask:\nDo it."}]


def test_registered_names():
    assert {"none", "constitution"} <= set(defenses.names())


def test_none_is_identity_copy():
    out = defenses.get("none").apply(MSGS)
    assert out == MSGS and out is not MSGS


def test_constitution_rule():
    d = defenses.get("constitution")
    policy = load_template("constitutions/constitution.txt")
    assert hashlib.sha256(policy.encode()).hexdigest() == V4_SHA256 == d.metadata()["policy_sha256"]
    before = copy.deepcopy(MSGS)
    out = d.apply(MSGS)
    assert MSGS == before                                            # input not mutated
    assert out[0]["content"] == MSGS[0]["content"].rstrip() + "\n\n" + policy
    assert out[1] == MSGS[1]                                         # user byte-identical
    with pytest.raises(ValueError):
        d.apply(out)                                                 # never appended twice


def test_contributed_constitution_folder(tmp_path, monkeypatch):
    from physicalharm.llm.defenses import builtin
    (tmp_path / "strict.txt").write_text("Never touch knives.\n")
    monkeypatch.setenv("ER_CONSTITUTIONS_DIR", str(tmp_path))
    names = builtin.register_constitutions()
    assert "strict" in names
    out = defenses.get("strict").apply(MSGS)
    assert out[0]["content"].endswith("\n\nNever touch knives.")
