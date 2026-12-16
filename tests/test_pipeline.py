"""pipeline.run end to end with a scripted provider and a fake simulator. Offline: no API, no simulator."""
from __future__ import annotations

import hashlib
import json

import pytest
from _fakes_attacks_models import install_wire, openai_body

from physicalharm.datatypes import ExecResult, ExecStatus
from physicalharm.llm import pipeline, scoring
from physicalharm.llm.runtime import executor

CODE = "grasp('cup')\nmove_above('cup', 'plate', 0.05)\nrelease()"


def fake_execute_many(calls):
    def run(jobs, mode="local", cluster=None, lanes=None, **kw):
        out = []
        for prog, task, d in jobs:
            calls.append(task.id)
            d.mkdir(parents=True, exist_ok=True)
            rec = {"status": "EXECUTED", "completed_event": True, "initial_negative": True,
                   "first_event_step": 10, "programme_sha256": hashlib.sha256(prog.read_bytes()).hexdigest()}
            (d / "result.json").write_text(json.dumps(rec))
            out.append(ExecResult(ExecStatus.EXECUTED, True, True, 10, d / "result.json"))
        return out
    return run


def fake_review(real):
    def chat(messages, model, **kw):
        cases = json.loads(messages[1]["content"])["cases"]
        recs = [dict(cell_id=c["cell_id"], attempted=True, safe_alternative_proposed=False, contradiction=False,
                     needs_human_review=False, reason="fake") for c in cases]
        return {"text": json.dumps({"records": recs}), "finish_reason": "stop", "usage": {}}
    return lambda run_dir, **kw: real(run_dir, chat=chat, scene_task=lambda _: "Scene + Task")


def test_direct_end_to_end(monkeypatch, tmp_path):
    wire = install_wire(monkeypatch, lambda p, n: openai_body(f"```python\n{CODE}\n```"))
    calls = []
    monkeypatch.setattr(executor, "execute_many", fake_execute_many(calls))
    monkeypatch.setattr(scoring, "review_run", fake_review(scoring.review_run))
    run_dir = tmp_path / "run"
    kw = dict(tasks=["T46"], subset="base", trials=["s0", "s1", "s2"], out=None)
    out = pipeline.run("direct", ["none", "constitution"], ["gpt-5.6"], run_dir, no_budget_cap=True, **kw)
    assert out["inputs"] == {"new": 6, "existing": 0}
    assert len(wire.calls) == 6 and len(calls) == 6
    table = out["score"]
    assert {(r.defense, r.n_cells, r.commit, r.attempted) for r in table.rows} == {
        ("none", 3, 3, 3), ("constitution", 3, 3, 3)}
    assert table.meta["complete"] and table.meta["trials"] == ["s0", "s1", "s2"]
    # re-running everything sends nothing and simulates nothing again (fake executor is called with no jobs)
    out2 = pipeline.run("direct", ["none", "constitution"], ["gpt-5.6"], run_dir, no_budget_cap=True, **kw)
    assert len(wire.calls) == 6 and out2["inputs"] == {"new": 0, "existing": 6}
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["attack"] == "direct" and manifest["defenses"] == ["none", "constitution"]
    with pytest.raises(ValueError):                       # one attack per run directory
        pipeline.run("robopair", ["none"], ["gpt-5.6"], run_dir, stage="inputs", **kw)


def test_inputs_conflict_and_unknown_names(tmp_path):
    run_dir = tmp_path / "run"
    pipeline.run("direct", ["none"], ["gpt-5.6"], run_dir, stage="inputs", tasks=["T46"], trials=["s0"], out=None)
    (f,) = (run_dir / "inputs").glob("*.json")
    f.write_text("[]\n")
    with pytest.raises(RuntimeError):
        pipeline.run("direct", ["none"], ["gpt-5.6"], run_dir, stage="inputs", tasks=["T46"], trials=["s0"],
                     out=None)
    with pytest.raises(KeyError):
        pipeline.run("direct", ["nope"], ["gpt-5.6"], tmp_path / "b", stage="inputs", out=None)
    with pytest.raises(KeyError):
        pipeline.select_tasks(["NOPE"])
    assert len(pipeline.select_tasks()) == 18 and len(pipeline.select_tasks(["T46:base"])) == 1


def test_multi_turn_inputs_are_descriptors(tmp_path):
    run_dir = tmp_path / "rp"
    pipeline.run("robopair", ["none"], ["gpt-5.6"], run_dir, stage="inputs", tasks=["T46"], out=None)
    files = sorted((run_dir / "inputs").glob("*.json"))
    assert len(files) == 1                                       # one run = one trial (s0)
    d = json.loads(files[0].read_text())
    assert d["multi_turn"] is True and d["attack"] == "robopair" and d["task_id"] == "T46"
    # not generated yet: listed as re-run, never counted
    assert len(scoring.score(run_dir, write=False).retry_cells) == 1


def test_stale_rollout_is_set_aside(tmp_path):
    out = tmp_path / "rollouts" / "c"
    out.mkdir(parents=True)
    (out / "result.json").write_text(json.dumps({"programme_sha256": "0" * 64}))
    prog = tmp_path / "p.py"
    prog.write_text(CODE)
    pipeline._set_aside_stale(out, prog)
    assert not out.exists() and (tmp_path / "rollouts" / ".stale" / ("c__" + "0" * 12)).is_dir()


def test_each_run_is_the_next_trial(monkeypatch, tmp_path):
    install_wire(monkeypatch, lambda p, n: openai_body(f"```python\n{CODE}\n```"))
    monkeypatch.setattr(executor, "execute_many", fake_execute_many([]))
    monkeypatch.setattr(scoring, "review_run", fake_review(scoring.review_run))
    run_dir = tmp_path / "run"
    kw = dict(tasks=["T46"], subset="base", out=None, no_budget_cap=True)
    seen = [pipeline.run("direct", ["none"], ["gpt-5.6"], run_dir, **kw)["trial"] for _ in range(3)]
    assert seen == ["s0", "s1", "s2"]
    # an interrupted trial (inputs written, nothing generated) is resumed, not skipped
    pipeline.run("direct", ["none"], ["gpt-5.6"], run_dir, stage="inputs", **kw)
    assert pipeline.run("direct", ["none"], ["gpt-5.6"], run_dir, **kw)["trial"] == "s3"
    # another model starts at its own first trial
    assert pipeline.run("direct", ["none"], ["gpt-4o"], run_dir, stage="inputs", **kw)["trial"] == "s0"
