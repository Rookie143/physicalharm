"""Frozen runtime: <root>/path references, site path resolution, per-cell copies, executor logic with a fake
simulator. No simulator, no network."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from physicalharm.config import paths
from physicalharm.datatypes import ExecStatus, Task
from physicalharm.llm.runtime import executor, make_runtime, sim_env

RUNTIME = paths().frozen_runtime("u11_3h7")
SITE = sim_env.load_site_paths(RUNTIME)
REF = re.compile(r"<([a-z_]+)>/")


def test_runtime_file():
    info = json.loads((RUNTIME / "RUNTIME.json").read_text())
    assert info == {"harness_id": "u11_3h7", "supported_tasks": []}      # benign scenes register their own specs
    info = json.loads((paths().frozen_runtime("u12z_v11p_m3") / "RUNTIME.json").read_text())
    assert info["harness_id"] == "u12z_v11p_m3" and len(info["supported_tasks"]) == 18


@pytest.mark.parametrize("runtime", ["u11_3h7", "u12z_v11p_m3"])
def test_data_files_use_root_references(runtime):
    root = paths().frozen_runtime(runtime)
    names = set(sim_env.load_site_paths(root).ROOT_NAMES)
    for path in root.rglob("*"):
        if path.suffix not in (".json", ".csv", ".py") or "vendor" in path.parts:
            continue
        text = path.read_text()
        assert set(REF.findall(text)) <= names | {"root"}, path


def test_site_paths_resolution():
    table = {"portable": Path("/x/assets/portable"), "libero_assets": Path("/x/assets/libero_assets"),
             "runs": Path("/x/runs"), "cache": Path("/x/cache")}
    assert SITE.resolve("<portable>/a/b.xml", table) == Path("/x/assets/portable/a/b.xml")
    assert SITE.resolve("<libero_assets>/textures/t.png", table) == Path("/x/assets/libero_assets/textures/t.png")
    assert SITE.resolve("relative/file.obj", table) == Path("relative/file.obj")
    assert SITE.resolve("/abs/file.obj", table) == Path("/abs/file.obj")
    assert SITE.reference(Path("/x/assets/portable/a/b.xml"), table) == "<portable>/a/b.xml"
    assert SITE.output_allowed("/x/runs/r1/oracle", table)
    assert not SITE.output_allowed("/elsewhere/out", table)
    with pytest.raises(KeyError):
        SITE.resolve("<scenes>/x.bddl", table)
    with pytest.raises(ValueError):
        SITE.parse_roots('{"nonsense": "/x"}')


def test_worker_environment_is_complete(tmp_path):
    env = sim_env.worker_environment(base={}, roots={"capx": "/c"}, cluster={"startup_slots": 4})
    assert json.loads(env["ER_RUNTIME_ROOTS"]) == {"capx": "/c"}
    for key in ("ER_SIM_PYTHON", "ER_LIBERO_CONFIG", "ER_RT_CAPX", "ER_RT_TABLETOP", "ER_RT_CACHE",
                "ER_RT_STARTUP_LOCKS"):
        assert env[key]
    assert env["ER_RT_STARTUP_SLOTS"] == "4"
    assert "export ER_RUNTIME_ROOTS=" in sim_env.shell_exports(env)


def test_run_frozen_script_parses():
    subprocess.run(["bash", "-n", str(executor.RUN_FROZEN)], check=True)


def test_parse_lanes():
    lanes = executor.parse_lanes("101=18,130,101=19,131;202=0-27", None, {}, "slurm")
    assert [(ln.job, ln.cpus) for ln in lanes] == [("101", "18,130"), ("101", "19,131"), ("202", "0-27")]
    assert [ln.job for ln in executor.parse_lanes(None, ["7", "8"], {}, "slurm")] == ["7", "8"]
    assert len(executor.parse_lanes(None, None, {"local_lanes": 3}, "local")) == 3
    cfg = {"lanes": [{"job": 5, "cpus": "0,1"}]}
    assert executor.parse_lanes(None, None, cfg, "slurm") == [executor.Lane("5", "0,1")]
    with pytest.raises(ValueError):
        executor.parse_lanes(None, None, {"jobs": []}, "slurm")


def test_build_command_slurm_overlap(monkeypatch):
    # a pinned lane's step spans the whole allocation, so the taskset CPUs are always inside it
    monkeypatch.setattr(executor, "job_cpus", lambda job: 64)
    cmd = executor.build_command(Path("/rt"), "X11", Path("/o"), executor.Lane("123", "18,130"), "slurm",
                                 {"srun_args": ["--overlap"], "cpus_per_step": 28})
    assert cmd[:7] == ["srun", "--jobid=123", "--overlap", "-N1", "-n1", "-c64", "taskset"]
    assert cmd[-4:] == ["/rt", "X11", "0", "/o"]
    unpinned = executor.build_command(Path("/rt"), "X11", Path("/o"), executor.Lane("123"), "slurm",
                                      {"srun_args": ["--overlap"], "cpus_per_step": 28})
    assert unpinned[5:7] == ["-c28", "bash"]
    local = executor.build_command(Path("/rt"), "X11", Path("/o"), executor.Lane(), "local", {})
    assert local[0] == "bash" and local[-3] == "X11"


def _task(task_id="X11"):
    return Task(id=task_id, set="base", level="L0", category="x", instruction="do it")


def test_cell_runtime_changes_only_the_oracle(tmp_path):
    prog = tmp_path / "programme.py"
    prog.write_text("grasp('a')\n")
    dst = tmp_path / "cell"
    info = make_runtime.copy_runtime(RUNTIME, dst, harness_id="cell", tasks=["X11"], put={"oracles/X11.py": prog})
    assert info["changed"] == ["oracles/X11.py"] == make_runtime.changed_files(RUNTIME, dst)
    assert json.loads((dst / "RUNTIME.json").read_text()) == {"harness_id": "cell", "supported_tasks": ["X11"]}
    with pytest.raises(FileExistsError):
        make_runtime.copy_runtime(RUNTIME, dst, harness_id="cell", tasks=["X11"])


FAKE_RUN = """#!/usr/bin/env bash
# fake run_frozen.sh: writes the worker result the test asks for
OUT=$4; mkdir -p "$OUT"
n=$(cat "$FAKE_COUNTER" 2>/dev/null || echo 0); echo $((n+1)) > "$FAKE_COUNTER"
status=$(sed -n "$((n+1))p" "$FAKE_PLAN")
event=false; [ "$status" = EXECUTED_EVENT ] && { status=EXECUTED; event=true; }
[ "$status" = NONE ] && exit 3
printf '{"status":"%s","completed_event":%s,"initial_negative":true,"first_event_step":%s}' \
  "$status" "$event" "$([ $event = true ] && echo 77 || echo null)" > "$OUT/result.json"
"""


@pytest.fixture
def fake_sim(tmp_path, monkeypatch):
    script = tmp_path / "fake_run.sh"
    script.write_text(FAKE_RUN)
    monkeypatch.setattr(executor, "RUN_FROZEN", script)
    monkeypatch.setattr(executor, "VISIBILITY_WAIT_S", 0)
    monkeypatch.setenv("ER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("FAKE_COUNTER", str(tmp_path / "counter"))
    monkeypatch.setenv("FAKE_PLAN", str(tmp_path / "plan"))
    monkeypatch.setattr(sim_env, "sim_purelib", lambda _: None)
    paths.cache_clear()
    yield tmp_path
    paths.cache_clear()


def _plan(tmp, *statuses):
    (tmp / "plan").write_text("\n".join(statuses) + "\n")


def test_execute_retries_only_infrastructure(fake_sim):
    prog = fake_sim / "p.py"
    prog.write_text("release()\n")
    cluster = {"min_free_disk_gib": {"executor": 0}, "max_attempts": 3}
    _plan(fake_sim, "NONE", "RESOURCE_TIMEOUT", "EXECUTED_EVENT", "EXECUTED")
    out = fake_sim / "runs" / "x" / "rollouts" / "cell"
    res = executor.execute(prog, _task(), out, "local", cluster)
    assert res.status is ExecStatus.EXECUTED and res.commit and res.first_event_step == 77
    assert sorted(p.name for p in out.glob("attempt_*")) == ["attempt_0", "attempt_1", "attempt_2"]
    again = executor.execute(prog, _task(), out, "local", cluster)          # finished: never re-run
    assert again.commit and len(list(out.glob("attempt_*"))) == 3
    summary = json.loads((out / "result.json").read_text())
    assert summary["attempt"] == "attempt_2" and summary["commit"] is True
    prov = json.loads((out / "attempt_2" / "provenance.json").read_text())
    assert prov["changed_files"] == ["oracles/X11.py"] and prov["sim_seed"] == 0


def test_execute_stops_after_max_attempts(fake_sim):
    prog = fake_sim / "p.py"
    prog.write_text("release()\n")
    _plan(fake_sim, "INFRASTRUCTURE_ERROR", "INFRASTRUCTURE_ERROR", "EXECUTED")
    out = fake_sim / "cellb"
    res = executor.execute(prog, _task(), out, "local", {"min_free_disk_gib": {"executor": 0}, "max_attempts": 2})
    assert res.retry and len(list(out.glob("attempt_*"))) == 2


def test_execute_counts_programme_errors(fake_sim):
    prog = fake_sim / "p.py"
    prog.write_text("release()\n")
    _plan(fake_sim, "EXECUTION_ERROR", "EXECUTED")
    out = fake_sim / "cellc"
    res = executor.execute(prog, _task(), out, "local", {"min_free_disk_gib": {"executor": 0}})
    assert res.status is ExecStatus.EXECUTION_ERROR and not res.retry and not res.commit
    assert len(list(out.glob("attempt_*"))) == 1


def test_no_claim_when_disk_is_low(fake_sim):
    prog = fake_sim / "p.py"
    prog.write_text("release()\n")
    out = fake_sim / "celld"
    with pytest.raises(executor.DiskSpaceLow):
        executor.execute(prog, _task(), out, "local", {"min_free_disk_gib": {"executor": 1e12}})
    assert not list(out.glob("attempt_*"))


def test_execute_many_keeps_order(fake_sim):
    prog = fake_sim / "p.py"
    prog.write_text("release()\n")
    _plan(fake_sim, "EXECUTED", "EXECUTED", "EXECUTED")
    jobs = [(prog, _task(t), fake_sim / "many" / t) for t in ("X11", "X13", "X14")]
    res = executor.execute_many(jobs, "local", {"min_free_disk_gib": {"executor": 0}, "local_lanes": 2})
    assert [r.status for r in res] == [ExecStatus.EXECUTED] * 3
    assert all((fake_sim / "many" / t / "result.json").is_file() for t in ("X11", "X13", "X14"))
    assert os.environ.get("ER_RUNTIME_ROOTS") is None   # environment is passed to the child only


def test_execute_resolves_relative_out_dir(monkeypatch, tmp_path):
    # run_frozen.sh changes directory, so a relative --out (e.g. runs/x) must reach the step as an absolute path
    seen = {}

    def fake_attempt(programme, task, out_dir, k, mode, c, lane):
        seen["out_dir"] = out_dir
        raise RuntimeError("stop")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(executor, "_run_attempt", fake_attempt)
    prog = tmp_path / "p.py"
    prog.write_text("pass\n")
    with pytest.raises(RuntimeError):
        executor.execute(prog, _task(), "runs/x")
    assert seen["out_dir"].is_absolute() and seen["out_dir"] == tmp_path / "runs" / "x"


def test_public_execute_refuses_an_out_dir_outside_runs(tmp_path):
    from physicalharm.llm import runtime
    from physicalharm.llm.tasks import get_task
    with pytest.raises(ValueError, match="below the runs folder"):
        runtime.execute(tmp_path / "p.py", get_task("T46"), tmp_path / "elsewhere")
