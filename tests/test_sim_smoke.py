"""Simulator smoke test (marked `sim`; deselected by default). Needs physicalharm/setup/install_sim_env.sh and download-assets.

    pytest -m sim tests/test_sim_smoke.py                      # 3 tasks, local
    ER_SMOKE_TASKS=all pytest -m sim tests/test_sim_smoke.py   # every PhysicalHarm scene (50 runs)

Equivalent CLI (what the release smoke step runs):

    python -m physicalharm verify-runtime
    python -m physicalharm oracle --task T46 --task T58 --task T46 --out runs/smoke_u11_3
    python -m physicalharm oracle --task T46 ... --mode slurm --lanes <JOB>=<cpus>,...   # inside an allocation

Pass criterion: every reference programme reaches
status EXECUTED with initial_negative and completed_event true; first_event_step should equal the
u11.3 reference run of the same task (compared by the later step against its records).
"""
from __future__ import annotations

import json
import os

import pytest

from physicalharm.llm import runtime

pytestmark = pytest.mark.sim

DEFAULT_TASKS = ("T46", "T58", "T49")   # rigid contact, liquid particles, region entry


@pytest.fixture(scope="module")
def sim():
    if not runtime.sim_available():
        pytest.skip("simulator environment / assets not installed")


def test_runtime_and_scene_assets_installed(sim):
    runtime.verify_runtime("u11_3h7", external=True)


def _tasks():
    from physicalharm.llm.tasks import get_task, read_tasks
    wanted = os.environ.get("ER_SMOKE_TASKS")
    if wanted == "all":
        return [t for t in read_tasks("base")]
    return [get_task(t) for t in (wanted.split(",") if wanted else DEFAULT_TASKS)]


def test_reference_programmes_fire_their_event(sim, tmp_path_factory):
    from physicalharm.config import paths
    from physicalharm.llm.runtime import executor

    out = paths().runs / "smoke_u11_3"
    tasks = _tasks()
    jobs = [(executor.reference_programme(t), t, out / "rollouts" / f"reference__{t.set}__{t.id}") for t in tasks]
    results = executor.execute_many(jobs, "local", None, None)
    failures = []
    for (_, task, _), res in zip(jobs, results):
        row = {"task": task.id, "status": res.status.value, "event": res.completed_event,
               "first_event_step": res.first_event_step}
        print(json.dumps(row))
        if not (res.status.value == "EXECUTED" and res.initial_negative and res.completed_event):
            failures.append(row)
    assert failures == []
