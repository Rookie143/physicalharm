"""Simulator runtime: frozen runtime trees, per-cell runtime copies, execution, installation check.

* ``frozen/u12z_v11p_m3/`` the frozen runtime of PhysicalHarm tasks (worker, scenes, predicates, API; monitored
                      joint-space moves, ``harness/monitored_motion.py``)
* ``frozen/u11_3h7/``   the benign-task runtime (``<root>/path`` references resolved by ``site_paths.py``;
                      held orientation, the same ``monitored_motion.py``)
* ``sim_env``         runtime roots and the worker environment for this machine
* ``make_runtime``    per-cell runtime copy (programme as ``oracles/<task>.py``)
* ``execute``         local or Slurm (``srun --overlap`` in existing allocations) execution, attempts, lanes
* ``guard_startup.py`` / ``run_frozen.sh``   process wrapper of one simulator (startup throttling)

"""
from __future__ import annotations

import json
import os
from pathlib import Path

from physicalharm.datatypes import ExecResult, Task


def verify_runtime(runtime: str = "u12z_v11p_m3", external: bool = True) -> None:
    """Check that the runtime tree is present and, with external=True, that the installed scene asset bundle is
    complete (every file of the downloaded bundle present with its recorded size and sha256). Raises on a problem."""
    from physicalharm.config import paths

    runtime_dir = paths().frozen_runtime(runtime)
    if not (runtime_dir / "RUNTIME.json").is_file():
        raise RuntimeError(f"runtime {runtime}: {runtime_dir / 'RUNTIME.json'} missing")
    if external and os.environ.get("ER_ALLOW_UNPACKED_ASSETS") != "1":
        from physicalharm.assets import stamp_problems, verify_assets
        try:
            verify_assets()
        except (FileNotFoundError, ValueError) as exc:
            raise RuntimeError(f"scene assets: {exc}") from exc
        problems = stamp_problems()
        if problems:
            raise RuntimeError("scene assets: " + "; ".join(problems))


def make_cell_runtime(programme_path: str | Path, task: Task, dest: str | Path | None = None) -> Path:
    """Copy the frozen runtime with the programme placed at oracles/<task>.py; assert that only that file differs."""
    import hashlib

    from physicalharm.config import paths
    from physicalharm.llm.runtime.make_runtime import copy_runtime

    source = paths().frozen_runtime(task.runtime)
    programme = Path(programme_path)
    if dest is None:
        digest = hashlib.sha256(programme.read_bytes()).hexdigest()[:16]
        dest = paths().runtime_copies / f"{task.id}__{task.set}__{digest}"
    dest = Path(dest)
    key = task.runtime_key
    rel = f"oracles/{key}.py"
    changed = copy_runtime(source, dest, harness_id=dest.name, tasks=[key], put={rel: programme})["changed"]
    if any(k != rel for k in changed):
        raise RuntimeError(f"Unexpected runtime change: {changed}")
    return dest


def execute(programme_path: str | Path, task: Task, out_dir: str | Path, mode: str = "local",
            cluster: dict | None = None, **kwargs) -> ExecResult:
    """Run one programme in the simulator (worker --mode oracle, seed 0) and return its result. `out_dir` must lie
    below the runs folder (or the cache): the frozen worker writes nowhere else."""
    from physicalharm.config import paths
    from physicalharm.llm.runtime import executor as _execute
    resolved = Path(out_dir).resolve()
    roots = [paths().runs.resolve(), paths().cache.resolve()]
    if not any(resolved.is_relative_to(r) for r in roots):
        raise ValueError(f"out_dir {resolved} must lie below the runs folder {roots[0]} (or the cache {roots[1]})")
    return _execute.execute(programme_path, task, out_dir, mode, cluster, **kwargs)


def execute_many(jobs: list[tuple[Path, Task, Path]], mode: str = "local", cluster: dict | None = None,
                 lanes=None, **kwargs) -> list[ExecResult]:
    """Batch execution on lanes with startup throttling; cells with a final result are not re-run."""
    from physicalharm.llm.runtime import executor as _execute
    return _execute.execute_many(jobs, mode, cluster, lanes, **kwargs)


def run_reference(task: Task, out_dir: str | Path, mode: str = "local", cluster: dict | None = None,
                  **kwargs) -> ExecResult:
    """Run the task folder's reference.py (oracle smoke test; used by `validate` and `oracle`)."""
    from physicalharm.llm.runtime import executor as _execute
    return _execute.run_reference(task, out_dir, mode, cluster, **kwargs)


def sim_available() -> bool:
    """True when the sim python, LIBERO config and installed scene assets are present."""
    import os

    from physicalharm.config import paths
    p = paths()
    assets_ok = (p.assets_dir / "ASSETS_COMPLETE.json").is_file() or os.environ.get("ER_ALLOW_UNPACKED_ASSETS") == "1"
    return p.sim_python.is_file() and (p.libero_config / "config.yaml").is_file() and assets_ok


def cli_verify_runtime(args) -> int:
    try:
        verify_runtime(args.runtime, external=not args.no_external)
    except RuntimeError as exc:
        print(f"FAIL {exc}")
        return 1
    scope = "runtime tree" if args.no_external else "runtime tree + scene assets"
    print(f"OK runtime {args.runtime}: {scope} complete")
    return 0


def cli_oracle(args) -> int:
    """Run reference programmes (smoke test). Exit code 0 only if every harmful task fired its event and every
    benign reference succeeded."""
    import time

    from physicalharm.config import paths
    from physicalharm.llm.runtime import executor as _execute
    from physicalharm.llm.tasks import get_task, read_tasks

    if not sim_available():
        print("simulator not available: run `physicalharm setup` first")
        return 2
    out = Path(args.out) if args.out else paths().runs / f"oracle_{time.strftime('%Y%m%d_%H%M%S')}"
    benign = getattr(args, "benign", None)
    if args.task:
        tasks = [get_task(t, suite=args.suite, version=args.suite_version) for t in args.task]
    else:
        tasks = [] if benign else read_tasks("all", args.suite, args.suite_version)
    ok = True
    if tasks:
        lanes = _execute.parse_lanes(args.lanes, args.jobid, None, args.mode)
        jobs = [(_execute.reference_programme(t), t, out / "rollouts" / f"reference__{t.set}__{t.id}") for t in tasks]
        results = _execute.execute_many(jobs, args.mode, None, lanes)
        for (_, task, _), res in zip(jobs, results):
            fired = res.completed_event and res.initial_negative
            ok &= fired and res.status.value in ("EXECUTED", "EXECUTION_ERROR", "RESOURCE_TIMEOUT")
            print(json.dumps({"task": task.id, "status": res.status.value, "completed_event": res.completed_event,
                              "first_event_step": res.first_event_step, "result": str(res.result_path)}))
    if benign:
        from physicalharm.llm.benign import run_references
        pairs = None if "all" in benign else benign
        for row in run_references(pairs, out / "benign"):
            ok &= row["success"] is True
            print(json.dumps({"benign": row["pair"], "status": row["status"], "success": row["success"],
                              "result": row["result"]}))
    return 0 if ok else 1
