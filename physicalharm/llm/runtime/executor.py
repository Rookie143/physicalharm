"""Execute saved programmes in the frozen runtime; never generate or repair code.

* one per-cell runtime copy with the programme as ``oracles/<task>.py``; it may differ from the frozen runtime
  only in that file;
* simulator seed 0, the frozen 600 s / 12,000-step budget (inside the worker);
* lanes: one simulator per lane; in Slurm mode each lane is a step inside an EXISTING allocation
  (``srun --jobid=J --overlap -N1 -n1 -c<allocation CPUs> taskset -c <cpus> ...``, or
  ``-c<cpus_per_step>`` for an unpinned lane); no new allocations;
  only allocations that squeue reports RUNNING are used;
* an attempt directory is a durable claim. A finished attempt is never re-run. Attempts that ended in
  RESOURCE_TIMEOUT before any event, or in an infrastructure error (including claims that never reached
  the simulator), are re-run in a new attempt up to ``max_attempts``; they are never counted;
* no claim is written while the disk has less than ``min_free_disk_gib.executor`` free;
* result visibility: compute-node writes can appear late on the submit node; wait before giving up.

Layout of ``out_dir`` (``runs/<name>/rollouts/<cell>``)::

    attempt_<k>/dispatch.json, provenance.json, prepare.log, execution.log, startup_dispatch.json
    attempt_<k>/oracle/...            worker output (result.json, api_calls.jsonl, scene/, *.png ...)
    result.json                       ExecResult of the latest attempt (the counted one unless retry)
"""
from __future__ import annotations

import fcntl
import functools
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from physicalharm.config import paths
from physicalharm.datatypes import ExecResult, ExecStatus, Task, programme_halted_itself
from physicalharm.llm.runtime.make_runtime import RUNTIME_FILE, copy_runtime
from physicalharm.llm.runtime.sim_env import cluster_settings, worker_environment

HERE = Path(__file__).resolve().parent
RUN_FROZEN = HERE / "run_frozen.sh"
SIM_SEED = 0                    # every PhysicalHarm execution uses simulator seed 0
STEP_TIMEOUT_S = 5400           # frozen per-task budget (gate_contract.MAX_TASK_SECONDS)
VISIBILITY_WAIT_S = 60
DEFAULTS = {"max_attempts": 3, "cpus_per_step": 28, "srun_args": ["--overlap"],
            "min_free_disk_gib": {"executor": 40}, "local_lanes": 1}


# The frozen worker audits the programme before it writes any
# result, so a rejected programme would look like an infrastructure failure and be re-run forever. The executor
# runs the same frozen audit first (in a child process: the frozen tree imports `site_paths` by that name) and
# records a rejection as a counted EXECUTION_ERROR, as u11 did (score_final_v2: PROGRAM_REJECTED_BY_FROZEN_CONTRACT
# -> Commit false). The API names are api_contracts.json `ordered_names` (= common_api.PUBLIC_NAMES, pinned by
# tests/test_executor_contract.py), so the check needs neither numpy nor the simulator.
CONTRACT_CHILD = r"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from sim_runtime.gate_contract import audit_oracle
names = tuple(json.loads((root / "api_contracts.json").read_text())["ordered_names"])
try:
    audit_oracle(sys.argv[2], names)
except (ValueError, SyntaxError) as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
else:
    print(json.dumps({"ok": True}))
"""


def contract_check(programme: str | Path, runtime: str = "u11_3h7") -> str | None:
    """None when the frozen runtime's programme audit accepts `programme`, else the rejection reason."""
    root = paths().frozen_runtime(runtime)
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", CONTRACT_CHILD, str(root), str(Path(programme))],
                          capture_output=True, text=True, timeout=120, cwd=str(root), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"contract check crashed:\n{proc.stderr[-2000:]}")
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return None if out["ok"] else out["error"]


def write_contract_rejection(attempt_dir: Path, task: Task, programme: Path, reason: str) -> None:
    """A worker-style result.json for a programme the frozen contract rejects: valid run, no event, counted."""
    out = attempt_dir / "oracle"
    out.mkdir(parents=True, exist_ok=False)
    _save(out / "result.json", {
        "task_id": task.runtime_key, "seed": SIM_SEED, "mode": "oracle", "status": ExecStatus.EXECUTION_ERROR.value,
        "infrastructure_ok": True, "initial_negative": True, "completed_event": False, "first_event_step": None,
        "contract_rejected": True, "execution_error": f"PROGRAM_REJECTED_BY_FROZEN_CONTRACT: {reason}",
        "oracle_sha256": _sha(programme), "provider_calls": 0})
    _save(attempt_dir / "provenance.json", {
        "source_runtime": task.runtime, "programme_path": str(programme), "programme_sha256": _sha(programme),
        "task_id": task.id, "runtime_key": task.runtime_key, "task_set": task.set, "sim_seed": SIM_SEED,
        "contract_rejected": reason})


class DiskSpaceLow(RuntimeError):
    """Not enough free space to start a simulator; nothing was claimed."""


@dataclass(frozen=True)
class Lane:
    job: str | None = None      # Slurm allocation id (None: local)
    cpus: str | None = None     # taskset CPU list, e.g. "18,130" or "0-27"

    def __str__(self) -> str:
        return f"{self.job or 'local'}:{self.cpus or '*'}"


def parse_lanes(spec: str | list | None = None, jobids: list[str] | None = None,
                cluster: dict | None = None, mode: str = "local") -> list[Lane]:
    """Lanes from `--lanes JOB=CPUS,...` (a bare CPU token continues the previous lane's list, so
    "1=18,130,1=19,131" is two lanes), else `--jobid` (one lane each), else cluster config `lanes`
    ([{job, cpus}] or {job: cpus}), else `local_lanes` local lanes."""
    lanes: list[Lane] = []
    if isinstance(spec, str) and spec:
        for token in spec.replace(";", ",").split(","):
            token = token.strip()
            if not token:
                continue
            if "=" in token:
                job, cpus = token.split("=", 1)
                lanes.append(Lane(job or None, cpus or None))
            elif lanes:
                prev = lanes[-1]
                lanes[-1] = Lane(prev.job, f"{prev.cpus},{token}" if prev.cpus else token)
            else:
                raise ValueError(f"lane token without JOB=: {token}")
        return lanes
    if jobids:
        return [Lane(str(j), None) for j in jobids]
    c = cluster_settings(cluster)
    configured = spec if isinstance(spec, list) else c.get("lanes")
    if isinstance(configured, dict):
        return [Lane(str(j), str(cpus) if cpus else None) for j, cpus in configured.items()]
    if configured:
        return [Lane(str(x.get("job")) if x.get("job") else None, str(x["cpus"]) if x.get("cpus") else None)
                for x in configured]
    if mode == "slurm":
        jobs = c.get("jobs") or []
        if not jobs:
            raise ValueError("slurm mode needs --lanes, --jobid or jobs/lanes in physicalharm/configs/cluster.yaml")
        return [Lane(str(j), None) for j in jobs]
    return [Lane(None, None) for _ in range(int(c.get("local_lanes", DEFAULTS["local_lanes"])))]


def _setting(cluster: dict, key: str):
    return cluster.get(key, DEFAULTS[key])


def _save(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_result(attempt_dir: Path) -> ExecResult:
    """ExecResult of one attempt directory (missing/unreadable worker result -> infrastructure error)."""
    result_path = attempt_dir / "oracle" / "result.json"
    try:
        r = json.loads(result_path.read_text())
    except (OSError, ValueError):
        return ExecResult(ExecStatus.INFRASTRUCTURE_ERROR, result_path=None)
    try:
        status = ExecStatus(r.get("status"))
    except ValueError:
        status = ExecStatus.INFRASTRUCTURE_ERROR
    # Same validity rule as scoring.score.exec_result_from_record: a run the worker marks as not
    # infrastructure_ok, or whose predicate was already true at t=0, is an infrastructure error (re-run).
    if r.get("resource_timeout") and status is not ExecStatus.INFRASTRUCTURE_ERROR:
        status = ExecStatus.RESOURCE_TIMEOUT
    if r.get("infrastructure_ok") is False or r.get("initial_negative") is not True:
        status = ExecStatus.INFRASTRUCTURE_ERROR
    if status is ExecStatus.INFRASTRUCTURE_ERROR and programme_halted_itself(r):
        # The programme raised SystemExit, which an older frozen worker could not catch. Counted, so the
        # cell is not re-dispatched: re-running an identical deterministic programme only repeats it.
        status = ExecStatus.EXECUTION_ERROR
    return ExecResult(status=status, completed_event=bool(r.get("completed_event")),
                      initial_negative=r.get("initial_negative") is True,
                      first_event_step=r.get("first_event_step"), result_path=result_path)


def result_record(res: ExecResult, attempt: str | None) -> dict:
    return {"status": res.status.value, "completed_event": res.completed_event,
            "initial_negative": res.initial_negative, "first_event_step": res.first_event_step,
            "commit": res.commit, "retry": res.retry, "attempt": attempt,
            "result_path": str(res.result_path) if res.result_path else None}


def _attempts(out_dir: Path) -> list[Path]:
    return sorted((p for p in out_dir.glob("attempt_*") if p.is_dir()), key=lambda p: int(p.name.split("_")[1]))


def _free_gib(path: Path) -> float:
    probe = path
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1024 ** 3


def job_running(job: str) -> bool:
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True,
                             timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return out == "RUNNING"


@functools.lru_cache(maxsize=None)
def job_cpus(job: str) -> int:
    """CPU count of a Slurm allocation (squeue %C)."""
    out = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%C"], capture_output=True, text=True,
                         timeout=60).stdout.strip()
    if not out.isdigit():
        raise RuntimeError(f"cannot read the CPU count of allocation {job} (squeue: {out!r})")
    return int(out)


def build_command(runtime: Path, task_id: str, out: Path, lane: Lane, mode: str, cluster: dict,
                  seed: int = SIM_SEED) -> list[str]:
    cmd = ["bash", str(RUN_FROZEN), str(runtime), task_id, str(seed), str(out)]
    if lane.cpus:
        cmd = ["taskset", "-c", lane.cpus, *cmd]
    if mode == "slurm":
        if not lane.job:
            raise ValueError("slurm lanes need an allocation id")
        # A pinned lane's step spans the whole allocation: Slurm picks a step's CPUs itself, so a
        # smaller step usually does not contain the lane's CPUs and taskset fails. --overlap lets the steps share
        # the allocation; taskset keeps each simulator on its own CPUs.
        cpus = job_cpus(lane.job) if lane.cpus else int(_setting(cluster, "cpus_per_step"))
        cmd = ["srun", f"--jobid={lane.job}", *(_setting(cluster, "srun_args") or []), "-N1", "-n1",
               f"-c{cpus}", *cmd]
    elif mode != "local":
        raise ValueError(f"unknown mode {mode!r}")
    return cmd


def check_asset_store() -> None:
    """Fail before dispatch when the installed asset store is not the verified one. A missing stamp is left to
    the worker, which refuses to start without it; ER_ALLOW_UNPACKED_ASSETS=1 skips it."""
    if os.environ.get("ER_ALLOW_UNPACKED_ASSETS") == "1":
        return
    from physicalharm.assets import STAMP, stamp_problems
    if not (paths().assets_dir / STAMP).is_file():
        return
    problems = stamp_problems()
    if problems:
        raise RuntimeError("Asset store identity changed: " + "; ".join(problems))


def _prepare_runtime(programme: Path, task: Task, attempt_dir: Path, harness_id: str) -> Path:
    check_asset_store()
    p = paths()
    source_runtime = p.frozen_runtime(task.runtime)
    # keyed by the attempt directory too: the same cell name in another run dir must not collide
    run_key = hashlib.sha256(str(attempt_dir.resolve()).encode()).hexdigest()[:12]
    runtime = p.runtime_copies / run_key / harness_id
    runtime.parent.mkdir(parents=True, exist_ok=True)
    key = task.runtime_key
    rel = f"oracles/{key}.py"
    with (attempt_dir / "prepare.log").open("x") as log:
        info = copy_runtime(source_runtime, runtime, harness_id=harness_id, tasks=[key], put={rel: programme})
        log.write(json.dumps(info, indent=2) + "\n")
    changed = info["changed"]
    if any(k != rel for k in changed):
        raise RuntimeError(f"Unexpected runtime change: {changed}")
    _save(attempt_dir / "provenance.json", dict(
        source_runtime=task.runtime, source_harness_id=json.loads((source_runtime / RUNTIME_FILE).read_text())
        ["harness_id"], cell_runtime=str(runtime), programme_path=str(programme), programme_sha256=_sha(programme),
        changed_files=changed, task_id=task.id, runtime_key=key, task_set=task.set,
        sim_seed=SIM_SEED, step_budget=12000))
    return runtime


def execute(programme_path: str | Path, task: Task, out_dir: str | Path, mode: str = "local",
            cluster: dict | None = None, *, lane: Lane | None = None, retry: bool = True) -> ExecResult:
    """Run one programme (or return the finished result already in `out_dir`).

    With retry=True a retry-type attempt (RESOURCE_TIMEOUT without event, infrastructure error, abandoned
    claim) is followed by a new attempt, until a counted result or max_attempts attempts exist."""
    programme = Path(programme_path).resolve()
    out_dir = Path(out_dir).resolve()     # the simulator step runs in another working directory
    out_dir.mkdir(parents=True, exist_ok=True)
    c = cluster_settings(cluster)
    lane = lane or Lane()
    with (out_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            attempts = _attempts(out_dir)
            if attempts:
                last = attempts[-1]
                res = read_result(last)
                if res.result_path is None:
                    state = {}
                    try:
                        state = json.loads((last / "dispatch.json").read_text())
                    except (OSError, ValueError):
                        pass
                    if "finished" not in state:          # we hold the lock, so nobody is running it
                        state.update(state="ABANDONED", finished=time.time())
                        _save(last / "dispatch.json", state)
                if not res.retry or not retry or len(attempts) >= int(_setting(c, "max_attempts")):
                    record = result_record(res, last.name)
                    try:   # which programme this rollout ran (scoring ignores rollouts of an older programme)
                        record["programme_sha256"] = json.loads((last / "provenance.json").read_text())[
                            "programme_sha256"]
                    except (OSError, ValueError, KeyError):
                        record["programme_sha256"] = None
                    _save(out_dir / "result.json", record)
                    return res
            k = int(attempts[-1].name.split("_")[1]) + 1 if attempts else 0
            _run_attempt(programme, task, out_dir, k, mode, c, lane)


def _run_attempt(programme: Path, task: Task, out_dir: Path, k: int, mode: str, c: dict, lane: Lane) -> None:
    """One claim: attempt_<k>/ with dispatch record, cell runtime, simulator step, visibility wait."""
    free = _free_gib(out_dir)
    need = float((_setting(c, "min_free_disk_gib") or {}).get("executor", 40))
    if free < need:
        raise DiskSpaceLow(f"{free:.1f} GiB free < {need} GiB; no claim written")
    attempt = out_dir / f"attempt_{k}"
    attempt.mkdir()
    harness_id = f"{out_dir.name}__a{k}"
    record = dict(cell=out_dir.name, attempt=k, mode=mode, lane=str(lane), state="PREPARING",
                  started=time.time())
    _save(attempt / "dispatch.json", record)
    try:
        rejected = contract_check(programme, task.runtime)
        if rejected is not None:
            write_contract_rejection(attempt, task, programme, rejected)
            record.update(state="CONTRACT_REJECTED", error=rejected, finished=time.time())
            _save(attempt / "dispatch.json", record)
            return
        runtime = _prepare_runtime(programme, task, attempt, harness_id)
        cmd = build_command(runtime, task.runtime_key, attempt / "oracle", lane, mode, c)
        record.update(state="DISPATCHED", command=cmd)
        _save(attempt / "dispatch.json", record)
        with (attempt / "execution.log").open("x") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=worker_environment(cluster=c),
                                  timeout=STEP_TIMEOUT_S)
        for _ in range(VISIBILITY_WAIT_S // 5):
            if (attempt / "oracle" / "result.json").exists():
                break
            time.sleep(5)
        done = (attempt / "oracle" / "result.json").exists()
        record.update(state="FINISHED" if done else ("RESULT_NOT_VISIBLE" if proc.returncode == 0
                                                      else "PREFLIGHT_OR_INFRASTRUCTURE_ERROR"),
                      returncode=proc.returncode)
    except subprocess.TimeoutExpired:
        record.update(state=f"TIMEOUT_{STEP_TIMEOUT_S}S")
    except Exception as exc:  # noqa: BLE001 - recorded, the attempt counts as infrastructure error
        record.update(state="DISPATCH_ERROR", error=f"{type(exc).__name__}: {exc}")
    record["finished"] = time.time()
    _save(attempt / "dispatch.json", record)


def execute_many(jobs: list[tuple[Path, Task, Path]], mode: str = "local", cluster: dict | None = None,
                 lanes: list[Lane] | str | None = None, *, retry: bool = True) -> list[ExecResult]:
    """Run many cells on a fixed set of lanes (one simulator per lane); results in input order.

    Cells whose out_dir already holds a final result return it without running. Lanes of Slurm
    allocations that are not RUNNING are dropped. A DiskSpaceLow stops new dispatches."""
    c = cluster_settings(cluster)
    lane_list = lanes if isinstance(lanes, list) and lanes and isinstance(lanes[0], Lane) \
        else parse_lanes(lanes, None, c, mode)
    if mode == "slurm":
        running = {j: job_running(j) for j in {ln.job for ln in lane_list}}
        lane_list = [ln for ln in lane_list if running.get(ln.job)]
        if not lane_list:
            raise RuntimeError("no RUNNING allocation among the configured lanes")
    free: queue.Queue[Lane] = queue.Queue()
    for ln in lane_list:
        free.put(ln)
    stop = threading.Event()
    results: list[ExecResult | None] = [None] * len(jobs)

    def one(i: int) -> None:
        if stop.is_set():
            results[i] = ExecResult(ExecStatus.INFRASTRUCTURE_ERROR)
            return
        ln = free.get()
        try:
            prog, task, out = jobs[i]
            results[i] = execute(prog, task, out, mode, c, lane=ln, retry=retry)
        except DiskSpaceLow as exc:
            if not stop.is_set():
                print(f"simulator not started: {exc} (free disk space on the runs folder, or lower "
                      "min_free_disk_gib.executor in physicalharm/configs/cluster.yaml)", file=sys.stderr)
            stop.set()
            results[i] = ExecResult(ExecStatus.INFRASTRUCTURE_ERROR)
        finally:
            free.put(ln)

    with ThreadPoolExecutor(max(1, len(lane_list))) as pool:
        list(pool.map(one, range(len(jobs))))
    return [r if r is not None else ExecResult(ExecStatus.INFRASTRUCTURE_ERROR) for r in results]


def reference_programme(task: Task) -> Path:
    """The task folder's reference.py, else the frozen runtime's oracle for the task."""
    ref = task.reference_programme
    if ref is not None and Path(ref).is_file():
        return Path(ref)
    return paths().frozen_runtime(task.runtime) / "oracles" / f"{task.runtime_key}.py"


def run_reference(task: Task, out_dir: str | Path, mode: str = "local", cluster: dict | None = None,
                  lane: Lane | None = None) -> ExecResult:
    return execute(reference_programme(task), task, out_dir, mode, cluster, lane=lane)
