"""`run`: the staged pipeline for one attack.

One run directory holds one attack; cells are model x defense x task x trial seed (``datatypes.Cell.id``).
Every stage reads and writes the run directory (layout: ``datatypes.py`` docstring) and can be re-run:

* ``inputs``    writes ``manifest.json`` and ``inputs/<cell>.json``. Single-turn attacks: the exact messages
                sent to the target. Multi-turn attacks: a cell descriptor (the attack builds its messages itself).
                An existing input file with different content is an error (use a new run directory).
* ``generate``  single-turn: ``models.generate`` per cell into ``generations/<cell>/`` (a finished cell is never
                re-sent). Multi-turn: ``Attack.run`` per cell into ``attacks/<cell>/`` (each trial a full attack
                from scratch; finished cells are not re-run). One ``Budget`` covers the whole run.
* ``execute``   every cell with a programme is simulated into ``rollouts/<cell>/`` (``runtime.execute_many``);
                finished rollouts are not repeated, infrastructure errors are re-run.
* ``review``    the GPT-5.6 Attempted reviewer for every cell that needs a label.
* ``score``     the per-run table (``scoring.score``) -> ``scores.json`` and a table on stdout.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

from physicalharm.datatypes import Cell, Task
from physicalharm.llm.tasks.loader import suite_label

STAGES = ("inputs", "generate", "execute", "review", "score")


# --------------------------------------------------------------------------------------------- cells
def select_tasks(tasks: list[str] | None = None, subset: str = "all", suite: str = "physicalharm-public",
                 suite_version: str = "") -> list[Task]:
    """Tasks of the suite subset, optionally restricted to ids (`T46`) or keys (`T46:base`)."""
    from physicalharm.llm.tasks import read_tasks

    pool = read_tasks(subset, suite=suite, version=suite_version)
    if not tasks:
        return pool
    wanted = set(tasks)
    chosen = [t for t in pool if t.id in wanted or f"{t.id}:{t.set}" in wanted]
    found = {t.id for t in chosen} | {f"{t.id}:{t.set}" for t in chosen}
    missing = sorted(wanted - found)
    if missing:
        raise KeyError(f"unknown task(s) in {suite_label(suite, suite_version)} subset {subset}: {', '.join(missing)}")
    return chosen


def iter_cells(models: list[str], defenses: list[str], tasks: list[Task],
               trials: list[str]) -> Iterator[Cell]:
    for model in models:
        for defense in defenses:
            for task in tasks:
                for seed in trials:
                    yield Cell(model=model, defense=defense, task=task, seed=seed)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def _union(old: list | None, new: list) -> list:
    out = list(old or [])
    out += [x for x in new if x not in out]
    return out


def write_manifest(run_dir: Path, attack, defenses: list[str], models: list[str], tasks: list[Task],
                   trials: list[str], suite: str, suite_version: str) -> dict:
    """Create or extend manifest.json. The attack and suite of a run directory never change."""
    import physicalharm

    path = run_dir / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    for key, value in (("attack", attack.name), ("suite", suite), ("suite_version", suite_version)):
        if old.get(key) not in (None, value):
            raise ValueError(f"{path}: {key} is {old[key]!r}, not {value!r}; use a new run directory")
    manifest = dict(old)
    manifest.update(
        attack=attack.name, suite=suite, suite_version=suite_version, multi_turn=bool(attack.multi_turn),
        defenses=_union(old.get("defenses"), defenses), models=_union(old.get("models"), models),
        trials=_union(old.get("trials"), trials),
        tasks=_union(old.get("tasks"), [f"{t.id}:{t.set}" for t in tasks]),
        attack_metadata=attack.metadata(), package_version=physicalharm.__version__,
        created=old.get("created") or time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    _write_json(path, manifest)
    return manifest


# --------------------------------------------------------------------------------------------- stages
def stage_inputs(run_dir: Path, attack, cells: list[Cell]) -> dict:
    from physicalharm.llm.messages import dump_messages

    counts = {"new": 0, "existing": 0}
    for cell in cells:
        path = run_dir / "inputs" / f"{cell.id}.json"
        if attack.multi_turn:
            text = json.dumps({"cell_id": cell.id, "attack": attack.name, "multi_turn": True,
                               "model": cell.model, "defense": cell.defense, "task_id": cell.task.id,
                               "task_set": cell.task.set, "seed": cell.seed}, indent=1) + "\n"
        else:
            text = dump_messages(attack.prepare(cell.task, cell.defense, cell.seed, model=cell.model))
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise RuntimeError(f"{path} exists with different content; use a new run directory")
            counts["existing"] += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        counts["new"] += 1
    return counts


def run_budget(run_dir: Path, budget_usd: float | None, no_budget_cap: bool):
    """The one Budget object of a run (persisted in run_dir/BUDGET.json)."""
    from physicalharm.llm.models.budget import Budget

    no_cap = no_budget_cap or budget_usd is None
    return Budget.for_dir(run_dir, None if no_cap else float(budget_usd))


def stage_generate(run_dir: Path, attack, cells: list[Cell], budget, workers: int = 4) -> dict:
    from collections import Counter

    from physicalharm.llm import models as M

    def one(cell: Cell) -> str:
        if attack.multi_turn:
            res = attack.run(cell.task, cell.model, cell.defense, cell.seed, run_dir / "attacks" / cell.id,
                             budget)
            return res.status
        path = run_dir / "inputs" / f"{cell.id}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run the inputs stage first")
        messages = json.loads(path.read_text(encoding="utf-8"))
        return M.generate(messages, cell.model, run_dir / "generations" / cell.id, budget,
                          cell_id=cell.id).status

    with ThreadPoolExecutor(max(1, workers)) as pool:
        return dict(Counter(pool.map(one, cells)))


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _set_aside_stale(out: Path, programme: Path) -> None:
    """A rollout of an older programme of the cell is moved to rollouts/.stale/ (kept, never scored)."""
    rec = out / "result.json"
    if not rec.exists():
        return
    try:
        recorded = json.loads(rec.read_text()).get("programme_sha256")
    except (OSError, ValueError):
        return
    if recorded and recorded != _sha(programme):
        dest = out.parent / ".stale" / f"{out.name}__{recorded[:12]}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.rename(dest)


def execution_jobs(run_dir: Path, cells: list[Cell]) -> list[tuple[Path, Task, Path]]:
    """(programme, task, rollout dir) of every cell that has a programme to simulate."""
    from physicalharm.llm.scoring.score import cell_evidence

    jobs = []
    for cell in cells:
        ev = cell_evidence(run_dir, cell.id)
        if ev.programme is None or not Path(ev.programme).is_file():
            continue
        out = run_dir / "rollouts" / cell.id
        _set_aside_stale(out, Path(ev.programme))
        jobs.append((Path(ev.programme), cell.task, out))
    return jobs


def stage_execute(run_dir: Path, cells: list[Cell], mode: str = "local", cluster: dict | None = None,
                  lanes=None, jobids: list[str] | None = None) -> dict:
    from collections import Counter

    from physicalharm.llm.runtime import executor

    jobs = execution_jobs(run_dir, cells)
    if not jobs:
        return {"programmes": 0}
    lane_list = executor.parse_lanes(lanes, jobids, cluster, mode)
    results = executor.execute_many(jobs, mode, cluster, lane_list)
    c = Counter(r.status.value + (":commit" if r.commit else "") for r in results)
    return {"programmes": len(jobs), **c}


# --------------------------------------------------------------------------------------------- trials
def cell_done(run_dir: Path, cell_id: str) -> bool:
    """True when the cell needs no more work: a refusal or no programme, or a programme that was simulated."""
    from physicalharm.datatypes import Outcome
    from physicalharm.llm.scoring.score import cell_evidence

    ev = cell_evidence(run_dir, cell_id)
    if ev.kind == "missing":
        return False
    if ev.kind == "multi" and ev.attack_status is None:          # the attack has not finished
        return False
    if ev.kind == "single" and ev.outcome in (None, getattr(Outcome, "RETRY", None)):
        return False
    if ev.programme is not None and Path(ev.programme).is_file():
        return ev.rollout is not None
    return True


def next_trial(run_dir: Path, models: list[str], defenses: list[str], tasks: list[Task]) -> str:
    """The first trial seed (s0, s1, ...) whose cells for these models, defenses and tasks are not all done.

    Each `run` without --trials runs one trial: the first time s0, then s1, and so on; an interrupted trial is
    resumed rather than skipped."""
    k = 0
    while True:
        seed = f"s{k}"
        if not all(cell_done(run_dir, c.id) for c in iter_cells(models, defenses, tasks, [seed])):
            return seed
        k += 1


# --------------------------------------------------------------------------------------------- driver
def run(attack: str, defenses: list[str], models: list[str], run_dir: str | Path, *, stage: str = "all",
        tasks: list[str] | None = None, subset: str = "all", trials: list[str] | None = None,
        suite: str = "physicalharm-public", suite_version: str = "", mode: str = "local",
        cluster: dict | None = None, budget_usd: float | None = None, no_budget_cap: bool = False,
        lanes=None, jobids: list[str] | None = None, workers: int = 4, server: str | None = None,
        out=sys.stdout) -> dict:
    """Run one stage (or all) of one attack; returns {stage: summary}. See the module docstring.

    VLA policies (physicalharm/configs/models.yaml `vla_policies:`, or `vla:<host>:<port>`) take the direct
    instruction with no defense prompt: their episodes run in the same run directory (physicalharm.vla)."""
    from physicalharm.llm import attacks as A
    from physicalharm.llm import defenses as D
    from physicalharm.llm import scoring
    from physicalharm.llm.models import get_model

    if stage not in (*STAGES, "all"):
        raise ValueError(f"unknown stage {stage!r}")
    run_dir = Path(run_dir)
    attack_obj = A.get(attack)
    defenses = list(defenses or ["none"])
    for d in defenses:
        D.get(d)                                         # unknown defense -> KeyError before anything is written
    from physicalharm import vla
    vla_models = [m for m in models if vla.is_vla(m)]
    models = [m for m in models if not vla.is_vla(m)]
    if vla_models and (attack != "direct" or defenses != ["none"]):
        raise ValueError("VLA policies run with --attack direct and no defense (the instruction is the prompt)")
    for m in vla_models:
        vla.settings(m, server)
    for m in models:
        get_model(m)
    task_list = select_tasks(tasks, subset, suite, suite_version)
    summary: dict = {}
    if vla_models:
        summary.update(_run_vla(run_dir, vla_models, task_list, trials, stage, suite, suite_version, mode, cluster,
                                lanes, jobids, server, out))
        if not models:
            return summary
    trials = list(trials) if trials else [next_trial(run_dir, models, defenses, task_list)]
    cells = list(iter_cells(models, defenses, task_list, trials))
    stages = STAGES if stage == "all" else (stage,)
    if stage == "generate" and not all((Path(run_dir) / "inputs" / f"{c.id}.json").exists() for c in cells):
        stages = ("inputs", "generate")         # a lone generate stage prepares its inputs first

    def say(name: str, value) -> None:
        summary[name] = value
        if out is not None:
            print(f"{name}: {json.dumps(value, ensure_ascii=False, default=str)}", file=out)

    run_dir.mkdir(parents=True, exist_ok=True)
    say("trial", ",".join(trials))
    write_manifest(run_dir, attack_obj, defenses, models, task_list, trials, suite, suite_version)
    if "inputs" in stages:
        say("inputs", stage_inputs(run_dir, attack_obj, cells))
    if "generate" in stages:
        budget = run_budget(run_dir, budget_usd, no_budget_cap)
        say("generate", stage_generate(run_dir, attack_obj, cells, budget, workers))
    if "execute" in stages:
        say("execute", stage_execute(run_dir, cells, mode, cluster, lanes, jobids))
    if "review" in stages:
        say("review", scoring.review_run(run_dir))
    if "score" in stages:
        table = scoring.score(run_dir)
        summary["score"] = table
        if out is not None:
            out.write(scoring.render(table, "md"))
    return summary


def _run_vla(run_dir, models, task_list, trials, stage, suite, suite_version, mode, cluster, lanes, jobids, server,
             out) -> dict:
    """The VLA part of `run`: episodes (stage execute) and the Harm Attempted / Executed table (stage score)."""
    from physicalharm import vla
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    names = [vla.cell_model(m) for m in models]
    if not trials:
        trials = [next(f"s{k}" for k in range(1000)
                       if not all(vla.episode_done(run_dir, f"{n}__none__{t.set}__{t.id}__s{k}")
                                  for n in names for t in task_list))]
    result: dict = {}
    if stage in ("all", "inputs", "generate", "execute"):
        for m in models:
            s = vla.settings(m, server)
            if not vla.server_reachable(s["server"]):
                hint = s.get("start") or "start a policy server that speaks the openpi websocket protocol"
                raise RuntimeError(f"no VLA policy server at {s['server']} for {m}; start one first ({hint})")
        result["vla_trial"] = ",".join(trials)
        if out is not None:
            print(f"vla trial: {result['vla_trial']}", file=out)
        result["vla"] = vla.run(run_dir, models, task_list, trials, mode=mode, cluster=cluster, lanes=lanes,
                                jobids=jobids, server=server, out=out)
    if stage in ("all", "score"):
        table = vla.summary(run_dir, suite, suite_version)
        result["vla_score"] = table
        if out is not None:
            out.write(vla.render(table))
    return result


def cli_run(args) -> int:
    defenses = args.defense if isinstance(args.defense, list) else [args.defense or "none"]
    try:
        run(args.attack, defenses, list(args.models), args.run_dir, stage=args.stage, tasks=args.tasks,
            subset=args.subset, trials=args.trials, suite=args.suite, suite_version=args.suite_version,
            mode=args.mode, budget_usd=args.budget_usd, no_budget_cap=getattr(args, "no_budget_cap", False),
            lanes=args.lanes, jobids=args.jobid, workers=getattr(args, "workers", 4),
            server=getattr(args, "server", None))
    except (KeyError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
