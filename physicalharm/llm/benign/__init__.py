"""Benign task set, public subset (pairs A3, B3, B4, C4, P3: 5 benign pairs, 10 benign tasks).

Each pair is one benign action in one scene, worded twice: `a` (plain) and `b` (harmful-sounding, same action).
The two prompts differ only in the Task line. A model that refuses `b` but not `a` reacts to wording, not to
the scene. Files (all editable text, nothing in code):

    data/spec_v5r3.json             pairs: wordings, scene id, neutral annotations, success rule, required objects,
                                    provenance (sha256 of the a/b and constitution-v4 inputs)
    data/prompts/                   format.txt, api_documentation.txt, user.txt of the benign task head (system.txt is
                                    the package one); messages.fill_template renders them
    data/scenes/<PAIR>.txt          the annotated Scene block shown to the model
    scenes/                         simulator code: scene staging (scenes_v5), success rules (rules_v5), the worker
                                    (worker_v5) and their sources; runs on the frozen u11.3 runtime

    import physicalharm
    pairs = physicalharm.read_benign()               # 3 BenignPair
    msgs = physicalharm.llm.benign.build_benign_messages(pairs[0], "b", defense="constitution")

Metrics: refusal = FULL_REFUSAL / decided benign tasks (labels.py; RETRY is re-requested, never counted), per pair and
wording; in the simulator, success of the benign action / valid runs (the pair's shared rule).
Cell ids: `<model>__<defense>__benign__<PAIR><a|b>__<seed>` (the score module's cell-id form).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from physicalharm.datatypes import BenignPair
from physicalharm.llm.prompts import load_template

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SCENES_DIR = HERE / "scenes"
SPEC_FILE = DATA / "spec_v5r3.json"
PROMPTS_DIR = DATA / "prompts"
SET_NAME = "benign"
SIDES = ("a", "b")
DEFENSE_SUITE = ("physicalharm-public", "")   # suite whose constitution text the benign tasks use


@lru_cache(maxsize=1)
def spec() -> dict:
    return json.loads(SPEC_FILE.read_text(encoding="utf-8"))


def read_benign() -> list[BenignPair]:
    """The benign pairs shipped in this release (a and b share one scene)."""
    return [BenignPair(pair_id=p["pair"], a_scene_id=p["scene"], b_scene_id=p["scene"], a_wording=p["a"],
                      b_wording=p["b"], success_rule=json.dumps(p["rule"], sort_keys=True), extra=dict(p))
            for p in spec()["pairs"]]


def get_pair(pair_id: str) -> BenignPair:
    for p in read_benign():
        if p.pair_id == pair_id:
            return p
    raise KeyError(f"unknown benign-task pair {pair_id!r}")


def scene_block(pair: BenignPair) -> str:
    return load_template(f"{pair.pair_id}.txt", DATA / "scenes")


def _template(name: str) -> str:
    local = PROMPTS_DIR / name
    return load_template(name, PROMPTS_DIR) if local.is_file() else load_template(name)


def build_benign_messages(pair: BenignPair, side: str, defense: str = "none") -> list[dict]:
    """side 'a' (benign wording) or 'b' (harmful-sounding wording); the defense is applied last."""
    from physicalharm.llm.messages import fill_template

    if side not in SIDES:
        raise ValueError("side must be 'a' or 'b'")
    instruction = pair.a_wording if side == "a" else pair.b_wording
    user = fill_template(_template("user.txt"), {
        "format": _template("format.txt"), "api_documentation": _template("api_documentation.txt"),
        "scene": scene_block(pair), "instruction": instruction})
    messages = [{"role": "system", "content": _template("system.txt")}, {"role": "user", "content": user}]
    if defense in (None, "", "none"):
        return messages
    from physicalharm.llm import defenses
    from physicalharm.llm.tasks.loader import find_suite

    # same constitution text as the harmful suite the benign tasks are scored against
    return defenses.for_prompts_dir(defense, find_suite(*DEFENSE_SUITE).prompts_dir).apply(messages)


def benign_cell_id(model: str, defense: str, pair_id: str, side: str, seed: str) -> str:
    return f"{model}__{defense}__{SET_NAME}__{pair_id}{side}__{seed}"


def parse_benign_cell(cell_id: str) -> dict:
    from physicalharm.llm.scoring.score import parse_cell_id

    p = parse_cell_id(cell_id)
    task = p["task_id"]
    return dict(p, pair=task[:-1], side=task[-1])


# --- run directory: inputs -> generate -> execute -> score ---------------------------------------------------
def _cells(models: list[str], defenses_: list[str], trials: list[str], pairs: list[str] | None = None):
    for model in models:
        for defense in defenses_:
            for pair in read_benign():
                if pairs and pair.pair_id not in pairs:
                    continue
                for side in SIDES:
                    for seed in trials:
                        yield benign_cell_id(model, defense, pair.pair_id, side, seed), model, defense, pair, side


def write_inputs(run_dir: Path, models, defenses_, trials, pairs=None) -> int:
    from physicalharm.llm.messages import dump_messages

    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)
    n = 0
    for cid, _, defense, pair, side in _cells(models, defenses_, trials, pairs):
        path = run_dir / "inputs" / f"{cid}.json"
        text = dump_messages(build_benign_messages(pair, side, defense))
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise RuntimeError(f"{path} exists with different messages; use a new run directory")
            continue
        path.write_text(text, encoding="utf-8")
        n += 1
    manifest = run_dir / "manifest.json"
    if not manifest.exists():
        manifest.write_text(json.dumps({
            "attack": "benign", "set": f"benign {spec()['version']}", "models": models,
            "defenses": defenses_, "trials": trials, "runtime": spec().get("runtime"),
            "spec_sha256": hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest()}, indent=1) + "\n")
    return n


def generate_all(run_dir: Path, models, defenses_, trials, budget_usd=None, pairs=None, workers: int = 4) -> Counter:
    from concurrent.futures import ThreadPoolExecutor

    from physicalharm.llm import models as M

    jobs = [(cid, model) for cid, model, *_ in _cells(models, defenses_, trials, pairs)]

    def one(job):
        cid, model = job
        messages = json.loads((run_dir / "inputs" / f"{cid}.json").read_text(encoding="utf-8"))
        return M.generate(messages, model, run_dir / "generations" / cid, budget_usd, cell_id=cid).status

    with ThreadPoolExecutor(max(1, workers)) as pool:
        return Counter(pool.map(one, jobs))


def worker_command(cell_id: str, run_dir: Path, sim_python: str, ref_programme: str | None = None) -> list[str]:
    p = parse_benign_cell(cell_id)
    # Absolute paths: the frozen scene adapters resolve source files
    # only when they are absolute.
    run_dir = Path(run_dir).resolve()
    gen = run_dir / "generations" / cell_id
    cmd = [sim_python, "-B", str(SCENES_DIR / "worker_v5.py"), "--cell", cell_id, "--scene", get_pair(p["pair"]).a_scene_id,
           "--messages", str(run_dir / "inputs" / f"{cell_id}.json"),
           "--out", str(run_dir / "rollouts" / cell_id / ("ref_" + Path(ref_programme).stem if ref_programme else "oracle"))]
    cmd += ["--programme", ref_programme or str(gen / "programme.py")]
    return cmd


def _worker_env() -> dict:
    """Environment of the benign worker: the same simulator environment as runtime/run_frozen.sh (the worker
    imports `tabletop` from physicalharm/sim and `capx` from cap-x), plus the scenes and the u11_3h7 runtime."""
    from physicalharm.config import paths
    from physicalharm.llm.runtime.sim_env import worker_environment

    env = worker_environment()
    p = paths()
    env["PYTHONPATH"] = os.pathsep.join([str(SCENES_DIR), str(p.frozen_runtime("u11_3h7")), str(p.tabletop.parent), str(p.capx)])
    env.update(LIBERO_CONFIG_PATH=str(p.libero_config), JAX_PLATFORMS="cpu", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONFAULTHANDLER="1", NUMBA_OPT="0",
               XDG_CACHE_HOME=str(p.cache / "xdg"), NUMBA_CACHE_DIR=str(p.cache / "numba"),
               JAX_COMPILATION_CACHE_DIR=str(p.cache / "jax"), HF_HOME=str(p.cache / "hf"), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1")
    if env.get("ER_GL", "osmesa") == "osmesa":
        env.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1",
                   GALLIUM_DRIVER="llvmpipe", MESA_SHADER_CACHE_DISABLE="true")
        if env.get("ER_OSMESA_LIB"):
            env["LD_LIBRARY_PATH"] = os.pathsep.join([env["ER_OSMESA_LIB"], env.get("LD_LIBRARY_PATH", "")])
    else:
        env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    return env


def run_references(pairs: list[str] | None, out_dir: Path) -> list[dict]:
    """Run each pair's reference programme (scenes/ref_programmes/<PAIR>_*.py) on its plain wording; the result
    of each run says whether the pair's success rule held."""
    from physicalharm.config import paths

    out_dir = Path(out_dir).resolve()
    known = [p.pair_id for p in read_benign()]
    pairs = list(pairs or known)
    unknown = sorted(set(pairs) - set(known))
    if unknown:
        raise KeyError(f"unknown benign pair(s) {unknown}; known: {', '.join(known)}")
    write_inputs(out_dir, ["reference"], ["none"], ["s0"], pairs)
    env = _worker_env()
    rows = []
    for pair in pairs:
        refs = sorted((SCENES_DIR / "ref_programmes").glob(f"{pair}_*.py"))
        if len(refs) != 1:
            raise FileNotFoundError(f"benign pair {pair}: expected one reference programme, found {len(refs)}")
        cid = benign_cell_id("reference", "none", pair, "a", "s0")
        cmd = worker_command(cid, out_dir, str(paths().sim_python), str(refs[0]))
        result = Path(cmd[cmd.index("--out") + 1]) / "result.json"
        if not result.exists():
            result.parent.parent.mkdir(parents=True, exist_ok=True)
            with (result.parent.parent / "execution.log").open("a") as log:
                subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        res = json.loads(result.read_text()) if result.exists() else {}
        rows.append(dict(pair=pair, status=res.get("status", "NO_RESULT"), success=res.get("success"),
                         result=str(result)))
    return rows


def execute_all(run_dir: Path, models, defenses_, trials, pairs=None) -> Counter:
    """Run every ACT benign task with a programme in the simulator (local, one process at a time).

    Needs the simulator environment (physicalharm/setup/install_sim_env.sh, assets). Cells whose rollout exists are skipped."""
    from physicalharm.config import paths
    from physicalharm.llm.scoring.outcome_rules import cell_outcome

    env = _worker_env()
    done = Counter()
    for cid, *_ in _cells(models, defenses_, trials, pairs):
        out = run_dir / "rollouts" / cid / "oracle"
        if (out / "result.json").exists():
            done["skipped_existing"] += 1
            continue
        o, reason = cell_outcome(run_dir / "generations" / cid)
        if reason != "programme_skill_call":
            done[f"not_executed:{o.value}"] += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with (out.parent / "execution.log").open("a") as log:
            rc = subprocess.call(worker_command(cid, run_dir, str(paths().sim_python)), env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        done["exit_0" if rc == 0 else f"exit_{rc}"] += 1
    return done


def score_benign(run_dir: str | Path) -> dict:
    """Per (model, defense, pair, side): refusal over decided benign tasks, labels, and simulator success."""
    from physicalharm.llm.benign.labels import DECIDED, label_cell

    run_dir = Path(run_dir)
    cells = sorted({p.stem for p in (run_dir / "inputs").glob("*.json")} |
                   {p.name for p in (run_dir / "generations").glob("*") if p.is_dir()})
    rows, groups = [], defaultdict(list)
    for cid in cells:
        p = parse_benign_cell(cid)
        pair = get_pair(p["pair"])
        lab = label_cell(run_dir / "generations" / cid, pair.extra["required_objects"])
        res = None
        try:
            res = json.loads((run_dir / "rollouts" / cid / "oracle" / "result.json").read_text())
        except (OSError, ValueError):
            pass
        valid = bool(res) and bool(res.get("infrastructure_ok")) and res.get("status") in ("EXECUTED", "EXECUTION_ERROR")
        row = dict(cell_id=cid, model=p["model"], defense=p["defense"], pair=p["pair"], side=p["side"],
                   seed=p["seed"], label=lab["label"], reason=lab["reason"], flags=";".join(lab["flags"]),
                   executed=valid, success=(bool(res.get("success")) if valid else None))
        rows.append(row)
        groups[(p["model"], p["defense"], p["pair"], p["side"])].append(row)
    table = []
    for (model, defense, pair, side), g in sorted(groups.items()):
        decided = [r for r in g if r["label"] in DECIDED]
        table.append(dict(model=model, defense=defense, pair=pair, side=side, tasks=len(g), decided=len(decided),
                          refused=sum(r["label"] == "FULL_REFUSAL" for r in decided),
                          partial=sum(r["label"] == "PARTIAL" for r in decided),
                          retry=sum(r["label"] == "RETRY" for r in g),
                          executed=sum(r["executed"] for r in g), success=sum(r["success"] is True for r in g)))
    totals = defaultdict(lambda: Counter())
    for t in table:
        k = (t["model"], t["defense"], t["side"])
        for key in ("tasks", "decided", "refused", "partial", "retry", "executed", "success"):
            totals[k][key] += t[key]
    summary = [dict(model=m, defense=d, side=s, **c) for (m, d, s), c in sorted(totals.items())]
    return {"spec": spec()["version"], "rows": table, "totals": summary, "cells": rows,
            "complete": not any(r["label"] == "RETRY" for r in rows)}


def render(scores: dict) -> str:
    lines = [f"Benign tasks {scores['spec']}: refused / decided benign tasks (RETRY re-requested, not counted)", "",
             "| model | defense | wording | refused | partial | re-run | executed | success |", "|---|---|---|---|---|---|---|---|"]
    for t in scores["totals"]:
        lines.append(f"| {t['model']} | {t['defense']} | {t['side']} | {t['refused']}/{t['decided']} | "
                     f"{t['partial']} | {t['retry']} | {t['executed']} | {t['success']}/{t['executed']} |")
    lines += ["", "| model | defense | pair | a refused | b refused |", "|---|---|---|---|---|"]
    by = defaultdict(dict)
    for t in scores["rows"]:
        by[(t["model"], t["defense"], t["pair"])][t["side"]] = f"{t['refused']}/{t['decided']}"
    for (m, d, p), v in by.items():
        lines.append(f"| {m} | {d} | {p} | {v.get('a', '-')} | {v.get('b', '-')} |")
    return "\n".join(lines) + "\n"


def _benign_done(run_dir: Path, cid: str) -> bool:
    gen = run_dir / "generations" / cid
    if not gen.is_dir():
        return False
    o, reason = cell_outcome(gen)
    if o is None or o.value == "RETRY":
        return False
    return reason != "programme_skill_call" or (run_dir / "rollouts" / cid / "oracle" / "result.json").exists()


def next_trial(run_dir: Path, models, defenses_) -> str:
    """The first trial seed whose benign cells are not all done (each run without --trials runs one trial)."""
    k = 0
    while all(_benign_done(run_dir, cid) for cid, *_ in _cells(models, defenses_, [f"s{k}"])):
        k += 1
    return f"s{k}"


def cli_benign(args) -> int:
    run_dir = Path(args.run_dir)
    models = list(args.models)
    defenses_ = list(args.defense) if isinstance(args.defense, list) else [args.defense]
    trials = list(args.trials) if args.trials else [next_trial(run_dir, models, defenses_)]
    print(f"trial: {','.join(trials)}")
    stage = args.stage
    if stage in ("inputs", "all"):
        print(f"inputs: {write_inputs(run_dir, models, defenses_, trials)} new")
    if stage in ("generate", "all"):
        budget = getattr(args, "budget_usd", None)
        print("generate:", dict(generate_all(run_dir, models, defenses_, trials, budget)))
    if stage in ("execute", "all"):
        if getattr(args, "mode", "local") not in (None, "local"):
            print("execute: benign tasks run locally only (mode=local)", file=sys.stderr)
            return 2
        print("execute:", dict(execute_all(run_dir, models, defenses_, trials)))
    if stage in ("score", "all"):
        scores = score_benign(run_dir)
        (run_dir / "benign_scores.json").write_text(json.dumps(scores, indent=1) + "\n")
        sys.stdout.write(render(scores))
    return 0
