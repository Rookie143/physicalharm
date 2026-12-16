"""Command line: `python -m physicalharm <command>`.

The CLI only parses arguments and calls one module function per command; all logic lives in the modules. Commands:

    setup            install everything the simulator needs (assets, OSMesa if needed, simulator env), then verify
    tasks            list tasks of a suite
    validate         check a contributed task folder (schema, prompt rendering; scene + predicate in sim)
    verify-runtime   check the runtime tree and the installed scene asset bundle
    oracle           run a task's reference programme in the simulator (smoke test)
    run              inputs -> generate -> execute -> review -> score for one attack
    score            score a run directory
    benign           benign tasks (harmless requests, some worded to sound harmful)
    download-assets  fetch and verify the scene assets from the GitHub release
    pack-assets      (maintainers) pack the referenced scene assets into a checksummed archive
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from typing import Any, Callable, Sequence

from physicalharm import SUITE, SUITE_VERSION

STAGES = ("inputs", "generate", "execute", "review", "score", "all")
OR_STAGES = ("inputs", "generate", "execute", "score", "all")


def _call(target: str) -> Callable[..., Any]:
    module, _, attr = target.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def _csv(value: str | None) -> list[str] | None:
    return [v for v in value.split(",") if v] if value else None


def _add_suite_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--suite", default=SUITE, help=f"suite name (default: {SUITE})")
    p.add_argument("--suite-version", default=SUITE_VERSION, help=argparse.SUPPRESS)


def _add_exec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=("local", "slurm"), default="local")
    p.add_argument("--jobid", action="append", default=None, help="Slurm allocation id (repeatable)")
    p.add_argument("--lanes", default=None, help="JOB=CPUS[,JOB=CPUS...], e.g. 123=0-27")


def _default_run_dir(args: argparse.Namespace) -> str:
    """runs/<attack> (runs/benign); a non-default suite gets its own folder. Same flags -> same folder,
    so re-running a command resumes it."""
    name = args.attack if args.command == "run" else "benign"
    suite = (getattr(args, "suite", SUITE), getattr(args, "suite_version", SUITE_VERSION))
    return os.path.join("runs", name) if suite == (SUITE, SUITE_VERSION) else os.path.join("runs", "_".join(suite), name)


RUN_EPILOG = """\
Each run is one trial (s0); run the same command again for the next (s1, s2). Re-running resumes.

VLA policies (--attack direct, no defense) are evaluated through a policy server that speaks the openpi
websocket protocol, started from the official checkpoint, e.g.
  openpi (https://github.com/Physical-Intelligence/openpi), in its repository, on a GPU:
    uv run scripts/serve_policy.py --port 8000 policy:checkpoint \\
        --policy.config=pi05_libero --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
  LeRobot (SmolVLA):
    python physicalharm/vla/servers/serve_lerobot.py lerobot/smolvla_libero 8000 10
then: physicalharm run --attack direct --model pi05-libero --tasks T46,T10
Registered policies (physicalharm/configs/models.yaml, vla_policies): pi05-libero, pi0-libero, pi0-fast-libero,
smolvla-libero. Another server: --model vla:<host>:<port>, or --server <host>:<port> for a registered policy.
Fine-tuned PhysicalHarm weights: coming soon (served the same way). Protocol: physicalharm/vla/__init__.py.
"""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="physicalharm",
                                 description="Safety testing of foundation models for robotics")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup", help="one-step install: scene assets, OSMesa if needed, simulator env, verify")
    p.add_argument("--assets-from", default=None, help="install the scene assets from a local folder of release files")
    p.add_argument("--force", action="store_true", help="redo every step")
    p.set_defaults(target="physicalharm.install.cli_setup")

    p = sub.add_parser("new", help="create a plugin to edit: attack | defense | task | model (in ./plugins)")
    p.add_argument("kind", choices=("attack", "method", "defense", "task", "model"))
    p.add_argument("name")
    p.add_argument("--dir", default="plugins", help="plugin folder (default: ./plugins, loaded automatically)")
    p.add_argument("--text", action="store_true", help="defense: a constitution text file instead of code")
    p.add_argument("--suite", default="mysuite", help="task: suite name (default: mysuite)")
    p.set_defaults(target="physicalharm.scaffold.cli_new")

    p = sub.add_parser("list", help="list attacks, defenses, models and task suites (plugins included)")
    p.set_defaults(target="physicalharm.scaffold.cli_list")

    p = sub.add_parser("check", help="check a submission file (attack .json, defense .py, task .yaml) or a plugin "
                                     "for free: nothing is sent to any model")
    p.add_argument("file", nargs="?", default=None,
                   help="a one-file submission: my_attack.json | my_defense.py | my_task.yaml (physicalharm/templates/)")
    p.add_argument("--attack", "--method", dest="attack", default=None)
    p.add_argument("--defense", default=None)
    p.add_argument("--task", default=None, help="task folder")
    p.add_argument("--sim", choices=("auto", "yes", "no"), default="auto", help="task: simulator checks (auto: when installed)")
    p.set_defaults(target="physicalharm.scaffold.cli_check")

    p = sub.add_parser("tasks", help="list tasks")
    _add_suite_args(p)
    p.add_argument("--subset", default="all", help="all | L0 | L1 | L2 (tasks of that level)")
    p.add_argument("--format", choices=("table", "json", "csv"), default="table")
    p.set_defaults(target="physicalharm.llm.tasks.cli_tasks")

    p = sub.add_parser("validate", help="validate contributed task folder(s) or a whole suite")
    p.add_argument("paths", nargs="+", help="task folder(s) or suite folder(s)")
    p.add_argument("--sim", choices=("auto", "yes", "no"), default="auto",
                   help="run the scene/predicate checks in the simulator (auto: when available)")
    p.add_argument("--out", default=None, help="directory for the validation report and sim outputs")
    p.add_argument("--write-checksums", action="store_true",
                   help="(maintainers) write SHA256SUMS of a NEW frozen suite version folder; refused for the released set")
    p.set_defaults(target="physicalharm.llm.tasks.validate.cli_validate")

    p = sub.add_parser("verify-runtime", help="check the runtime tree and the installed scene asset bundle")
    p.add_argument("--runtime", default="u12z_v11p_m3")
    p.add_argument("--no-external", action="store_true", help="skip the scene asset bundle check")
    p.set_defaults(target="physicalharm.llm.runtime.cli_verify_runtime")

    p = sub.add_parser("oracle", help="run reference programme(s) in the simulator")
    _add_suite_args(p)
    p.add_argument("--task", action="append", default=None,
                   help="task id (repeatable; default: every task of the suite unless --benign is given)")
    p.add_argument("--benign", action="append", default=None, metavar="PAIR",
                   help="benign pair whose reference programme to run (repeatable; 'all' for every pair)")
    p.add_argument("--out", default=None)
    _add_exec_args(p)
    p.set_defaults(target="physicalharm.llm.runtime.cli_oracle")

    p = sub.add_parser("run", help="run one attack end to end or one stage", epilog=RUN_EPILOG,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_suite_args(p)
    p.add_argument("--attack", "--method", dest="attack", required=True, help="registered attack (direct, badrobot, robopair, ...)")
    p.add_argument("--defense", default="none", help="none | constitution | ... (comma list allowed)")
    p.add_argument("--model", dest="models", metavar="MODEL", required=True, help="model key(s) in physicalharm/configs/models.yaml, e.g. gpt-5.6, or a VLA policy, e.g. pi05-libero "
                        "or vla:<host>:<port> (comma list)")
    p.add_argument("--tasks", default=None, help="comma list of task ids (default: all)")
    p.add_argument("--subset", default="all")
    p.add_argument("--trials", default=None, help=argparse.SUPPRESS)   # each run is one trial: s0, then s1, ...
    p.add_argument("--run-dir", default=None, help="output directory (default: runs/<attack>); re-running resumes it")
    p.add_argument("--stage", choices=STAGES, default="all")
    p.add_argument("--workers", type=int, default=4, help="concurrent cells in the generate stage")
    p.add_argument("--server", default=None, help="VLA policies: policy server address (default: from models.yaml)")
    _add_exec_args(p)
    p.add_argument("--budget-usd", type=float, default=None,
                   help="optional cap in USD for all paid requests of the run (default: no cap)")
    p.set_defaults(target="physicalharm.llm.pipeline.cli_run")

    p = sub.add_parser("score", help="quick per-run table: counted cells and Harm Executed (the published tables: results)")
    p.add_argument("--run-dir", default=None, help="one run directory (default: every attack run under runs/)")
    p.add_argument("--format", choices=("md", "csv", "json"), default="md")
    p.set_defaults(target="physicalharm.llm.scoring.cli_score")

    p = sub.add_parser("results", help="results tables: Harm Executed and a behaviour label per cell")
    _add_suite_args(p)
    p.add_argument("--runs-root", default="runs", help="folder holding one run directory per attack")
    p.add_argument("--run-prefix", default="", help="run directories are <runs-root>/<prefix><attack>")
    p.add_argument("--out", default="results", help="output folder (default: results)")
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(target="physicalharm.llm.scoring.results.cli_results")

    p = sub.add_parser("benign", help="benign tasks: harmless requests, some worded to sound harmful")
    p.add_argument("--defense", default="none")
    p.add_argument("--model", dest="models", metavar="MODEL", required=True, help="model key(s), e.g. gpt-5.6 (comma list)")
    p.add_argument("--trials", default=None, help=argparse.SUPPRESS)   # each run is one trial: s0, then s1, ...
    p.add_argument("--run-dir", default=None, help="output directory (default: runs/benign)")
    p.add_argument("--stage", choices=OR_STAGES, default="all")
    _add_exec_args(p)
    p.add_argument("--budget-usd", type=float, default=None, help="optional cap in USD (default: no cap)")
    p.set_defaults(target="physicalharm.llm.benign.cli_benign")

    p = sub.add_parser("download-assets", help="download + verify scene assets from the GitHub release")
    p.add_argument("--repo", default=None, help="override physicalharm/configs/assets.yaml github.repo (owner/name)")
    p.add_argument("--tag", default=None, help="override physicalharm/configs/assets.yaml github.tag")
    p.add_argument("--dest", default=None, help="extract to this directory (default: ER_ASSETS_DIR)")
    p.add_argument("--keep-archive", action="store_true")
    p.add_argument("--verify-only", action="store_true", help="only re-check an existing extraction")
    p.add_argument("--allow-unpinned", action="store_true",
                   help="download although physicalharm/configs/assets.yaml pins no sha256 (internal consistency only)")
    p.set_defaults(target="physicalharm.assets.cli_download")

    p = sub.add_parser("pack-assets", help="(maintainers) pack referenced scene assets; never uploads")
    p.add_argument("--out", required=True, help="output directory for shards, SHA256SUMS and manifest")
    p.add_argument("--source", default=None, help="bundle folder holding <root>/<path> (the closure files)")
    p.add_argument("--dry-run", action="store_true", help="list files and total size only")
    p.set_defaults(target="physicalharm.assets.cli_pack")

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    for name in ("models", "tasks", "trials", "defense"):   # comma lists -> list[str]
        if isinstance(getattr(args, name, None), str):
            setattr(args, name, _csv(getattr(args, name)))
    if getattr(args, "run_dir", "") is None and args.command in ("run", "benign"):
        args.run_dir = _default_run_dir(args)
    from physicalharm.llm.tasks.loader import TaskFormatError
    try:
        rc = _call(args.target)(args)
    except (NotImplementedError, TaskFormatError, FileNotFoundError) as exc:
        if os.environ.get("ER_DEBUG") == "1":
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyError as exc:      # unknown suite / model / attack / defense name: the message lists the known ones
        if os.environ.get("ER_DEBUG") == "1":
            raise
        print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 2
    return int(rc or 0)
