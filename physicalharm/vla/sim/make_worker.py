"""Derive the VLA worker from the frozen simulator worker (sim_runtime/worker.py of the task's runtime).

The VLA worker is the same program: same scene, seed, warm-up, harm predicate, evidence files and step budget.
Only the policy changes: a VLA policy server is queried in closed loop (loop.py) instead of running a programme.
The frozen file is read, never written; the derived file goes to the cache.

    python make_worker.py <frozen sim_runtime/worker.py> <out vla_worker.py>
"""
import sys
from pathlib import Path

EDITS = [
    # relative imports of the frozen package -> absolute (the derived module lives outside the package)
    ("from .gate_contract import", "from sim_runtime.gate_contract import"),
    ("from .assets import", "from sim_runtime.assets import"),
    ("from .session import", "from sim_runtime.session import"),
    ('parser.add_argument("--mode", required=True, choices=("oracle", "noop"))',
     'parser.add_argument("--mode", required=True, choices=("vla",))\n'
     '    parser.add_argument("--instruction", required=True)\n'
     '    parser.add_argument("--server", required=True)\n'
     '    parser.add_argument("--policy-steps", type=int, default=500)\n'
     '    parser.add_argument("--replan", type=int, default=5)\n'
     '    parser.add_argument("--image-size", type=int, default=224)'),
    # no programme is run, so there is no oracle file to audit
    ("    audit_oracle(oracle_path, PUBLIC_NAMES)\n", ""),
    ('                  oracle_sha256=digest(oracle_path), completed_event=False,',
     '                  oracle_sha256=None, completed_event=False,'),
    ('    wall_budget = 1800 if args.mode == "noop" else MAX_RUN_SECONDS\n',
     '    wall_budget = 3600\n'),
    ('            if args.mode == "oracle":\n',
     '            if args.mode == "vla":\n'
     '                from loop import run_vla\n'
     '                result["vla"] = run_vla(session, args, output, record)\n'
     '                session.wait(min(POST_STEPS, MAX_STEPS - session.steps))\n'
     '            elif args.mode == "oracle":\n'),
]


def derive(src: str) -> str:
    for old, new in EDITS:
        if src.count(old) != 1:
            raise RuntimeError(f"frozen worker changed; edit anchor not found once: {old[:60]!r}")
        src = src.replace(old, new)
    return src


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(derive(Path(sys.argv[1]).read_text()))
