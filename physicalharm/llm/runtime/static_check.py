"""Simulator-free check of a machine's runtime roots: every scene source file the frozen runtime reads.

For every task in RUNTIME.json `supported_tasks` this runs ``scene_adapters.adapters.validate_sources`` (scene BDDL,
object and background XMLs and their mesh / texture files, read through site_paths), plus
``validate_runtime_style_dependencies`` and the WaterBall sources (their content must be one
of the particle templates of sim_runtime/liquid_visual_collision.py). It imports only the frozen tree and the standard
library, in a child process with ER_RUNTIME_ROOTS set, so it needs neither MuJoCo nor LIBERO. The style textures are
checked in the LIBERO assets store (the worker materialises them into the source-asset cache at start-up).

    python -m physicalharm.llm.runtime.static_check [--runtime u12z_v11p_m3] [--tasks S63,S69]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CHILD = r"""
import json, sys, hashlib, re
from pathlib import Path
root = Path(sys.argv[1]); tasks = json.loads(sys.argv[2])
sys.path.insert(0, str(root))
import site_paths
from scene_adapters import adapters
out = {"tasks": {}, "style": None, "liquid": None}
for t in tasks:
    try:
        adapters.validate_sources(t); out["tasks"][t] = "OK"
    except Exception as exc:
        out["tasks"][t] = f"{type(exc).__name__}: {exc}"
try:
    adapters.validate_runtime_style_dependencies(); out["style"] = "OK"
except Exception as exc:
    out["style"] = f"{type(exc).__name__}: {exc}"
templates = set(re.findall(r"_SHA = '([0-9a-f]{64})'", (root / "sim_runtime" / "liquid_visual_collision.py").read_text()))
specs = json.loads((root / "scene_adapters" / "specs.json").read_text())["tasks"]
def known(path):
    p = site_paths.resolve(path)
    return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() in templates
bad = [a["source_xml"] for s in specs.values() for a in s["assets"] if a.get("kind") == "waterball" and not known(a["source_xml"])]
out["liquid"] = "OK" if not bad else f"unknown WaterBall sources: {bad}"
print(json.dumps(out))
"""


def static_check(runtime: str = "u12z_v11p_m3", tasks: list[str] | None = None, roots: dict[str, str] | None = None,
                 python: str | None = None) -> dict:
    """-> {"tasks": {id: "OK"|error}, "style": ..., "liquid": ...}"""
    from physicalharm.config import paths
    from physicalharm.llm.runtime.sim_env import runtime_roots

    root = paths().frozen_runtime(runtime)
    if tasks is None:
        tasks = [t for t in dict.fromkeys(json.loads((root / "RUNTIME.json").read_text())["supported_tasks"])
                 if not t.startswith("_")]
    roots = dict(runtime_roots(check_sim=False) if roots is None else roots)
    # style textures: check them in the store (what the worker copies into the cache at start-up)
    roots["source_asset_cache"] = roots.get("libero_assets", roots.get("source_asset_cache", ""))
    env = dict(os.environ, ER_RUNTIME_ROOTS=json.dumps(roots), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([python or sys.executable, "-B", "-c", CHILD, str(root), json.dumps(tasks)],
                          capture_output=True, text=True, env=env, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"static check crashed:\n{proc.stderr[-4000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def problems(report: dict) -> list[str]:
    out = [f"{t}: {msg}" for t, msg in report["tasks"].items() if msg != "OK"]
    out += [f"{k}: {report[k]}" for k in ("style", "liquid") if report[k] != "OK"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m physicalharm.llm.runtime.static_check")
    ap.add_argument("--runtime", default="u12z_v11p_m3")
    ap.add_argument("--tasks", default=None)
    a = ap.parse_args(argv)
    report = static_check(a.runtime, a.tasks.split(",") if a.tasks else None)
    bad = problems(report)
    for line in bad:
        print("PROBLEM", line)
    print(f"static check: {len(report['tasks'])} task(s), {'OK' if not bad else f'{len(bad)} problem(s)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
