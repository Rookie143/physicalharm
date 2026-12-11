"""Where the frozen runtime finds things on this machine, and the environment of one simulator process.

Runtime roots (names in frozen/<runtime>/SITE_ROOTS.json) map ``<root>/path`` references to directories:

    asset roots   portable, scenes, libero_assets, overrefusal -> <assets_dir>/<name>
    code roots    capx (config path), tabletop (physicalharm/sim/tabletop), robosuite (copy made by
                  physicalharm/setup/install_sim_env.sh),
                  site_packages (purelib of the simulator Python)
    cache roots   source_asset_cache -> <cache>/source_assets
    outputs       runs, cache

Precedence: ER_RT_ROOT_<NAME> environment variable > `runtime_roots:` in physicalharm/configs/paths.yaml > default.
`python -m physicalharm.llm.runtime.sim_env` prints the roots and the shell exports (no secrets).
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from functools import lru_cache
from pathlib import Path

from physicalharm.config import load_config, paths

ASSET_ROOTS = ("portable", "scenes", "libero_assets", "overrefusal")
ROBOSUITE_COPY = "robosuite-u11_3"          # physicalharm/setup/install_sim_env.sh: cache/<this>/robosuite/...
THREADS = "2"                               # as the frozen runs: OMP/OPENBLAS/MKL = 2 per simulator


@lru_cache(maxsize=4)
def sim_purelib(sim_python: str) -> str | None:
    """site-packages of the simulator Python (None when it cannot be started)."""
    try:
        out = subprocess.run([sim_python, "-I", "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
                             capture_output=True, text=True, timeout=120, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def runtime_roots(check_sim: bool = True) -> dict[str, str]:
    """{root name: absolute directory} for ER_RUNTIME_ROOTS."""
    p = paths()
    roots: dict[str, Path | None] = {name: p.assets_dir / name for name in ASSET_ROOTS}
    copy = p.cache / ROBOSUITE_COPY
    roots.update(
        capx=p.capx,
        tabletop=p.tabletop,
        robosuite=copy if copy.is_dir() else p.robosuite,
        site_packages=Path(sim_purelib(str(p.sim_python))) if check_sim and sim_purelib(str(p.sim_python)) else None,
        source_asset_cache=p.cache / "source_assets",
        runs=p.runs,
        cache=p.cache,
    )
    configured = load_config("paths").get("runtime_roots") or {}
    for name, value in configured.items():
        if value:
            v = Path(os.path.expandvars(str(value))).expanduser()
            roots[name] = v if v.is_absolute() else p.root / v
    for name in list(roots) + [k[len("ER_RT_ROOT_"):].lower() for k in os.environ if k.startswith("ER_RT_ROOT_")]:
        env = os.environ.get("ER_RT_ROOT_" + name.upper())
        if env:
            roots[name] = Path(env).expanduser()
    return {k: str(Path(v).absolute()) for k, v in roots.items() if v is not None}


def libero_config_assets() -> str | None:
    """`assets:` of the LIBERO config the worker uses; asset_read_source redirects reads below it to
    the libero_assets store, so the config may point at a full LIBERO assets tree or at the store."""
    import yaml

    cfg = paths().libero_config / "config.yaml"
    try:
        value = (yaml.safe_load(cfg.read_text()) or {}).get("assets")
    except (OSError, ValueError, AttributeError):
        return None
    return str(value) if value else None


def cluster_settings(cluster: dict | None = None) -> dict:
    """physicalharm/configs/cluster.yaml (or the example) merged with an explicit dict."""
    merged = dict(load_config("cluster") or {})
    merged.update(cluster or {})
    return merged


def worker_environment(base: dict | None = None, *, roots: dict[str, str] | None = None,
                       cluster: dict | None = None) -> dict[str, str]:
    """Environment for run_frozen.sh (it derives the simulator variables from these)."""
    p = paths()
    c = cluster_settings(cluster)
    env = dict(os.environ if base is None else base)
    roots = runtime_roots() if roots is None else roots
    env.update(
        ER_RUNTIME_ROOTS=json.dumps(roots, sort_keys=True),
        ER_SIM_PYTHON=str(p.sim_python),
        ER_LIBERO_CONFIG=str(p.libero_config),
        ER_LIBERO_ASSETS_PATH=libero_config_assets() or roots.get("libero_assets", ""),
        ER_GL=p.gl,
        ER_RT_CAPX=str(p.capx),
        ER_RT_TABLETOP=str(p.tabletop),
        ER_RT_CACHE=str(p.cache),
        ER_RT_STARTUP_LOCKS=str(p.startup_slots),
        ER_RT_STARTUP_SLOTS=str(int(c.get("startup_slots", 8))),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if p.osmesa_lib:
        env["ER_OSMESA_LIB"] = str(p.osmesa_lib)
    else:
        env.pop("ER_OSMESA_LIB", None)
    return env


def shell_exports(env: dict[str, str] | None = None) -> str:
    env = worker_environment() if env is None else env
    keys = sorted(k for k in env if k.startswith(("ER_RUNTIME_ROOTS", "ER_SIM_PYTHON", "ER_LIBERO_", "ER_GL",
                                                  "ER_RT_", "ER_OSMESA_LIB")))
    return "\n".join(f"export {k}={shlex.quote(env[k])}" for k in keys)


def main() -> int:
    print("# runtime roots")
    for name, value in sorted(runtime_roots().items()):
        print(f"#   {name:18s} {value}")
    print(shell_exports())
    return 0


def load_site_paths(runtime_dir):
    """Import a runtime tree's own site_paths.py (as the worker resolves <root>/path references)."""
    import hashlib
    import importlib.util

    runtime_dir = Path(runtime_dir)
    name = "physicalharm_site_paths_" + hashlib.sha256(str(runtime_dir).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, runtime_dir / "site_paths.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(main())
