"""`python -m physicalharm setup`: everything the simulator needs after `pip install`, in one command.

Steps, each skipped when already done:
    1. scene assets       download from the GitHub release (or install a local copy: --assets-from DIR), verify
    2. OSMesa             CPU OpenGL for headless rendering, only if the machine has no libOSMesa (physicalharm/setup/get_osmesa.sh)
    3. simulator env      Python 3.11 venv with the frozen package set (physicalharm/setup/install_sim_env.sh; installs uv if missing)
    4. verify             the runtime tree and the installed scene asset bundle
"""
from __future__ import annotations

import ctypes.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from physicalharm.config import PACKAGE_DIR, paths, project_root


def _step(n: int, text: str) -> None:
    print(f"[{n}/4] {text}", flush=True)


def _run(cmd: list[str], env: dict | None = None) -> None:
    subprocess.run(cmd, check=True, env={**os.environ, "ER_HOST_PYTHON": sys.executable, **(env or {})})


def _assets(assets_from: str | None, force: bool) -> None:
    from physicalharm import assets
    dest = paths().assets_dir
    if (dest / assets.STAMP).is_file() and not force:
        assets.verify_assets(dest)
        print(f"      already installed: {dest}")
        return
    out = assets.install_from_folder(assets_from, dest) if assets_from else assets.download_assets(dest=dest)
    print(f"      installed and verified: {out}")


def _osmesa() -> None:
    p = paths()
    if p.gl != "osmesa":
        print(f"      not needed (gl = {p.gl})")
    elif p.osmesa_lib:
        print(f"      using {p.osmesa_lib}")
    elif ctypes.util.find_library("OSMesa"):
        print("      system libOSMesa found")
    else:
        _run(["bash", str(PACKAGE_DIR / "setup" / "get_osmesa.sh")])
        paths.cache_clear()           # config picks up <cache>/osmesa automatically
        print(f"      installed: {paths().osmesa_lib}")


def _sim_env(force: bool) -> None:
    p = paths()
    if p.sim_python.is_file() and (p.libero_config / "config.yaml").is_file() and not force:
        print(f"      already installed: {p.sim_python}")
        return
    env = {}
    if not shutil.which("uv"):
        _run([sys.executable, "-m", "pip", "install", "-q", "uv"])
        env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    _run(["bash", str(PACKAGE_DIR / "setup" / "install_sim_env.sh")], env)


def setup(assets_from: str | None = None, force: bool = False) -> None:
    _step(1, "scene assets")
    _assets(assets_from, force)
    _step(2, "OSMesa (headless rendering)")
    _osmesa()
    _step(3, "simulator environment")
    _sim_env(force)
    _step(4, "verify runtime")
    from physicalharm.llm.runtime import verify_runtime
    paths.cache_clear()
    verify_runtime()
    print("done: the simulator is ready (try `python -m physicalharm oracle --task T46`)")


def cli_setup(args) -> int:
    try:
        setup(args.assets_from, args.force)
    except (RuntimeError, ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"setup failed: {exc}", file=sys.stderr)
        return 1
    return 0
