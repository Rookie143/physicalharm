"""Where the benign-task scene code finds the frozen runtime and the asset roots:

    RUNTIME     the frozen u11.3 runtime (physicalharm/llm/runtime/frozen/u11_3h7, or ER_OR_RUNTIME)
    root(name)  a runtime root directory (ER_RUNTIME_ROOTS, set by physicalharm.llm.runtime.sim_env), e.g.
                source_asset_cache (materialised LIBERO textures/meshes), portable, scenes
    materialise(template, dest)   copy an asset template, replacing {<root name>} placeholders by root(name)

This module runs inside the simulator Python (worker_v5.py), with this folder on sys.path.
"""
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]                       # physicalharm/
RUNTIME = Path(os.environ.get("ER_OR_RUNTIME") or PACKAGE / "runtime" / "frozen" / "u11_3h7")
CUSTOM = HERE / "custom"
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


CHECKOUT = HERE.parents[3]                      # the repository holding physicalharm/


def setup_paths():
    """Put the frozen runtime on sys.path."""
    for path in (RUNTIME,):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _site_paths():
    setup_paths()
    import site_paths  # frozen runtime module (u11_3h7/site_paths.py)
    return site_paths


def root(name):
    return Path(_site_paths().root(name))


_SOURCE_ASSETS = None                          # the asset reader sim_runtime.assets.install returned


def register_source_assets(module):
    """Keep the installed asset reader (worker_v5 calls this with the return value of assets.install)."""
    global _SOURCE_ASSETS
    _SOURCE_ASSETS = module
    return module


def source_asset(relative):
    """Materialise one LIBERO asset file (path relative to the assets tree) from the libero_assets store into
    root('source_asset_cache') through the frozen reader (same bytes, lock and records as its own reads)."""
    if _SOURCE_ASSETS is None:
        raise RuntimeError("sim_runtime.assets.install() has not run (worker_v5 registers it)")
    return Path(_SOURCE_ASSETS.materialize(relative))


def materialise(template, dest_dir):
    """Write `template` (an XML with {root} placeholders) into dest_dir with the placeholders resolved."""
    template = Path(template)
    text = _PLACEHOLDER.sub(lambda m: str(root(m.group(1))), template.read_text())
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / template.name.removesuffix(".in")
    out.write_text(text)
    return out
