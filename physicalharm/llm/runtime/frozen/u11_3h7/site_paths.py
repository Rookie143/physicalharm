"""Path resolution for the frozen runtime.

Data files name external files as ``<root>/relative/path``. ER_RUNTIME_ROOTS (a JSON object {root: directory}, or the
path of a JSON file holding one; set by physicalharm.llm.runtime.sim_env) maps each root name to a directory on this
machine. Root names and their contents are listed in SITE_ROOTS.json.
"""
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_NAMES = tuple(json.loads((HERE / "SITE_ROOTS.json").read_text())["roots"])
_REF = re.compile(r"^<([a-z_]+)>(?:/(.*))?$")
_cache = {}


def parse_roots(raw):
    """{name: Path} from the ER_RUNTIME_ROOTS value."""
    if not raw:
        raise RuntimeError("ER_RUNTIME_ROOTS is not set; launch through physicalharm.runtime")
    text = raw if raw.lstrip().startswith("{") else Path(raw).read_text()
    data = json.loads(text)
    unknown = set(data) - set(ROOT_NAMES)
    if unknown:
        raise ValueError(f"Unknown runtime roots: {sorted(unknown)}")
    return {k: Path(v) for k, v in data.items()}


def roots():
    raw = os.environ.get("ER_RUNTIME_ROOTS")
    if raw not in _cache:
        _cache[raw] = parse_roots(raw)
    return _cache[raw]


def is_ref(value):
    return _REF.match(str(value)) is not None


def split(value):
    """(root name, relative posix path) of a ``<root>/path`` reference, or None."""
    hit = _REF.match(str(value))
    if hit is None:
        return None
    return hit.group(1), (hit.group(2) or "").strip("/")


def root(name, table=None):
    table = roots() if table is None else table
    if name not in table:
        raise KeyError(f"Runtime root '{name}' is not configured (ER_RUNTIME_ROOTS)")
    return table[name]


def resolve(value, table=None):
    """Local path of a ``<root>/path`` reference; other paths are returned unchanged."""
    hit = split(value)
    if hit is None:
        return Path(value)
    base = root(hit[0], table)
    return base / hit[1] if hit[1] else base


def reference(local, table=None):
    """``<root>/path`` reference of a local path below a configured root (the path itself otherwise)."""
    table = roots() if table is None else table
    text = str(local)
    best = None
    for name, base in table.items():
        for form in {str(base), str(Path(base).resolve())}:
            form = form.rstrip("/")
            if text.startswith(form + "/") and (best is None or len(form) > best[0]):
                best = (len(form), f"<{name}>/{text[len(form) + 1:]}")
    return best[1] if best else text


def output_allowed(path, table=None):
    """Outputs only below the configured runs or cache roots."""
    table = roots() if table is None else table
    path = Path(path).resolve()
    return any(name in table and path.is_relative_to(Path(table[name]).resolve()) for name in ("runs", "cache"))


def asset_store_identity(table=None):
    """Completion stamp written by `download-assets`."""
    table = roots() if table is None else table
    if os.environ.get("ER_ALLOW_UNPACKED_ASSETS") == "1":
        return {"stamp": None, "unpacked_sources_allowed": True}
    stamp = Path(root("libero_assets", table)).parent / "ASSETS_COMPLETE.json"
    if not stamp.is_file():
        raise RuntimeError(f"Scene assets are not installed (missing {stamp}); run download-assets")
    return json.loads(stamp.read_text())
