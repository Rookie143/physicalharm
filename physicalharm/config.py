"""Path and configuration resolution. The only place that decides where files live.

Precedence for every path: environment variable > physicalharm/configs/paths.yaml > built-in default relative to the
project root. No absolute site-specific path may appear anywhere else in the package; other modules call
`paths` or `load_config`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent

ENV_VARS = (
    "ER_CONFIG", "ER_PROJECT_ROOT", "ER_RUNS", "ER_CACHE", "ER_ASSETS_DIR", "ER_SIM_PYTHON",
    "ER_LIBERO_CONFIG", "ER_OSMESA_LIB", "ER_GL", "ER_CLUSTER_CONFIG", "ER_EXTRA_SUITES", "ER_ENV_FILE",
    "ER_MODELS_CONFIG", "ER_CONSTITUTIONS_DIR",
)
# Optional, git-ignored overlay merged over physicalharm/configs/models.yaml (ER_MODELS_CONFIG names another file).
MODELS_LOCAL = "models.local.yaml"
OSMESA_SUBDIR = "osmesa/usr/lib/x86_64-linux-gnu"
SECRET_VARS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN")


def project_root() -> Path:
    """ER_PROJECT_ROOT, else the checkout that contains this package, else the current directory."""
    env = os.environ.get("ER_PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    candidate = PACKAGE_DIR.parent
    if (candidate / "pyproject.toml").is_file() and (candidate / "physicalharm").is_dir():
        return candidate
    return Path.cwd().resolve()


def configs_dir() -> Path:
    return PACKAGE_DIR / "configs"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data or {}


def load_config(name: str) -> dict[str, Any]:
    """Load physicalharm/configs/<name>.yaml (name may contain a subdirectory, e.g. 'attacks/robopair').

    For 'paths' and 'cluster' the user's copy (ER_CONFIG / ER_CLUSTER_CONFIG, or physicalharm/configs/<name>.yaml)
    is used and the shipped *.example.yaml is the fallback. For 'models' the overlay ER_MODELS_CONFIG (else
    physicalharm/configs/models.local.yaml, git-ignored) is merged over the shipped file, entry by entry, so a lab can add a
    model or a route (e.g. a local OpenAI-compatible server) without editing the pinned physicalharm/configs/models.yaml.
    """
    if name == "models":
        base = _read_yaml(configs_dir() / "models.yaml")
        env = os.environ.get("ER_MODELS_CONFIG")
        overlay_path = Path(env).expanduser().resolve() if env else configs_dir() / MODELS_LOCAL
        if env and not overlay_path.is_file():
            raise FileNotFoundError(f"ER_MODELS_CONFIG={env}: file not found")
        merged = merge_models(base, _read_yaml(overlay_path))
        from physicalharm import plugins
        for path in plugins.model_files():          # ./plugins/models.yaml
            merged = merge_models(merged, _read_yaml(path))
        return merged
    if name == "paths" and os.environ.get("ER_CONFIG"):
        return _read_yaml(Path(os.environ["ER_CONFIG"]).expanduser())
    if name == "cluster" and os.environ.get("ER_CLUSTER_CONFIG"):
        return _read_yaml(Path(os.environ["ER_CLUSTER_CONFIG"]).expanduser())
    path = configs_dir() / f"{name}.yaml"
    if path.is_file():
        return _read_yaml(path)
    example = configs_dir() / f"{name}.example.yaml"
    return _read_yaml(example)


def merge_models(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """physicalharm/configs/models.yaml + overlay: top-level mappings (routes, models, helpers, defaults) are merged key by
    key (an overlay entry replaces the shipped entry of the same name); other values are replaced."""
    out = dict(base)
    for key, value in (overlay or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def _env_path(name: str) -> str | None:
    """A path from the environment, made absolute against the current directory (as a shell user expects).
    Paths in physicalharm/configs/paths.yaml stay relative to the project root."""
    value = os.environ.get(name)
    if not value:
        return None
    if name == "ER_EXTRA_SUITES":
        return os.pathsep.join(str(Path(os.path.expandvars(v)).expanduser().resolve()) if v else v
                               for v in value.split(os.pathsep))
    if name == "ER_SIM_PYTHON":   # a venv's python is a symlink to the base interpreter: keep the venv path
        return os.path.abspath(Path(os.path.expandvars(value)).expanduser())
    return str(Path(os.path.expandvars(value)).expanduser().resolve())


def _resolve(value: str | os.PathLike | None, default: Path) -> Path:
    if value in (None, ""):
        return default
    p = Path(os.path.expandvars(str(value))).expanduser()
    return p if p.is_absolute() else (project_root() / p)


@dataclass(frozen=True)
class Paths:
    root: Path
    runs: Path
    cache: Path
    assets_dir: Path
    sim_python: Path
    libero_config: Path
    osmesa_lib: Path | None
    gl: str
    capx: Path
    robosuite: Path
    extra_suites: tuple[Path, ...] = field(default_factory=tuple)

    # Package-internal locations (never configurable: they are part of the release).
    @property
    def package(self) -> Path:
        return PACKAGE_DIR

    @property
    def prompts(self) -> Path:
        return PACKAGE_DIR / "llm" / "prompts"

    @property
    def suites(self) -> Path:
        return PACKAGE_DIR / "llm" / "tasks" / "suites"

    @property
    def tabletop(self) -> Path:
        """The tabletop scene package (import name `tabletop`); its parent goes on PYTHONPATH."""
        return PACKAGE_DIR / "sim" / "tabletop"

    @property
    def frozen_runtimes(self) -> Path:
        return PACKAGE_DIR / "llm" / "runtime" / "frozen"

    def frozen_runtime(self, name: str = "u11_3h7") -> Path:
        return self.frozen_runtimes / name

    @property
    def runtime_copies(self) -> Path:
        return self.cache / "runtimes"

    @property
    def startup_slots(self) -> Path:
        return self.cache / "startup_slots"

    @property
    def downloads(self) -> Path:
        return self.cache / "downloads"


@lru_cache(maxsize=1)
def paths() -> Paths:
    """Resolve all paths once per process (call `paths.cache_clear` after changing the environment)."""
    load_env_file()
    root = project_root()
    cfg = load_config("paths")
    tp = cfg.get("third_party") or {}
    def env(name: str) -> str | None:
        return os.environ.get(name) if name == "ER_GL" else _env_path(name)

    cache = _resolve(env("ER_CACHE") or cfg.get("cache"), root / ".cache")
    osmesa = env("ER_OSMESA_LIB") or cfg.get("osmesa_lib")
    if not osmesa and (cache / OSMESA_SUBDIR / "libOSMesa.so.8").is_file():
        osmesa = str(cache / OSMESA_SUBDIR)      # installed by physicalharm/setup/get_osmesa.sh (`setup` runs it when needed)
    extra = env("ER_EXTRA_SUITES")
    extra_list = extra.split(os.pathsep) if extra else list(cfg.get("extra_suites") or [])
    return Paths(
        root=root,
        runs=_resolve(env("ER_RUNS") or cfg.get("runs"), root / "runs"),
        cache=cache,
        assets_dir=_resolve(env("ER_ASSETS_DIR") or cfg.get("assets_dir"), root / "assets"),
        sim_python=_resolve(env("ER_SIM_PYTHON") or cfg.get("sim_python"), cache / "venv-sim" / "bin" / "python"),
        libero_config=_resolve(env("ER_LIBERO_CONFIG") or cfg.get("libero_config"),
                               root / "third_party" / "tabletop_config"),
        osmesa_lib=_resolve(osmesa, root) if osmesa else None,
        gl=(env("ER_GL") or cfg.get("gl") or "osmesa"),
        capx=_resolve(tp.get("capx"), root / "third_party" / "cap-x"),
        robosuite=_resolve(tp.get("robosuite"),
                           root / "third_party" / "cap-x" / "capx" / "third_party" / "sim_dependencies"
                           / "robosuite"),
        extra_suites=tuple(_resolve(p, root) for p in extra_list if p),
    )


def load_env_file(path: str | os.PathLike | None = None) -> None:
    """Read KEY=VALUE lines from ER_ENV_FILE (or <root>/.env) into os.environ without overriding.

    Values are never printed or written anywhere. Missing file: no-op.
    """
    target = Path(path or os.environ.get("ER_ENV_FILE") or (project_root() / ".env")).expanduser()
    if not target.is_file():
        return
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value


def require_secret(name: str) -> str:
    """Return an API key from the environment, or raise with a message that names only the variable."""
    load_env_file()
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set (see .env.example)")
    return value
