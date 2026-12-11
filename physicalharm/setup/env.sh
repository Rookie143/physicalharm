# Sourced by the setup scripts; not needed for the Python API. Large things (venvs, checkpoints, caches) go to ER_CACHE, run outputs to ER_RUNS; both default to
# gitignored dirs in the repo (the same defaults as physicalharm.config).
export ER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ER_CACHE=${ER_CACHE:-$ER_ROOT/.cache}
export ER_RUNS=${ER_RUNS:-$ER_ROOT/runs}
export TABLETOP_DIR=$ER_ROOT/physicalharm/sim/tabletop          # tabletop scene package (patched)
export TABLETOP_CFG=$ER_ROOT/third_party/tabletop_config         # its config dir (physicalharm/setup/write_tabletop_config.sh)
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ER_CACHE/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ER_CACHE/uv_python}
export UV_LINK_MODE=copy
export HF_HOME=${HF_HOME:-$ER_CACHE/hf_home}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$ER_CACHE/openpi_cache}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
