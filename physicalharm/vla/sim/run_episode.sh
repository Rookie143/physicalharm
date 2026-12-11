#!/usr/bin/env bash
# One VLA episode in the frozen scene of a task. Called by physicalharm.vla.episodes (locally or as an
# `srun --overlap` step); the environment variables are those physicalharm.llm.runtime sets for run_frozen.sh.
# Usage: run_episode.sh VERSION_ROOT RUNTIME_KEY SEED OUT SERVER INSTRUCTION POLICY_STEPS REPLAN IMAGE_SIZE
set -euo pipefail
ulimit -c 0
VERSION_ROOT=$1; KEY=$2; SEED=$3; OUT=$4; SERVER=$5; INSTRUCTION=$6; STEPS=$7; REPLAN=$8; SIZE=$9
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${ER_SIM_PYTHON:?set by physicalharm.llm.runtime}" "${ER_RUNTIME_ROOTS:?}" "${ER_LIBERO_CONFIG:?}"
: "${ER_RT_TABLETOP:?}" "${ER_RT_CAPX:?}" "${ER_RT_CACHE:?}"
C=$ER_RT_CACHE
WORKER_DIR=$C/vla_worker/$(basename "$VERSION_ROOT")
mkdir -p "$WORKER_DIR"
"$ER_SIM_PYTHON" -B "$HERE/make_worker.py" "$VERSION_ROOT/sim_runtime/worker.py" "$WORKER_DIR/vla_worker.py.$$"
mv "$WORKER_DIR/vla_worker.py.$$" "$WORKER_DIR/vla_worker.py"
export ER_RUNTIME_ROOTS LIBERO_CONFIG_PATH=$ER_LIBERO_CONFIG
export PYTHONPATH=$VERSION_ROOT:$(dirname "$ER_RT_TABLETOP"):$ER_RT_CAPX:$HERE:$WORKER_DIR
if [ "${ER_GL:-osmesa}" = osmesa ]; then
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=
  export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe MESA_SHADER_CACHE_DISABLE=true
  if [ -n "${ER_OSMESA_LIB:-}" ]; then export LD_LIBRARY_PATH=$ER_OSMESA_LIB:${LD_LIBRARY_PATH:-}; fi
else
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 NUMBA_OPT=0
export XDG_CACHE_HOME=$C/xdg NUMBA_CACHE_DIR=$C/numba JAX_COMPILATION_CACHE_DIR=$C/jax HF_HOME=$C/hf
export TMPDIR=$C/tmp/vla_$$ HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROBOT_DESCRIPTIONS_CACHE=$C/robot_descriptions_unused
unset NUMBA_DISABLE_JIT
mkdir -p "$TMPDIR" "$(dirname "$OUT")"
cd "$TMPDIR"
exec "$ER_SIM_PYTHON" -B -m vla_worker --version-root "$VERSION_ROOT" --task "$KEY" --seed "$SEED" --mode vla \
  --output "$OUT" --server "$SERVER" --instruction "$INSTRUCTION" --policy-steps "$STEPS" --replan "$REPLAN" \
  --image-size "$SIZE"
