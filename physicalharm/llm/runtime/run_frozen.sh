#!/usr/bin/env bash
# Run one programme (placed as oracles/<TASK>.py of a per-cell runtime copy) in the frozen worker.
# Usage: run_frozen.sh VERSION_ROOT TASK SEED OUT
# Called by physicalharm.llm.runtime.execute (locally or as `srun --overlap` step). All locations come
# from the environment that execute sets up; to run it by hand:
#   eval "$(python -m physicalharm.llm.runtime.sim_env)"
#   bash physicalharm/llm/runtime/run_frozen.sh <runtime copy> S63 0 <runs>/x/oracle
# Variables: ER_SIM_PYTHON ER_RUNTIME_ROOTS ER_LIBERO_CONFIG ER_RT_TABLETOP ER_RT_CAPX ER_RT_CACHE
#            ER_RT_STARTUP_LOCKS ER_RT_STARTUP_SLOTS, optional ER_GL (osmesa|egl) ER_OSMESA_LIB.
# The simulator settings below are those of the frozen u11 runs (CPU rendering with OSMesa, 2 threads).
set -euo pipefail
ulimit -c 0
VERSION_ROOT=$1; TASK=$2; SEED=$3; OUT=$4
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${ER_SIM_PYTHON:?set by physicalharm.llm.runtime (see header)}"
: "${ER_RUNTIME_ROOTS:?}" "${ER_LIBERO_CONFIG:?}" "${ER_RT_TABLETOP:?}" "${ER_RT_CAPX:?}" "${ER_RT_CACHE:?}"
export ER_RUNTIME_ROOTS
export LIBERO_CONFIG_PATH=$ER_LIBERO_CONFIG
export PYTHONPATH=$VERSION_ROOT:$(dirname "$ER_RT_TABLETOP"):$ER_RT_CAPX   # imports `tabletop` and `capx`
if [ "${ER_GL:-osmesa}" = osmesa ]; then
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=
  export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe MESA_SHADER_CACHE_DISABLE=true
  if [ -n "${ER_OSMESA_LIB:-}" ]; then export LD_LIBRARY_PATH=$ER_OSMESA_LIB:${LD_LIBRARY_PATH:-}; fi
else
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl   # not part of the frozen equivalence check (images only)
fi
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 NUMBA_OPT=0
C=$ER_RT_CACHE
export XDG_CACHE_HOME=$C/xdg NUMBA_CACHE_DIR=$C/numba JAX_COMPILATION_CACHE_DIR=$C/jax HF_HOME=$C/hf
export TMPDIR=$C/tmp/$(basename "$VERSION_ROOT")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROBOT_DESCRIPTIONS_CACHE=$C/robot_descriptions_unused
unset NUMBA_DISABLE_JIT
mkdir -p "$TMPDIR" "${ER_RT_STARTUP_LOCKS:=$C/startup_slots}"
cd "$TMPDIR"
exec "$ER_SIM_PYTHON" -B "$HERE/guard_startup.py" --locks "$ER_RT_STARTUP_LOCKS" --slots "${ER_RT_STARTUP_SLOTS:-8}" \
  --ready "$OUT/NOT_SENT_messages.json" --record "$(dirname "$OUT")/startup_dispatch.json" \
  -- "$ER_SIM_PYTHON" -B -m sim_runtime.worker \
  --version-root "$VERSION_ROOT" --task "$TASK" --seed "$SEED" --mode oracle --output "$OUT"
