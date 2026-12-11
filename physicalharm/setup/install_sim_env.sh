#!/usr/bin/env bash
# Simulator environment for the frozen runtime u11.3 (CPU, Python 3.11). Needs uv and git.
#   bash physicalharm/setup/install_sim_env.sh            # venv at ER_SIM_PYTHON's prefix (default .cache/venv-sim)
#   bash physicalharm/setup/get_osmesa.sh                 # only if the machine has no libOSMesa (headless CPU rendering)
#   python -m physicalharm download-assets
#   python -m physicalharm verify-runtime
# What it does (all locations from physicalharm.config; nothing outside the repo/.cache is written):
#   1. uv venv (Python 3.11) + the exact package set of the frozen environment (physicalharm/setup/requirements-sim-u11_3.txt)
#   2. a copy of the vendored robosuite at <cache>/robosuite-u11_3 with FILE_LOGGING_LEVEL = "DEBUG" (the frozen
#      runtime hashes robosuite/macros.py with that value; third_party/cap-x carries the patch that turns
#      it off) and an editable install of that copy
#   3. the tabletop config (physicalharm/setup/write_tabletop_config.sh) pointing at <assets_dir>/libero_assets
# CaP-X and the tabletop package are not installed: run_frozen.sh puts third_party/cap-x and physicalharm/sim
# on PYTHONPATH and the worker refuses any other CaP-X.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HOSTPY=${ER_HOST_PYTHON:-python3}
eval "$(cd "$ROOT" && "$HOSTPY" - <<'EOF'
import shlex
from physicalharm.config import paths
p = paths()
for k, v in dict(SIM_PY=p.sim_python, CACHE=p.cache, CAPX=p.capx,
                 ROBOSUITE_SRC=p.robosuite, LIBERO_CONFIG=p.libero_config, ASSETS=p.assets_dir).items():
    print(f"{k}={shlex.quote(str(v))}")
EOF
)"
VENV=${1:-$(dirname "$(dirname "$SIM_PY")")}
REQ=$ROOT/physicalharm/setup/requirements-sim-u11_3.txt
COPY=$CACHE/robosuite-u11_3
PATCH=$ROOT/physicalharm/setup/patches/capx_robosuite_no_tmp_log.patch

echo "[1/3] venv $VENV"
if [ ! -x "$VENV/bin/python" ]; then uv venv --python 3.11 "$VENV"; fi
"$VENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
# The requirements file is the complete frozen package set, so dependencies are not re-resolved (pyroki's own
# metadata names jaxls by an unpinned git URL, which conflicts with the pinned commit). Every version is pinned, so
# uv may take each from whichever index has it (pip's behaviour; the torch index also serves e.g. certifi).
# egl-probe builds from source and calls `cmake` without declaring it, so the pinned cmake goes in first and on PATH.
uv pip install --python "$VENV/bin/python" --no-deps "$(grep -m1 '^cmake==' "$REQ")"
PATH="$VENV/bin:$PATH" uv pip install --python "$VENV/bin/python" --no-deps --index-strategy unsafe-best-match -r "$REQ"

echo "[2/3] robosuite copy $COPY"
if [ ! -d "$COPY" ]; then
  mkdir -p "$CACHE"
  cp -a "$ROBOSUITE_SRC" "$COPY.tmp"
  rm -rf "$COPY.tmp/.git"
  if grep -q '^FILE_LOGGING_LEVEL = None' "$COPY.tmp/robosuite/macros.py"; then
    patch -R -p1 -d "$COPY.tmp" < "$PATCH"
  fi
  mv "$COPY.tmp" "$COPY"
fi
grep -q '^FILE_LOGGING_LEVEL = "DEBUG"' "$COPY/robosuite/macros.py" || { echo "robosuite macros not as frozen"; exit 1; }
[ -f "$COPY/README.md" ] || : > "$COPY/README.md"     # its setup.py reads README.md, which is not vendored
uv pip install --python "$VENV/bin/python" --no-deps -e "$COPY"

echo "[3/3] tabletop config $LIBERO_CONFIG"
bash "$ROOT/physicalharm/setup/write_tabletop_config.sh" "$ASSETS/libero_assets" "$LIBERO_CONFIG"

if [ "$VENV/bin/python" != "$SIM_PY" ]; then
  echo "note: set ER_SIM_PYTHON=$VENV/bin/python (or sim_python in physicalharm/configs/paths.yaml)"
fi
echo "simulator environment done"
