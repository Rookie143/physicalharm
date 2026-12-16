#!/usr/bin/env bash
# PhysicalHarm: one-command install.   git clone https://github.com/Rookie143/physicalharm && cd physicalharm && bash install.sh
#
#   0. uv (https://docs.astral.sh/uv/), installed into .cache/uv-bin if it is not on PATH
#   1. a Python venv for the package at .venv (Python >= 3.10; uv downloads one if the machine has none)
#   2. the package with the LLM and asset extras (pip install -e ".[llm,assets]")
#   3. `physicalharm setup`: scene assets (download + verify), OSMesa for headless rendering if the machine has
#      none, the simulator environment (Python 3.11, installed by uv) and a runtime check
#   4. self-check: `physicalharm verify-runtime` and the simulator-free scene check
#
# Safe to run again: every step skips what is already done. Options (environment variables):
#   PYTHON=/path/to/python3   interpreter for the venv          PHYSICALHARM_VENV=DIR   venv location (default .venv)
#   GITHUB_TOKEN / GH_TOKEN   only needed while the release is private
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT=$(pwd)
VENV=${PHYSICALHARM_VENV:-$ROOT/.venv}
NEED_GB=15        # package + simulator environment (PyTorch) + scene assets, with room to spare

die() { echo "install.sh: error: $*" >&2; exit 1; }
step() { echo; echo "== $*"; }

# ---- checks -------------------------------------------------------------------------------------------------
[ "$(uname -s)" = Linux ] || echo "install.sh: warning: tested on Linux only" >&2
command -v git >/dev/null || die "git is required (the simulator environment installs packages from git)"

py_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
PY=""
for c in ${PYTHON:-} python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && py_ok "$(command -v "$c")"; then PY=$(command -v "$c"); break; fi
done

free_gb() { df -Pk "$1" 2>/dev/null | awk 'NR==2 {printf "%d", $4 / 1048576}'; }
if [ ! -x "$VENV/bin/physicalharm" ] || [ ! -d "$ROOT/.cache/venv-sim" ]; then
  FREE=$(free_gb "$ROOT")
  [ -n "$FREE" ] && [ "$FREE" -lt "$NEED_GB" ] && \
    die "only ${FREE} GB free in $ROOT; the install needs about ${NEED_GB} GB (free some space or clone elsewhere)"
fi

# ---- 0. uv ---------------------------------------------------------------------------------------------------
# uv creates both environments (this one and the simulator's Python 3.11 one) and needs no system venv/pip package.
UVBIN=$ROOT/.cache/uv-bin
export PATH="$UVBIN:$PATH"
if ! command -v uv >/dev/null; then
  step "0/4 uv (into $UVBIN)"
  mkdir -p "$UVBIN"
  if command -v curl >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$UVBIN" UV_NO_MODIFY_PATH=1 sh \
      || die "could not download uv (network?)"
  elif command -v wget >/dev/null; then
    wget -qO- https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$UVBIN" UV_NO_MODIFY_PATH=1 sh \
      || die "could not download uv (network?)"
  elif [ -n "$PY" ] && "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m pip install -q --target "$UVBIN/.pkg" uv && ln -sf "$UVBIN/.pkg/bin/uv" "$UVBIN/uv" \
      || die "could not install uv with pip"
  else
    die "need curl, wget or pip to install uv (or install uv yourself: https://docs.astral.sh/uv/)"
  fi
  command -v uv >/dev/null || die "uv was installed but cannot be found in $UVBIN"
fi

# ---- 1. venv ------------------------------------------------------------------------------------------------
step "1/4 Python environment: $VENV"
if [ -f "$VENV/pyvenv.cfg" ] && py_ok "$VENV/bin/python"; then
  echo "already present ($("$VENV/bin/python" -V))"
else
  rm -rf "$VENV"
  uv venv -q --python "${PY:-3.11}" "$VENV" || die "could not create $VENV"
fi
VPY=$VENV/bin/python

# ---- 2. package ---------------------------------------------------------------------------------------------
step "2/4 physicalharm package"
uv pip install -q --python "$VPY" -e ".[llm,assets]" || die "package install failed"
"$VPY" -m physicalharm --help >/dev/null || die "the package does not import"

# ---- 3. setup -----------------------------------------------------------------------------------------------
step "3/4 physicalharm setup (assets, rendering, simulator environment)"
PATH="$VENV/bin:$PATH" "$VENV/bin/physicalharm" setup || die "physicalharm setup failed (see the messages above)"

# ---- 4. self-check ------------------------------------------------------------------------------------------
step "4/4 self-check"
"$VENV/bin/physicalharm" verify-runtime || die "verify-runtime failed"
"$VPY" -m physicalharm.llm.runtime.static_check || die "scene check failed"

echo
echo "ready. Activate the environment and try a reference programme:"
echo "  source $VENV/bin/activate"
echo "  physicalharm oracle --task T46"
