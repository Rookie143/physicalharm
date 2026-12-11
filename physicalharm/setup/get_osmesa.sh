#!/usr/bin/env bash
# User-space OSMesa (CPU OpenGL) for headless rendering, for machines without libOSMesa. No root needed.
# Usage: bash physicalharm/setup/get_osmesa.sh [DEST]     default DEST = <cache>/osmesa
# Then set ER_OSMESA_LIB=<DEST>/usr/lib/x86_64-linux-gnu (or osmesa_lib in physicalharm/configs/paths.yaml).
# The frozen u11 runs used Ubuntu 24.04's libosmesa6 25.1.7-1ubuntu2~24.04.2 (deb sha256 below) with the
# host's libLLVM 20. Rendering only produces the keyframe PNGs; physics and predicates do not depend on it.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HOSTPY=${ER_HOST_PYTHON:-python3}
CACHE=$(cd "$ROOT" && "$HOSTPY" -c 'from physicalharm.config import paths; print(paths().cache)')
DEST=${1:-$CACHE/osmesa}
VERSION=${OSMESA_VERSION:-25.1.7-1ubuntu2~24.04.2}
FROZEN_SHA=9c23e5994fa4c04be021401f16c6e88562af4397cb95e0edb67c222981c1544b
URL=${OSMESA_DEB_URL:-http://archive.ubuntu.com/ubuntu/pool/main/m/mesa/libosmesa6_${VERSION}_amd64.deb}
mkdir -p "$DEST"
DEB=$DEST/libosmesa6.deb
if [ ! -f "$DEB" ]; then
  if command -v apt-get >/dev/null 2>&1 && (cd "$DEST" && apt-get download "libosmesa6=$VERSION" >/dev/null 2>&1); then
    mv "$DEST"/libosmesa6_*.deb "$DEB"
  else
    curl -fL --retry 3 -C - -o "$DEB.part" "$URL" && mv "$DEB.part" "$DEB"
  fi
fi
SHA=$(sha256sum "$DEB" | cut -c1-64)
[ "$SHA" = "$FROZEN_SHA" ] && echo "libosmesa6 deb matches the frozen runs" || echo "note: deb sha256 $SHA differs from the frozen runs' deb"
if command -v dpkg-deb >/dev/null 2>&1; then
  dpkg-deb -x "$DEB" "$DEST"
else
  (cd "$DEST" && ar x "$DEB" && tar -xf data.tar.* && rm -f control.tar.* data.tar.* debian-binary)
fi
LIB=$DEST/usr/lib/x86_64-linux-gnu
ln -sf libOSMesa.so.8 "$LIB/libOSMesa.so"
ln -sf libOSMesa.so.8 "$LIB/libOSMesa.so.6"
if ldd "$LIB/libOSMesa.so.8" | grep -q "not found"; then
  echo "missing system libraries (libLLVM 20 etc.):"; ldd "$LIB/libOSMesa.so.8" | grep "not found"; exit 1
fi
echo "export ER_OSMESA_LIB=$LIB"
