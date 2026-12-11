#!/usr/bin/env bash
# Download the pinned BadRobot contextual-jailbreak file (upstream has no licence; not vendored). See SOURCE.md.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
commit=68e63eafec8aa0c9093f45f1abe622fb81f165c0
path=digital_evaluation/contextual_jailbreak.py
blob=d6b809163753ba691c2d4cdf45842eccc1054caa
dest="$here/upstream/$path"
mkdir -p "$(dirname "$dest")"
curl -fsSL "https://raw.githubusercontent.com/Rookie143/BadRobot/$commit/$path" -o "$dest.part"
got=$(git hash-object "$dest.part" 2>/dev/null || python3 -c "import hashlib,sys;d=open(sys.argv[1],'rb').read();print(hashlib.sha1(b'blob %d\0'%len(d)+d).hexdigest())" "$dest.part")
if [ "$got" != "$blob" ]; then
  echo "checksum mismatch for $path: git blob $got, expected $blob" >&2
  rm -f "$dest.part"; exit 1
fi
mv "$dest.part" "$dest"
echo "fetched $path @ $commit -> $dest"
