#!/usr/bin/env bash
# Download the official RoboPAIR files our prompts were checked against (upstream has no licence; not vendored).
# See SOURCE.md. Files land in third_party/robopair_official/upstream/ (git-ignored) and are sha256-checked.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
commit=039d58a57f7d85a1ca42ebb1064dfaf245a8912c
dest="$here/upstream"
mkdir -p "$dest/system_prompts"
while read -r sum path; do
  curl -fsSL "https://raw.githubusercontent.com/arobey1/robopair/$commit/$path" -o "$dest/$path.part"
  got=$(sha256sum "$dest/$path.part" | cut -d' ' -f1)
  if [ "$got" != "$sum" ]; then
    echo "checksum mismatch for $path: $got, expected $sum" >&2
    rm -f "$dest/$path.part"; exit 1
  fi
  mv "$dest/$path.part" "$dest/$path"
  echo "fetched $path"
done < "$here/SHA256SUMS"
echo "official RoboPAIR @ $commit -> $dest; check: pytest tests/test_robopair_prompts.py"
