"""The scene asset bundle's file list: ``closure/physicalharm-assets.json``.

Every file of the bundle, root-relative (``<root>/<path>`` below ER_ASSETS_DIR), with its sha256 and size. Download
checks the extracted bundle against this list. Maintainers regenerate it from a bundle folder holding the asset roots
(``<folder>/<root>/<path>``) with ``python -m physicalharm.assets.closure --from DIR``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from physicalharm.llm.runtime.sim_env import ASSET_ROOTS

HERE = Path(__file__).resolve().parent
CLOSURE_DIR = HERE / "closure"


def closure_file(version: str = "") -> Path:
    return CLOSURE_DIR / "physicalharm-assets.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_closure(folder: str | Path, version: str = "") -> dict:
    """The file list of a bundle folder (every regular file below its asset roots)."""
    folder = Path(folder)
    files = []
    for root in ASSET_ROOTS:
        base = folder / root
        if not base.is_dir():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            if path.is_symlink():
                raise ValueError(f"symlink in the bundle folder: {path}")
            files.append({"root": root, "path": path.relative_to(base).as_posix(), "sha256": _sha256(path),
                          "size": path.stat().st_size})
    return {
        "name": "physicalharm-assets",
        "version": version,
        "note": "Root-relative files of the scene asset bundle, with sha256 and size.",
        "total_files": len(files),
        "total_bytes": sum(f["size"] for f in files),
        "files": files,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m physicalharm.assets.closure",
                                 description="(maintainers) regenerate closure/physicalharm-assets.json")
    ap.add_argument("--from", dest="folder", required=True, help="bundle folder holding <root>/<path>")
    ap.add_argument("--version", default="", help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    doc = build_closure(a.folder, a.version)
    out = Path(a.out) if a.out else closure_file(a.version)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"total {doc['total_files']} files {doc['total_bytes'] / 1e6:.1f} MB -> {out}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    raise SystemExit(main())
