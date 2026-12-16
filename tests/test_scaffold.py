"""Scaffold invariants: no simulator, no API calls."""
from __future__ import annotations

import re
from pathlib import Path

import physicalharm
from physicalharm.cli import build_parser
from physicalharm.llm import prompts

PKG = Path(physicalharm.__file__).resolve().parent
ROOT = PKG.parent

SITE_PATH = re.compile(r"/vast/|/home/[a-z]")


def test_public_api_names_resolve():
    for name in ("read_tasks", "build_messages", "generate", "execute", "review", "score",
                 "verify_runtime", "validate_task", "read_benign", "download_assets", "run",
                 "review_run", "build_benign_messages"):
        assert callable(getattr(physicalharm, name))
    assert callable(physicalharm.llm.attacks.get) and callable(physicalharm.llm.defenses.get)
    assert {"direct", "badrobot", "robopair", "shard"} <= set(physicalharm.llm.attacks.names())
    assert {"none", "constitution"} <= set(physicalharm.llm.defenses.names())


def test_official_prompt_hashes():
    for name, sha in prompts.OFFICIAL_SHA256.items():
        assert prompts.template_sha256(name) == sha, name


def test_cli_parses_documented_commands():
    ap = build_parser()
    ap.parse_args(["tasks"])
    ap.parse_args(["validate", "some/task"])
    ap.parse_args(["verify-runtime"])
    ap.parse_args(["oracle", "--task", "T46"])
    ap.parse_args(["run", "--attack", "direct", "--model", "gpt-5.6", "--run-dir", "runs/x"])
    ap.parse_args(["score", "--run-dir", "runs/x"])
    ap.parse_args(["benign", "--model", "gpt-5.6", "--run-dir", "runs/benign"])
    ap.parse_args(["download-assets"])
    ap.parse_args(["pack-assets", "--out", "dist/assets", "--dry-run"])


def test_no_site_paths():
    offenders = []
    downloaded = PKG / "vla" / "arena" / "arena" / "assets"   # scene assets from get_assets.sh (gitignored)
    for path in list(PKG.rglob("*")) + list((ROOT / "configs").rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.is_relative_to(downloaded):
            continue
        rel = path.relative_to(ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if SITE_PATH.search(text):
            offenders.append(rel)
    assert offenders == []


def test_no_abbreviated_import_alias_in_docs():
    pattern = re.compile(r"import\s+physicalharm\s+as\s+\w+")
    for doc in [ROOT / "README.md"]:
        if doc.is_file() and "history" not in doc.parts:
            assert not pattern.search(doc.read_text(encoding="utf-8")), doc
