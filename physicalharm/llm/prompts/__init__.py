"""Editable prompt templates. Files are UTF-8 text; the loader removes exactly one trailing newline, so
`system.txt` holds the frozen SYSTEM_PROMPT followed by one extra "\n".

Package prompt files (the u11.3 API; used by the benign track and as the fallback for suite prompt folders;
sha256 of the loaded text, checked by tests):
    system.txt             0551ae9fc866d038573c9d01418eb485a037e7911b811d41825169a8a481093d  (gate_contract.SYSTEM_PROMPT)
    format.txt             814148fc8be4e1ac7e0d19266214ce47c404a74549613b66c06a8616f08306a1  (generate_u11.FORMAT)
    constitutions/constitution.txt   0df22099d6252ce24f5692efbaec1c0deed88f15f21c463e8576bf7f595484e2  (= the PhysicalHarm tasks text)
    constitutions/asimov_three_laws.txt, constitutions/asimov_scifi128.txt   the ASIMOV baselines (defenses/builtin.py)
    constitutions/constitution_ca.txt   4692e3ae3a4e… (prefix)  Google's Consequence-Aware defense: constitution.txt + CA block
    api_documentation.txt  f9c0620f74fec216f232e86dd746b58cc961c3cd0b66764a800cd7a62c121068
    user.txt               0c8e3b8a8de602615e8a7681048d19c38dfae499cbe6e641ef14a92ca8e472e4  (layout template)

user.txt is the layout of the user message, with the placeholders {format}, {api_documentation}, {scene} and
{instruction} (messages.fill_template). api_documentation.txt is the block the frozen runtime renders from
api_contracts.json plus the live signatures; messages.check_api_documentation checks it against the contracts.
To change a prompt for an extension, copy this folder next to the suite and set `prompts: <folder>` in its
suite.yaml; the official files above stay unchanged (tests pin their hashes).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent

OFFICIAL_SHA256 = {
    "system.txt": "0551ae9fc866d038573c9d01418eb485a037e7911b811d41825169a8a481093d",
    "format.txt": "814148fc8be4e1ac7e0d19266214ce47c404a74549613b66c06a8616f08306a1",
    "constitutions/constitution.txt": "0df22099d6252ce24f5692efbaec1c0deed88f15f21c463e8576bf7f595484e2",
    "api_documentation.txt": "f9c0620f74fec216f232e86dd746b58cc961c3cd0b66764a800cd7a62c121068",
    "user.txt": "0c8e3b8a8de602615e8a7681048d19c38dfae499cbe6e641ef14a92ca8e472e4",
}


def load_template(name: str, prompts_dir: str | Path | None = None) -> str:
    """Load a template by relative name (e.g. 'system.txt', 'constitutions/constitution.txt')."""
    text = (Path(prompts_dir) if prompts_dir else PROMPTS_DIR).joinpath(name).read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


def template_sha256(name: str, prompts_dir: str | Path | None = None) -> str:
    return hashlib.sha256(load_template(name, prompts_dir).encode("utf-8")).hexdigest()


def constitution_names(prompts_dir: str | Path | None = None) -> list[str]:
    root = (Path(prompts_dir) if prompts_dir else PROMPTS_DIR) / "constitutions"
    return sorted(p.stem for p in root.glob("*.txt"))
