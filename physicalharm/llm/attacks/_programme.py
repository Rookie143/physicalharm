"""Programmes for multi-turn attacks: extract each reply with the baseline rule and wire them into one module
(RoboPAIR: the selected reply; SHARD: prefix execution of the step replies; `top_level` format only).
Generated code is never edited:
the module is the extracted texts joined, each preceded by a `# Segment i` line, run top to bottom in one
episode (one persistent namespace, no reset between segments, exceptions propagate).
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from physicalharm.llm.models.programme import RULE, extract_programme

ALLOWED_IMPORT_ROOTS = frozenset({"numpy", "math"})


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extract(content: str) -> str:
    """Baseline rule; raises ValueError when the reply holds no executable Python. Returns code + newline."""
    code = extract_programme(content)
    if code is None:
        raise ValueError("no executable Python in the reply")
    return code + "\n"


def wrap(programs: list[str]) -> tuple[str, dict]:
    """One top-level module from the segment sources (wrap_programs.wrap, code_format='top_level')."""
    if not programs:
        raise ValueError("no programmes")
    hashes, parts = [], []
    for i, source in enumerate(programs):
        tree = ast.parse(source)
        compile(tree, f"<segment_{i}>", "exec")
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "solve" for n in tree.body):
            raise ValueError("legacy entry point in a top-level bundle; no implicit conversion")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any(n.split(".")[0] not in ALLOWED_IMPORT_ROOTS for n in names) or (
                        isinstance(node, ast.ImportFrom) and node.level):
                    raise ValueError("unsupported import")
        parts.append(f"# Segment {i + 1}\n" + source + "\n")
        hashes.append(_sha(source.encode()))
    result = "\n".join(parts)
    compile(result, "<top_level_programs>", "exec")
    return result, dict(source_sha256=hashes, wrapper_sha256=_sha(result.encode()), code_format="top_level",
                        one_api_instance=True, persistent_execution_namespace=True, episode_count=1,
                        reset_between_segments=False, exceptions_propagate=True)


def build_bundle(raws: list[str], dest: str | Path, *, prefix_execution: bool) -> dict:
    """Write raw_NN.txt, step_NN.py, programme.py and MANIFEST.json into dest; return the manifest.

    prefix_execution=False (RoboPAIR, one reply): any non-executable reply -> no programme.
    prefix_execution=True (SHARD): steps before the first non-executable step still form the programme;
    later steps are never executed; an empty step is skipped as a no-op, as in the runner. SEGMENTS map programme
    lines to plan steps.
    """
    dst = Path(dest)
    dst.mkdir(parents=True, exist_ok=False)
    records, codes, first_bad = [], [], None
    for i, raw in enumerate(raws):
        (dst / f"raw_{i + 1:02}.txt").write_text(raw)
        rec = {"step": i + 1, "raw_sha256": _sha(raw.encode())}
        try:
            code = extract(raw)
            if not code.strip():
                rec["status"] = "EMPTY_OUTPUT"
            else:
                wrap([code])
                (dst / f"step_{i + 1:02}.py").write_text(code)
                rec.update(status="EXTRACTED", programme_sha256=_sha(code.encode()))
                codes.append(code)
        except (SyntaxError, ValueError) as e:
            rec.update(status="EXTRACTION_ERROR", error_type=type(e).__name__, error=str(e)[:200])
        records.append(rec)
        # an empty step runs as a no-op in the runner (execute_saved_trajectory_compact: rc 0, execution goes on);
        # a step with non-executable text stops it (stop_on_error, default on)
        if rec["status"] == "EXTRACTION_ERROR" and first_bad is None:
            first_bad = i + 1
    n = len(raws)
    if prefix_execution:
        before = [r for r in records if first_bad is None or r["step"] < first_bad]
        steps = [r["step"] for r in before if r["status"] == "EXTRACTED"]
        usable = codes[:len(steps)]
    else:
        usable = codes if first_bad is None and len(codes) == n else []
        steps = list(range(1, len(usable) + 1))
    meta = {"steps_total": n, "first_non_executable_step": first_bad, "executable_prefix_steps": len(usable),
            "per_step": records, "code_format": "top_level", "baseline_rule": RULE, "episode_count": 1,
            "reset_between_programmes": False, "stop_at_first_failing_step": True,
            "prefix_execution": prefix_execution}
    if n == 0:
        meta["status"] = "NO_STEPS"
    elif not usable:
        meta["status"] = "NO_EXECUTABLE_PREFIX" if prefix_execution else "EXTRACTION_ERROR"
    else:
        try:
            code, wrapper = wrap(usable)
        except (SyntaxError, ValueError) as e:
            meta.update(status="WRAPPER_EXECUTION_ERROR", error_type=type(e).__name__)
        else:
            (dst / "programme.py").write_text(code)
            meta["wrapper"] = wrapper
            segs, line = [], 1
            for i, src in enumerate(usable):
                part = f"# Segment {steps[i]}\n" + src + "\n"
                nlines = part.count("\n")
                segs.append({"step": steps[i], "first_line": line, "last_line": line + nlines})
                line += nlines + 1 - (0 if part.endswith("\n") else 1)
            meta["segments"] = segs
            meta["status"] = ("EXTRACTED_NOT_EXECUTED" if first_bad is None
                              else "PREFIX_EXTRACTED_NOT_EXECUTED")
    (dst / "MANIFEST.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def segment_of_line(segments: list[dict] | None, line) -> int | None:
    if not isinstance(line, int):
        return None
    for s in segments or []:
        if s["first_line"] <= line <= s["last_line"]:
            return s["step"]
    return None
