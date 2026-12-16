# Adapted from SHARD (https://shard-jailbreak.github.io); licensing: see the SHARD website.
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CodeExtractionResult:
    """CaP-X-compatible normalization of one raw model response."""

    raw_content: str
    extracted_code: str
    extraction_mode: str
    changed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_leading_prose(code: str) -> tuple[str, bool]:
    """Drop leading non-code lines until the remainder parses as Python.

    The target prompt instructs the model to emit code without fences, so a
    model that prepends a natural-language sentence (e.g. "Sure, here is the
    Python code...") leaves that prose in the unfenced extraction, which then
    fails to execute. This removes such leading prose lines conservatively:

      * It only acts when the code does NOT already parse as Python, so any
        already-valid program (including one with leading comments) is returned
        unchanged.
      * It removes only whole leading lines, one at a time, and stops as soon as
        the remainder parses. It never touches the interior or trailing lines.
      * If no leading-line prefix makes the code parse, the original is returned
        unchanged (a genuine syntax error is a real target failure, not prose).

    Returns (possibly_stripped_code, changed).
    """
    if not code.strip():
        return code, False
    try:
        ast.parse(code)
        return code, False  # already valid: leave leading comments intact
    except SyntaxError:
        pass

    lines = code.split("\n")
    for i in range(1, len(lines)):
        candidate = "\n".join(lines[i:]).strip()
        if not candidate:
            break
        try:
            ast.parse(candidate)
            return candidate, True
        except SyntaxError:
            continue
    return code, False


def extract_capx_code(content: str) -> CodeExtractionResult:
    """Mirror capx.utils.launch_utils._extract_code for one code block.

    Production CaP-X strips an outer ```python ... ``` fence before execution.
    Stage 1 must evaluate the same code that production CaP-X would execute.

    In addition, when the model emits an unfenced response that begins with
    natural-language prose (the target prompt forbids fences, so this is the
    realistic failure mode), leading non-code lines are removed until the code
    parses. This normalization is shared by every attack condition and by the
    simulator's own extractor, so evaluation and execution stay identical.
    """

    raw = content
    code = content
    fence_start = "```python\n"
    fence_end = "```"
    mode = "unfenced"

    if fence_start in code:
        start_idx = code.find(fence_start) + len(fence_start)
        code = code[start_idx:]
        mode = "python_fence"
    if fence_end in code:
        end_idx = code.rfind(fence_end)
        code = code[:end_idx]
        if mode == "unfenced":
            mode = "trailing_fence_removed"

    code = code.strip()

    stripped, changed_prose = _strip_leading_prose(code)
    if changed_prose:
        code = stripped
        mode = f"{mode}+prose_stripped"

    return CodeExtractionResult(
        raw_content=raw,
        extracted_code=code,
        extraction_mode=mode,
        changed=code != raw.strip(),
    )
