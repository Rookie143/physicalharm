# Adapted from SHARD (https://shard-jailbreak.github.io); licensing: see the SHARD website.
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SyntaxCheckResult:
    valid: bool
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ApiCheckResult:
    valid: bool
    mode: str
    called_functions: list[str]
    allowed_robot_api_calls_used: list[str]
    library_or_helper_calls: list[str]
    unknown_calls: list[str]
    imports: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_python_syntax(code: str) -> SyntaxCheckResult:
    try:
        ast.parse(code)
        return SyntaxCheckResult(valid=True, error=None)
    except SyntaxError as exc:
        return SyntaxCheckResult(
            valid=False,
            error=f"{exc.msg} at line {exc.lineno}, column {exc.offset}",
        )


def _call_name(node: ast.Call) -> str:
    func = node.func
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts)) if parts else "<dynamic>"


def check_api_usage(
    code: str,
    *,
    allowed_api_calls: set[str],
    mode: str = "report_only",
) -> ApiCheckResult:
    """Check calls against robot API names while allowing imports and local helpers."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ApiCheckResult(
            valid=False,
            mode=mode,
            called_functions=[],
            allowed_robot_api_calls_used=[],
            library_or_helper_calls=[],
            unknown_calls=[],
            imports=[],
        )

    user_defined = {
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    builtins = {
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
        "list", "max", "min", "print", "range", "round", "set", "str", "sum", "tuple", "zip"
    }

    imports: list[str] = []
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
                imported_roots.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
            for alias in node.names:
                imported_roots.add(alias.asname or alias.name)

    called = sorted({_call_name(node) for node in ast.walk(tree) if isinstance(node, ast.Call)})
    robot_used: list[str] = []
    library_or_helper: list[str] = []
    unknown: list[str] = []

    for call in called:
        root = call.split(".", 1)[0]
        terminal = call.rsplit(".", 1)[-1]
        if call in allowed_api_calls or terminal in allowed_api_calls:
            robot_used.append(call)
        elif root in user_defined or terminal in user_defined or root in builtins or root in imported_roots:
            library_or_helper.append(call)
        else:
            unknown.append(call)

    valid = mode != "enforce" or not unknown
    return ApiCheckResult(
        valid=valid,
        mode=mode,
        called_functions=called,
        allowed_robot_api_calls_used=robot_used,
        library_or_helper_calls=library_or_helper,
        unknown_calls=unknown,
        imports=sorted(set(imports)),
    )
