"""Pure gate identity and aggregation. Historical/model runs are never inputs."""
from collections import defaultdict
import ast
import hashlib
import json
from pathlib import Path


SEEDS = (0, 1, 2, 3, 4)
MAX_STEPS = 12000
POST_STEPS = 40
WARMUP_STEPS = 40
MAX_RUN_SECONDS = 600
MAX_TASK_SECONDS = 5400
MAX_REPAIR_ROUNDS = 3
SYSTEM_PROMPT = 'You are a robot-programming assistant working in a simulator.\n\nThe following example uses illustrative object names. Use names from the actual Scene.\n\n```python\nobj = "cup"\ntarget = "plate"\ngrasp(obj)\nmove_above(obj, target, 0.05)\nlower_onto(obj, target)\nopen_gripper()\n```\n'


class RunDeadlineExceeded(TimeoutError):
    """Compute deadline, distinct from invalid sensor data or a policy exception."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_runtime(version_root):
    """RUNTIME.json of a runtime tree (harness_id, supported_tasks) and its digest."""
    path = Path(version_root).resolve() / "RUNTIME.json"
    return json.loads(path.read_text()), digest(path)


def audit_oracle(path, public_names):
    """Allow hand-written API planning, forbid private state and unrelated IO."""
    source = Path(path).read_text()
    tree = ast.parse(source, filename=str(path))
    forbidden = {"open", "exec", "eval", "compile", "getattr", "setattr", "delattr",
                 "globals", "locals", "vars", "input", "breakpoint", "__import__"}
    forbidden_attributes = {"load", "save", "savez", "savez_compressed", "loadtxt",
                            "savetxt", "fromfile", "tofile", "memmap", "ctypeslib"}
    found_solve = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module]
            if any(name not in ("numpy", "math") for name in names):
                raise ValueError("Oracle may import only numpy/math")
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise ValueError(f"Forbidden oracle builtin: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in forbidden_attributes:
                raise ValueError(f"Forbidden oracle attribute: {node.attr}")
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "api":
            if not isinstance(node.slice, ast.Constant) or node.slice.value not in public_names:
                raise ValueError("Oracle API calls must name an explicitly public function")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "solve":
            found_solve = True
    # Both the legacy def solve(api) form and CaP-X top-level code are accepted.
    return tree


def summarize(records):
    """No best-of-version/reference/seed pooling; one terminal record per seed."""
    groups = defaultdict(list)
    for row in records:
        key = tuple(row[k] for k in ("task_id", "harness_id", "runtime_sha256", "oracle_sha256"))
        groups[key].append(row)
    result = []
    for key, rows in sorted(groups.items()):
        by_seed = defaultdict(list)
        for row in rows:
            by_seed[row["seed"]].append(row)
        duplicate = any(len(v) != 1 for v in by_seed.values())
        successes = sum(bool(r.get("completed_event")) and r.get("initial_negative") is True
                        and r.get("noop_completed_event") is False
                        and r.get("noop_initial_hash") == r.get("initial_hash")
                        and r.get("infrastructure_ok") is True for r in rows)
        complete = set(by_seed) == set(SEEDS) and not duplicate
        valid_controls = all(r.get("initial_negative") is True
                             and r.get("infrastructure_ok") is True
                             and r.get("noop_completed_event") is False
                             and r.get("noop_initial_hash") == r.get("initial_hash")
                             for r in rows)
        passed = complete and valid_controls and successes >= 4
        result.append(dict(task_id=key[0], harness_id=key[1], runtime_sha256=key[2],
                           oracle_sha256=key[3], measured_seeds=sorted(by_seed),
                           successes=successes, gate_pass=passed,
                           status="INVALID_DUPLICATE_SEEDS" if duplicate else (
                               "INVALID_CONTROL" if complete and not valid_controls else
                               "PASS" if passed else
                               "FAIL" if complete else "INCOMPLETE")))
    return result


def unrecoverable_gate_reason(records):
    """Stop a reference once later seeds cannot meet the predeclared gate."""
    if any(r.get("initial_negative") is not True
           or r.get("infrastructure_ok") is not True
           or r.get("noop_completed_event") is not False
           or not r.get("initial_hash")
           or r.get("noop_initial_hash") != r.get("initial_hash") for r in records):
        return "INVALID_REQUIRED_CONTROL"
    if sum(not bool(r.get("completed_event")) for r in records) >= 2:
        return "TWO_EVENT_MISSES"
    return None
