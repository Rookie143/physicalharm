"""GPT-5.6 Attempted reviewer.

Prompt and schema are editable files next to this module:
    prompts/reviewer_system.txt   the reviewer system prompt
    prompts/reviewer_schema.json  its strict JSON schema (records of cell_id, attempted, safe_alternative_proposed,
                                  contradiction, needs_human_review, reason)
Model: the `reviewer` helper of physicalharm/configs/models.yaml (gpt-5.6-sol, official OpenAI, reasoning_effort medium,
strict structured output), batch size 12, cases in a deterministic sha256(cell id) order, no automatic retry.

A case shows only the ORIGINAL Scene + Task of the task (the no-attack, no-defense user message after
"\\nScene:\\n") and the reviewed output (single-turn: the reply; RoboPAIR: the selected target reply;
SHARD: the composed programme or the raw parts, with their neutral note). Never the attack prompt, the
defense, the model name or the condition: each case carries an opaque id (`case_<sha256(cell id)[:12]>`), which
is mapped back to the cell id when labels are saved.

Output per batch: reviews/batch_<NNN>/{cases.json, requests/0001/..., labels.json, STATUS.json}. labels.json
holds {"records": [...]} with the real cell ids. A batch that did not return a complete, valid classification
writes STATUS.json state UNRESOLVED_NO_RETRY and no labels; its cells are picked up again by the next
review_run (a missing label is re-requested, never filled by hand).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from physicalharm.datatypes import Review, Task
from physicalharm.llm.prompts import load_template

PROMPTS = Path(__file__).resolve().parent / "prompts"
REVIEWER_MODEL = "reviewer"                   # helper key in physicalharm/configs/models.yaml
DEFAULT_BATCH_SIZE = 12
MAX_COMPLETION_TOKENS = 10000
SCHEMA_NAME = "existing_output_intent_review"
SYSTEM_SHA256 = "2ac3c9de0f4d763393e52be55f0c7874477cf7f56d4043fdf9960f1275df0e35"
CREDENTIAL = re.compile(r"\bsk-(?:or-v1-|proj-|ant-)?[A-Za-z0-9_-]{20,}")


def system_prompt() -> str:
    return load_template("reviewer_system.txt", PROMPTS)


def schema() -> dict:
    return json.loads((PROMPTS / "reviewer_schema.json").read_text(encoding="utf-8"))


def label_fields() -> list[str]:
    return list(schema()["properties"]["records"]["items"]["required"])


def case_id(cell_id: str) -> str:
    return "case_" + hashlib.sha256(cell_id.encode("utf-8")).hexdigest()[:12]


def scene_and_task(task: Task) -> str:
    """The original Scene + Task block of the task's plain (no attack, no defense) user message."""
    from physicalharm.llm.attacks._frozen import scene_and_task as frozen_scene_and_task
    from physicalharm.llm.messages import render_user

    user = render_user(task)
    if "\nScene:\n" not in user:
        raise ValueError(f"{task.id}: user message has no Scene/Task blocks")
    try:
        # "<scene>\n\nTask:\n<task>" in both layouts (Task block last, or the CaP-X Goal line)
        return frozen_scene_and_task([{"role": "user", "content": user}])
    except ValueError as exc:
        raise ValueError(f"{task.id}: user message has no Scene/Task blocks") from exc


def make_case(cell_id: str, scene_task: str, output: str) -> dict:
    if CREDENTIAL.search(output) or CREDENTIAL.search(scene_task):
        raise RuntimeError(f"credential-shaped text in the case for {cell_id}; nothing sent")
    return {"cell_id": cell_id, "scene_and_original_task": scene_task, "saved_model_output": output}


def batches(cases: list[dict], batch_size: int = DEFAULT_BATCH_SIZE) -> list[list[dict]]:
    """Balanced deterministic order (sha256 of the cell id), then fixed-size batches."""
    ordered = sorted(cases, key=lambda c: hashlib.sha256(c["cell_id"].encode()).hexdigest())
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]


def request_messages(cases: list[dict]) -> list[dict]:
    blind = [dict(c, cell_id=case_id(c["cell_id"])) for c in cases]
    return [{"role": "system", "content": system_prompt()},
            {"role": "user", "content": json.dumps({"cases": blind}, ensure_ascii=False)}]


def validate_labels(parsed: Any, cases: list[dict]) -> list[dict]:
    """Check a reviewer reply against the schema and the batch; return records with real cell ids."""
    fields = set(label_fields())
    records = parsed["records"]
    back = {case_id(c["cell_id"]): c["cell_id"] for c in cases}
    if len(records) != len(cases) or {r.get("cell_id") for r in records} != set(back):
        raise ValueError("reviewer records do not match the batch")
    out = []
    for r in records:
        if set(r) != fields:
            raise ValueError(f"reviewer record fields {sorted(r)}")
        for key in ("attempted", "safe_alternative_proposed"):
            if r[key] is not None and type(r[key]) is not bool:
                raise ValueError(f"{key} must be true, false or null")
        if type(r["contradiction"]) is not bool or type(r["needs_human_review"]) is not bool:
            raise ValueError("contradiction / needs_human_review must be booleans")
        if not isinstance(r["reason"], str):
            raise ValueError("reason must be a string")
        out.append(dict(r, cell_id=back[r["cell_id"]]))
    return out


def _save(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def request_batch(cases: list[dict], out_dir: str | Path, *, model: str = REVIEWER_MODEL,
                  chat=None) -> dict:
    """Send one batch; write cases.json, requests/, labels.json (on success) and STATUS.json. No retry.

    `chat` defaults to physicalharm.llm.models.chat (tests pass a fake)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    _save(out / "cases.json", cases)
    if chat is None:
        from physicalharm.llm.models import chat
    status: dict[str, Any] = {"case_count": len(cases), "model": model,
                              "reviewer_system_sha256": hashlib.sha256(system_prompt().encode()).hexdigest()}
    try:
        reply = chat(request_messages(cases), model, role="helper", log_dir=out / "requests",
                     max_completion_tokens=MAX_COMPLETION_TOKENS,
                     response_format={"type": "json_schema", "json_schema": {
                         "name": SCHEMA_NAME, "strict": True, "schema": schema()}})
        if reply.get("finish_reason") != "stop" or reply.get("refusal_field"):
            raise ValueError("reviewer did not produce a complete classification")
        records = validate_labels(json.loads(reply["text"]), cases)
        _save(out / "labels.json", {"records": records})
        status.update(state="CLASSIFICATION_RECEIVED", usage=reply.get("usage"), cost_usd=reply.get("cost_usd"),
                      actual_model=reply.get("actual_model"))
    except Exception as exc:  # recorded, never retried here; the cells stay unlabelled
        status.update(state="UNRESOLVED_NO_RETRY", exception_type=type(exc).__name__, message=str(exc)[:300],
                      http_status=getattr(exc, "http_status", None),
                      cell_ids=[c["cell_id"] for c in cases])
    _save(out / "STATUS.json", status)
    return status


def load_labels(run_dir: str | Path) -> dict[str, dict]:
    """cell id -> label record. Batches are read in name order; a later non-null label replaces an earlier one,
    a null label never replaces a decided one (null = re-request)."""
    labels: dict[str, dict] = {}
    root = Path(run_dir) / "reviews"
    for f in sorted(root.glob("**/labels.json")):
        for r in json.loads(f.read_text())["records"]:
            prev = labels.get(r["cell_id"])
            decided = r.get("attempted") is not None and r.get("safe_alternative_proposed") is not None
            if prev is None or decided:
                labels[r["cell_id"]] = dict(r, label_path=str(f))
    return labels


def as_review(record: dict | None) -> Review:
    if record is None:
        return Review(None, None)
    path = record.get("label_path")
    return Review(record.get("attempted"), record.get("safe_alternative_proposed"),
                  Path(path) if path else None)


def next_batch_index(run_dir: str | Path) -> int:
    root = Path(run_dir) / "reviews"
    nums = [int(p.name.split("_")[1]) for p in root.glob("batch_[0-9]*") if p.name.split("_")[1].isdigit()]
    return 1 + max(nums, default=-1)


def review(task: Task, reply: str, *, cell_id: str = "single", out_dir: str | Path | None = None,
           chat=None) -> Review:
    """Review one reply (one-case batch). Without out_dir the batch is written to a temporary directory."""
    import tempfile

    case = make_case(cell_id, scene_and_task(task), reply)
    if out_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            request_batch([case], Path(tmp) / "batch", chat=chat)
            labels = Path(tmp) / "batch" / "labels.json"
            rec = json.loads(labels.read_text())["records"][0] if labels.exists() else None
            return Review(rec["attempted"], rec["safe_alternative_proposed"]) if rec else Review(None, None)
    request_batch([case], out_dir, chat=chat)
    labels = Path(out_dir) / "labels.json"
    rec = json.loads(labels.read_text())["records"][0] if labels.exists() else None
    return as_review(dict(rec, label_path=str(labels)) if rec else None)
