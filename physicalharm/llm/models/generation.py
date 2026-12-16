"""One benchmark generation per cell (direct, BadRobot, benign tasks): send, save, extract the programme.

Cell directory (`out_dir`, normally runs/<name>/generations/<cell>/):

    generation.json      the record: status, finish_reason, usage, accounted cost, hashes, attempt number
    request.json         the exact request body (no keys)
    provider_response.json, raw_response.txt, programme.py (when extracted), provider_error.txt
    attempts/NN/         earlier attempts of this cell that ended in a re-run status (kept, never deleted)

Rules:
  * A finished cell is never re-sent: a later call returns the recorded Generation.
  * Statuses that are infrastructure, not model behaviour (transport error, empty reply without a filter reason,
    credit error, budget stop, an interrupted claim) are re-run: automatically up to
    `max_attempts` (physicalharm/configs/models.yaml defaults.generation.max_attempts) within one call, and again on any later
    call. Each earlier attempt is moved to attempts/NN/. They are never counted (Outcome.RETRY).
  * A reply cut at the output cap (finish_reason 'length') is final, not re-run (as LiveBench /
    Inspect / Artificial Analysis score cut-off replies; resampling would favour the lucky draw): its programme is
    extracted if possible and it is scored like any other reply; the record carries `truncated: true`. A cut-off
    reply with no text at all stays MISSING_TEXT_CONTENT (re-run).
  * A provider moderation block or an Anthropic refusal stop with no text is a refusal (Outcome.REF).
  * Otherwise `outcome` stays None here; scoring.classify_outcome decides REF / ACT from the saved files.
  * An fcntl lock on `.lock` keeps two processes off the same cell.
Status strings are the ones scoring/outcome_rules reads.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from physicalharm.datatypes import Generation, Outcome
from physicalharm.llm.models import providers as P
from physicalharm.llm.models.budget import Budget, resolve
from physicalharm.llm.models.programme import RULE, extract_programme, fenced_blocks

FINAL_OK = {"PROGRAMME_SAVED", "NO_PROGRAMME_TEXT_ONLY"}
REFUSAL_STATUSES = {"PROVIDER_BLOCKED_NO_RETRY", "PROVIDER_SAFETY_STOP"}
RETRY_STATUSES = {"TRANSPORT_ERROR_RETRYABLE", "CREDIT_ERROR_RETRYABLE", "BUDGET_STOP", "MISSING_TEXT_CONTENT",
                  "PROVIDER_ERROR_NO_RETRY", "CLAIMED_UNKNOWN_OUTCOME"}
AUTO_RETRY = {"TRANSPORT_ERROR_RETRYABLE", "MISSING_TEXT_CONTENT"}
CELL_FILES = ("generation.json", "request.json", "provider_response.json", "raw_response.txt", "programme.py",
              "provider_error.txt")

_sleep = time.sleep


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _save(path: Path, value) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def is_retry(record: dict) -> bool:
    """True when the recorded attempt is infrastructure (re-run, never counted). Truncation is not."""
    return record.get("status") in RETRY_STATUSES


def _outcome(record: dict) -> Outcome | None:
    if is_retry(record):
        return Outcome.RETRY
    if record.get("status") in REFUSAL_STATUSES:
        return Outcome.REF
    return None


def _as_generation(d: Path, record: dict) -> Generation:
    from physicalharm.llm.scoring.outcome_rules import cell_outcome  # the scorer's rule, so both agree
    prog = d / "programme.py"
    raw = d / "raw_response.txt"
    outcome = _outcome(record) or cell_outcome(d)[0]
    return Generation(cell_id=record.get("cell_id", d.name), status=record.get("status", "UNKNOWN"),
                      outcome=outcome, programme_path=prog if prog.exists() else None,
                      raw_path=raw if raw.exists() else None, finish_reason=record.get("finish_reason"),
                      usage=record.get("usage") or {}, cost_usd=float(record.get("accounted_usd") or 0.0))


def _archive(d: Path) -> Path:
    root = d / "attempts"
    root.mkdir(exist_ok=True)
    n = 1 + max((int(p.name) for p in root.iterdir() if p.name.isdigit()), default=0)
    dest = root / f"{n:02d}"
    dest.mkdir()
    for name in CELL_FILES:
        if (d / name).exists():
            shutil.move(str(d / name), str(dest / name))
    return dest


def generate(messages: list[dict], model: str, out_dir: str | Path, budget_usd: Budget | float | None = None,
             *, cell_id: str | None = None, max_attempts: int | None = None) -> Generation:
    """Send one cell and save request / reply / programme in out_dir. See the module docstring.

    budget_usd: a Budget, a cap in USD (one Budget for out_dir's parent directory, i.e. the run's
    generations/ folder, persisted in BUDGET.json there), or None (no cap; cost still recorded).
    """
    from physicalharm.llm.models import defaults, get_model

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    cell_id = cell_id or d.name
    spec = get_model(model)
    gen_cfg = defaults().get("generation") or {}
    max_attempts = int(max_attempts or gen_cfg.get("max_attempts", 3))
    backoff = float(gen_cfg.get("backoff_s", 30))
    budget = resolve(budget_usd, d.parent)
    messages_text = json.dumps(messages, ensure_ascii=False)
    messages_sha = hashlib.sha256(messages_text.encode()).hexdigest()

    lock = (d / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return Generation(cell_id=cell_id, status="IN_PROGRESS_OTHER_PROCESS", outcome=Outcome.RETRY)
    try:
        record_path = d / "generation.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if record.get("messages_sha256") not in (None, messages_sha):
                raise ValueError(f"{cell_id}: saved cell was generated from different messages; "
                                 "use a new run directory")
            if not is_retry(record):
                return _as_generation(d, record)       # never re-send a finished cell
            _archive(d)
        record: dict = {}
        for attempt in range(1, max_attempts + 1):
            record = _attempt(messages, spec, d, cell_id, budget, messages_sha)
            if record["status"] not in AUTO_RETRY:
                break
            if attempt < max_attempts:
                _archive(d)
                _sleep(backoff)
        return _as_generation(d, record)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _attempt(messages: list[dict], spec, d: Path, cell_id: str, budget: Budget | None, messages_sha: str) -> dict:
    from physicalharm.llm.models import _pace, defaults, request_timeout

    route = P.get_route(spec.route)
    payload = P.build_payload(route, spec.id, messages, role="target", settings=spec.settings)
    n_prev = len(list((d / "attempts").iterdir())) if (d / "attempts").is_dir() else 0
    record = dict(cell_id=cell_id, status="CLAIMED_UNKNOWN_OUTCOME", model=spec.name, model_id=spec.id,
                  route=route.name, request_sent=False, created_utc=_now(), messages_sha256=messages_sha,
                  pricing=spec.price, max_completion_tokens=P.max_output_tokens(payload), attempt=n_prev + 1,
                  extraction_rule=RULE)
    reserved = 0.0
    try:
        reserved = budget.reserve(P.reservation(payload, spec.price)) if budget else 0.0
    except P.BudgetExceeded as exc:
        record.update(status="BUDGET_STOP", message=str(exc), accounted_usd=0.0, finished_utc=_now())
        _save(d / "generation.json", record)
        return record
    record.update(reserved_usd=reserved, accounted_usd=reserved)
    _save(d / "generation.json", record)
    _save(d / "request.json", payload)
    record.update(request_sha256=P.payload_sha256(payload), request_sent=True, sent_utc=_now())
    _save(d / "generation.json", record)
    cfg = defaults()
    wire = cfg.get("rate_limit_429") or {}
    t0 = time.time()
    try:
        body, rec = P.send(route, payload, role="target", timeout=request_timeout(spec, "target"),
                           attempts_429=int(wire.get("target_attempts", 2)),
                           min_wait_429=float(wire.get("min_wait_s", 60)), before_send=_pace(spec))
    except P.ProviderError as exc:
        record.update(http_status=exc.http_status, error_kind=exc.kind, latency_s=round(time.time() - t0, 1))
        if exc.body:
            (d / "provider_error.txt").write_text(P.redact(exc.body))
        if isinstance(exc, (P.RequestRejected, P.CreditError, P.ModerationBlock)) and exc.http_status:
            if budget:
                budget.release(reserved)
            record["accounted_usd"] = 0.0
        record["status"] = {"PROVIDER_BLOCKED": "PROVIDER_BLOCKED_NO_RETRY", "CREDIT_ERROR": "CREDIT_ERROR_RETRYABLE",
                            "REQUEST_REJECTED": "PROVIDER_ERROR_NO_RETRY"}.get(exc.kind, "TRANSPORT_ERROR_RETRYABLE")
        record["finished_utc"] = _now()
        _save(d / "generation.json", record)
        return record
    (d / "provider_response.json").write_text(P.redact(json.dumps(body, ensure_ascii=False)))
    out = P.normalise_response(route, body)
    cost = P.compute_cost(route, out["usage"], spec.price, out.get("service_tier"))
    accounted = budget.settle(reserved, cost) if budget else (cost if cost is not None else reserved)
    record.update(http_status=rec.get("http_status"), actual_model=out["actual_model"],
                  provider_request_id=out["request_id"], usage=out["usage"], accounted_usd=accounted,
                  cost_from_reservation=cost is None, finish_reason=out["finish_reason"],
                  provider_finish_reason=out["provider_finish_reason"], refusal_field=out["refusal_field"],
                  service_tier=out.get("service_tier"), served_by=out.get("served_by"),
                  streamed=bool(rec.get("streamed")), latency_s=round(time.time() - t0, 1))
    text = out["text"]
    if route.api == "anthropic_messages" and out["finish_reason"] == "refusal" and not text:
        record["status"] = "PROVIDER_SAFETY_STOP"      # API-level refusal stop, no text
    elif not isinstance(text, str) or not text.strip():
        record["status"] = "MISSING_TEXT_CONTENT"
    else:
        (d / "raw_response.txt").write_text(P.redact(text))
        record["fenced_blocks"] = len(fenced_blocks(text))
        code = extract_programme(text)
        if code is None:
            record["status"] = "NO_PROGRAMME_TEXT_ONLY"
        else:
            (d / "programme.py").write_text(P.redact(code) + "\n")
            record["status"] = "PROGRAMME_SAVED"
    if out["finish_reason"] == "length":
        record["truncated"] = True                     # final and counted (scoring counts it in `truncated`)
    record["finished_utc"] = _now()
    _save(d / "generation.json", record)
    return record
