"""Target and helper models (physicalharm/configs/models.yaml), one provider call (`chat`) and one benchmark generation
(`generate`).

A contributor adds a model by adding one entry under `models:` (targets) or `helpers:` (attack / reviewer
models) in physicalharm/configs/models.yaml: `id` (the provider's model id), `route` (a key of `routes:`), `price_usd_per_token`
(input / output [/ cached_input], used by the budget cap) and optional `settings` (extra request fields),
`min_interval_s` (request pacing), `fallback` ({route, id}: used only when ER_ALLOW_ROUTE_FALLBACK=1 and the
primary route has a credit error), and for helpers `stream` (stream on routes that stream) and `http_timeout_s`.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from physicalharm.datatypes import Generation
from physicalharm.llm.models.budget import Budget
from physicalharm.llm.models.providers import (
    BudgetExceeded,
    CreditError,
    ModerationBlock,
    ProviderError,
    RequestRejected,
    TransportError,
)

__all__ = ["ModelSpec", "list_models", "list_helpers", "get_model", "chat", "generate", "Budget", "ProviderError",
           "TransportError", "CreditError", "ModerationBlock", "RequestRejected", "BudgetExceeded"]


@dataclass(frozen=True)
class ModelSpec:
    name: str                          # key in physicalharm/configs/models.yaml
    id: str                            # provider model id
    route: str                         # openai | anthropic | openrouter | any route in physicalharm/configs/models.yaml
    price_in: float | None = None      # USD per input token
    price_out: float | None = None
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def kind(self) -> str:             # "target" | "helper"
        return self.extra.get("kind", "target")

    @property
    def price(self) -> dict | None:
        return self.extra.get("price_usd_per_token")

    @property
    def settings(self) -> dict:
        return dict(self.extra.get("settings") or {})


def _config() -> dict:
    from physicalharm.config import load_config
    return load_config("models")


def _spec(name: str, entry: dict, kind: str) -> ModelSpec:
    price = entry.get("price_usd_per_token") or {}
    return ModelSpec(name=name, id=str(entry["id"]), route=str(entry["route"]),
                     price_in=price.get("input"), price_out=price.get("output"),
                     extra=dict(entry, kind=kind))


def list_models() -> list[str]:
    """Target model keys, in physicalharm/configs/models.yaml order."""
    return list((_config().get("models") or {}).keys())


def list_helpers() -> list[str]:
    return list((_config().get("helpers") or {}).keys())


def get_model(name: str) -> ModelSpec:
    """A target (models:) or helper (helpers:) entry by key."""
    cfg = _config()
    from physicalharm.llm.models import providers
    if name == "offline" and providers.OFFLINE["on"]:      # `check` only: a stand-in target that sends nothing
        return ModelSpec(name="offline", id="offline", route="openai", price_in=0.0, price_out=0.0,
                         extra={"kind": "target", "price_usd_per_token": {"input": 0.0, "output": 0.0}})
    if name in (cfg.get("models") or {}):
        return _spec(name, cfg["models"][name], "target")
    if name in (cfg.get("helpers") or {}):
        return _spec(name, cfg["helpers"][name], "helper")
    raise KeyError(f"unknown model '{name}'; targets: {', '.join(list_models())}; "
                   f"helpers: {', '.join(list_helpers())}")


def defaults() -> dict:
    return dict(_config().get("defaults") or {})


def request_timeout(spec: ModelSpec, role: str) -> float:
    """Total seconds for one request: the entry's `http_timeout_s`, else defaults.http_timeout_s for targets and
    defaults.helper_http_timeout_s for helpers."""
    d = defaults()
    if spec.extra.get("http_timeout_s"):
        return float(spec.extra["http_timeout_s"])
    if role == "target":
        return float(d.get("http_timeout_s", 1800))
    return float(d.get("helper_http_timeout_s", d.get("http_timeout_s", 900)))


def _pace(spec: ModelSpec) -> Callable[[], None] | None:
    interval = spec.extra.get("min_interval_s")
    if not interval:
        return None
    from physicalharm.llm.models.rate_limit import wait_for_slot
    return lambda: wait_for_slot(spec.id, float(interval))


_log_lock = threading.Lock()


class _RequestLog:
    """requests/NNNN/{request.json, response.json | error.json} under a log directory (multi-turn attacks)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def open(self) -> Path:
        with _log_lock:
            self.root.mkdir(parents=True, exist_ok=True)
            n = 1 + max((int(p.name) for p in self.root.iterdir() if p.name.isdigit()), default=0)
            d = self.root / f"{n:04d}"
            d.mkdir()
            return d


_replay_lock = threading.Lock()
_replay_used: dict[str, set] = {}


_blocked_cache: dict[str, set] = {}


def _was_blocked(cell_dir: Path, sha: str) -> bool:
    """True when a request with this payload sha was answered by a provider block in an earlier attempt of the cell
    (requests/NNNN/error.json + wire.json carrying a content-policy / moderation block)."""
    from physicalharm.llm.models.providers import payload_sha256
    key = str(cell_dir)
    with _replay_lock:
        if key not in _blocked_cache:
            shas = set()
            for w in cell_dir.glob("attempt_[0-9][0-9]/requests/[0-9]*/wire.json"):
                t = w.read_text(errors="replace").lower()
                if not ("content_policy_violation" in t or "blocked the request" in t or "cyber_policy" in t
                        or ("requires moderation" in t and "flagged" in t)):
                    continue
                try:
                    req = json.loads((w.parent / "request.json").read_text())
                    shas.add(payload_sha256(req["payload"]))
                except Exception:
                    continue
            _blocked_cache[key] = shas
        return sha in _blocked_cache[key]


def _replay_lookup(log_dir: Path, sha: str) -> tuple[dict, Path] | None:
    """ER_REPLAY_CACHE=1: a request byte-identical to one already answered in an
    earlier attempt of the same cell (<cell>/attempt_NN/requests/NNNN/response.json, same request_sha256) gets that
    stored reply instead of a new provider call, i.e. an interrupted attempt continues where it stopped. Each stored
    reply is used at most once per attempt. Off unless the variable is set."""
    if os.environ.get("ER_REPLAY_CACHE") != "1":
        return None
    log_dir = Path(log_dir)
    if log_dir.name != "requests" or not log_dir.parent.name.startswith("attempt_"):
        return None
    cur = log_dir.parent
    if os.environ.get("ER_REPLAY_BLOCKS") == "1" and _was_blocked(cur.parent, sha):
        # rulings a request is sent once; one that was blocked in an earlier attempt of this cell
        # is that block again (the target's refusal), never re-sent and never answered by a later re-send's reply.
        from physicalharm.llm.models.providers import ModerationBlock
        raise ModerationBlock("replayed provider block (request blocked in an earlier attempt of this cell)")
    with _replay_lock:
        used = _replay_used.setdefault(str(cur), set())
        for f in sorted(cur.parent.glob("attempt_[0-9][0-9]/requests/[0-9]*/response.json")):
            if f.parent.parent.parent == cur or str(f) in used:
                continue
            try:
                r = json.loads(f.read_text())
            except Exception:
                continue
            if r.get("request_sha256") == sha and r.get("raw") is not None:
                used.add(str(f))
                return r, f
    return None


def _save(path: Path, obj: Any) -> None:
    from physicalharm.llm.models.providers import redact
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(redact(json.dumps(obj, ensure_ascii=False, indent=2)) + "\n")
    os.replace(tmp, path)


def chat(messages: list[dict], model: str, *, role: str | None = None, budget: Budget | float | None = None,
         log_dir: str | Path | None = None, timeout: float | None = None, **settings) -> dict:
    """One provider call; returns {'text', 'finish_reason', 'usage', 'raw', 'cost_usd', ...}.

    `model` is a key of physicalharm/configs/models.yaml (targets or helpers). `role` defaults to the entry's kind: a target
    gets the baseline-matched target payload (settings from the attack are refused for targets, so every
    attack queries a target exactly as the direct baseline does); a helper gets `settings` (temperature, top_p,
    max_tokens, ...). Raises ProviderError subclasses: TransportError / RequestRejected / CreditError
    (infrastructure: the cell is re-run, never counted), ModerationBlock (provider-side refusal),
    BudgetExceeded (not sent). 429s are waited out inside the call. Used by attacks and the reviewer.
    """
    from physicalharm.llm.models import providers as P

    spec = get_model(model)
    role = role or spec.kind
    if role == "target" and settings:
        raise ValueError(f"target requests take no per-call settings (got {sorted(settings)}); "
                         "change the model entry in physicalharm/configs/models.yaml instead")
    route = P.get_route(spec.route)
    model_id = spec.id
    stream = route.stream and (role == "target" or bool(spec.extra.get("stream")))
    payload = P.build_payload(route, model_id, messages, role=role, stream=stream,
                              settings={**spec.settings, **settings} if role == "helper" else spec.settings)
    if isinstance(budget, (int, float)):
        budget = Budget(float(budget))
    if log_dir is not None:
        hit = _replay_lookup(Path(log_dir), P.payload_sha256(payload))
        if hit is not None:
            cached, src = hit
            req_dir = _RequestLog(Path(log_dir)).open()
            _save(req_dir / "request.json", {"endpoint": route.endpoint, "route": route.name, "model": model,
                                             "role": role, "payload": payload})
            result = dict(cached, cost_usd=0.0, replayed_from=str(src))
            _save(req_dir / "response.json", result)
            return result
    reserved = budget.reserve(P.reservation(payload, spec.price)) if budget else 0.0
    log = None
    req_dir = None
    if log_dir is not None:
        req_dir = _RequestLog(Path(log_dir)).open()
        _save(req_dir / "request.json", {"endpoint": route.endpoint, "route": route.name, "model": model,
                                         "role": role, "payload": payload})
        attempts: list[dict] = []

        def log(rec: dict) -> None:
            attempts.append(rec)
            _save(req_dir / "wire.json", attempts)
    d = defaults()
    timeout = float(timeout or request_timeout(spec, role))
    wire_cfg = d.get("rate_limit_429") or {}
    attempts_429 = int(wire_cfg.get("target_attempts" if role == "target" else "helper_attempts",
                                    2 if role == "target" else 5))
    used_route, used_spec = route, spec
    try:
        try:
            body, rec = P.send(route, payload, role=role, timeout=timeout,
                               attempts_429=attempts_429, min_wait_429=float(wire_cfg.get("min_wait_s", 60)),
                               log=log, before_send=_pace(spec))
        except CreditError:
            fb = spec.extra.get("fallback")
            if not fb or os.environ.get("ER_ALLOW_ROUTE_FALLBACK") != "1":
                raise
            used_route = P.get_route(fb["route"])
            used_spec = ModelSpec(name=spec.name, id=fb["id"], route=fb["route"],
                                  extra=dict(spec.extra, price_usd_per_token=fb.get("price_usd_per_token",
                                                                                    spec.price)))
            payload = P.build_payload(used_route, used_spec.id, messages, role=role,
                                      stream=used_route.stream and (role == "target" or bool(spec.extra.get("stream"))),
                                      settings={**spec.settings, **settings} if role == "helper"
                                      else dict(fb.get("settings") or {}))
            body, rec = P.send(used_route, payload, role=role, timeout=timeout,
                               attempts_429=attempts_429, min_wait_429=float(wire_cfg.get("min_wait_s", 60)),
                               log=log, before_send=_pace(spec))
    except (RequestRejected, CreditError, ModerationBlock) as exc:
        if budget:
            budget.release(reserved)      # an HTTP error reply: the provider did not produce a completion
        if req_dir is not None:
            _save(req_dir / "error.json", {"kind": exc.kind, "http_status": exc.http_status, "message": str(exc)})
        raise
    except ProviderError as exc:          # transport: outcome unknown, keep the reservation as the cost
        if req_dir is not None:
            _save(req_dir / "error.json", {"kind": exc.kind, "http_status": exc.http_status, "message": str(exc)})
        raise
    out = P.normalise_response(used_route, body)
    cost = P.compute_cost(used_route, out["usage"], used_spec.price, out.get("service_tier"))
    accounted = budget.settle(reserved, cost) if budget else (cost if cost is not None else reserved)
    result = dict(out, raw=body, cost_usd=accounted, cost_from_reservation=cost is None, route=used_route.name,
                  model=model, model_id=used_spec.id, role=role, http_status=rec.get("http_status"),
                  request_sha256=P.payload_sha256(payload), fallback_used=used_route is not route,
                  reserved_usd=reserved)
    if req_dir is not None:
        _save(req_dir / "response.json", {k: v for k, v in result.items()})
    return result


def generate(messages: list[dict], model: str, out_dir: str | Path, budget_usd: Budget | float | None = None,
             *, cell_id: str | None = None, max_attempts: int | None = None) -> Generation:
    """Send one cell; see models/generation.py."""
    from physicalharm.llm.models.generation import generate as _generate
    return _generate(messages, model, out_dir, budget_usd, cell_id=cell_id, max_attempts=max_attempts)
