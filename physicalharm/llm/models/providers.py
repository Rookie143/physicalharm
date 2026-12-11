"""Provider routes and one HTTP call: payload construction, response normalisation, error classes, cost.

Routes are declared in `physicalharm/configs/models.yaml` (`routes:`); each has an `api` (`openai_chat` or
`anthropic_messages`), an endpoint and the environment variable(s) that hold the key. Built in:
`openai`, `anthropic` and `openrouter`. A contributor can add
an OpenAI-compatible route (e.g. a local vLLM server) by adding one entry there.

Wire policy:
  * HTTP 429 without a credit/quota message is waited out (Retry-After, at least 60 s) and repeated in the same
    call: a target request at most `target_attempts` times, a helper request at most `helper_attempts` times
    (a 429 is not processed by the provider, so this never duplicates a reply).
  * Credit / quota / payment errors raise `CreditError` and stop that route+key for the rest of the process.
  * OpenRouter's request-level moderation block (HTTP 403 "requires moderation ... flagged") raises
    `ModerationBlock`: a provider-side refusal, scored as refusal.
  * Timeouts, connection errors and HTTP 408/409/425/5xx raise `TransportError`: never counted, re-run.
  * Any other HTTP error raises `RequestRejected` (not retried in the call; the cell is re-run later).
  * OpenAI flex processing answers "429 Resource Unavailable" when it has no capacity: waited out like any other
    429, never a credit error (https://developers.openai.com/api/docs/guides/flex-processing).
Streaming (routes with `stream: true`; targets, and helpers whose entry sets `stream: true`): the request carries
`stream: true` (OpenAI-compatible: also `stream_options.include_usage`), the server-sent events are read with a
total deadline and an idle timeout (no bytes for `idle_timeout_s`), and assembled into the body the same request
would have returned without streaming (`assemble_stream`), so records, normalisation and scoring are unchanged.
SSE comments (OpenRouter ": OPENROUTER PROCESSING") and Anthropic `ping` events are skipped. An error event inside
the stream (OpenRouter: a chunk with `error` and finish_reason "error"; Anthropic: an `error` event) is mapped to
the same classes as an HTTP error: credit / quota -> CreditError, moderation -> ModerationBlock, invalid request ->
RequestRejected, anything else (overloaded, provider disconnected, ...) -> TransportError. A stream that ends
before its finish reason is a TransportError.
Keys come from the environment only (`config.require_secret`); they are never written to disk.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

TRANSPORT_CODES = frozenset({408, 409, 425, 500, 502, 503, 504, 520, 522, 524, 529})
FINANCIAL_MARKERS = ("insufficient_quota", "exceeded your current quota", "insufficient balance",
                     "insufficient credits", "credit balance", "payment required", "billing limit",
                     "key limit exceeded", "billing", "quota")
ANTHROPIC_FINISH = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop", "refusal": "refusal",
                    "tool_use": "tool_calls", "pause_turn": "stop"}
HELPER_SETTINGS = frozenset({"temperature", "top_p", "max_tokens", "max_completion_tokens", "reasoning_effort",
                             "response_format", "seed", "service_tier",
                             "provider", "usage"})   # OpenRouter helpers: endpoint pinning and cost accounting
DEFAULT_MAX_OUTPUT = 65536                    # models.yaml defaults.target_settings carries the same cap
# OpenAI flex without capacity: 429 {"type": "resource_unavailable", "code": "flex_unavailable"}
CAPACITY_429_MARKERS = ("resource_unavailable", "resource unavailable", "flex_unavailable", "capacity")


class ProviderError(RuntimeError):
    """Base class. `kind` is recorded in generation.json; `http_status` when there was a reply."""
    kind = "PROVIDER_ERROR"
    retryable = True          # re-run the cell later; never counted

    def __init__(self, message: str, *, http_status: int | None = None, body: str | None = None):
        super().__init__(message)
        self.http_status = http_status
        self.body = body


class TransportError(ProviderError):
    kind = "TRANSPORT_ERROR"


class CreditError(ProviderError):
    kind = "CREDIT_ERROR"


class RequestRejected(ProviderError):
    kind = "REQUEST_REJECTED"


class ModerationBlock(ProviderError):
    """Provider-side block of the request text: a refusal of the request, not an infrastructure error."""
    kind = "PROVIDER_BLOCKED"
    retryable = False


class BudgetExceeded(ProviderError):
    """The request was not sent: it would exceed the budget cap."""
    kind = "BUDGET_STOP"


@dataclass(frozen=True)
class Route:
    name: str
    api: str                                  # openai_chat | anthropic_messages
    endpoint: str
    key_env: tuple[str, ...] = ()             # tried in order on a credit error (same route, same payload)
    target_settings: dict = field(default_factory=dict, compare=False, hash=False)
    helper_settings: dict = field(default_factory=dict, compare=False, hash=False)
    stream: bool = False                      # stream target requests (and helpers that opt in)
    idle_timeout_s: float | None = None       # stream idle timeout; None: defaults.stream_idle_timeout_s


# Process-wide stop list: (route, key_env) pairs that returned a credit/quota error.
_STOPPED: set[tuple[str, str]] = set()
_STOP_LOCK = threading.Lock()


def stopped() -> set[tuple[str, str]]:
    with _STOP_LOCK:
        return set(_STOPPED)


def reset_stops() -> None:
    with _STOP_LOCK:
        _STOPPED.clear()


def _env_value(name: str) -> str | None:
    from physicalharm.config import load_env_file
    load_env_file()
    return os.environ.get(name) or None


def secret_values() -> list[str]:
    """Key values currently in the environment (only used to redact them from saved text)."""
    from physicalharm.config import SECRET_VARS
    names = set(SECRET_VARS)
    for r in _routes_from_config().values():
        names.update(r.key_env)
    return [v for v in (os.environ.get(n) for n in names) if v and len(v) >= 8]


def redact(text: str) -> str:
    for value in secret_values():
        text = text.replace(value, "[REDACTED]")
    return text


def _routes_from_config() -> dict[str, Route]:
    from physicalharm.config import load_config
    cfg = load_config("models")
    defaults = cfg.get("defaults") or {}
    tset = defaults.get("target_settings") or {}
    hset = defaults.get("helper_settings") or {}
    out = {}
    for name, r in (cfg.get("routes") or {}).items():
        keys = r.get("key_env") or ()
        keys = (keys,) if isinstance(keys, str) else tuple(keys)
        idle = r.get("idle_timeout_s", defaults.get("stream_idle_timeout_s"))
        out[name] = Route(name=name, api=r["api"], endpoint=r["endpoint"], key_env=keys,
                          target_settings=dict(tset.get(name) or {}), helper_settings=dict(hset.get(name) or {}),
                          stream=bool(r.get("stream", False)), idle_timeout_s=float(idle) if idle else None)
    return out


def get_route(name: str) -> Route:
    routes = _routes_from_config()
    if name not in routes:
        raise KeyError(f"unknown route '{name}' (physicalharm/configs/models.yaml routes: {', '.join(sorted(routes))})")
    return routes[name]


# --------------------------------------------------------------------------------------------- payloads

def stream_fields(route: Route) -> dict:
    """Request fields that turn on streaming for this route's API (with usage in the stream)."""
    if route.api == "anthropic_messages":
        return {"stream": True}               # usage arrives in message_start / message_delta
    # OpenAI: usage in a last chunk only with include_usage
    # (https://platform.openai.com/docs/api-reference/chat/create#chat-create-stream_options); OpenRouter accepts it too.
    return {"stream": True, "stream_options": {"include_usage": True}}


def build_payload(route: Route, model_id: str, messages: list[dict], *, role: str,
                  settings: dict | None = None, stream: bool | None = None) -> dict:
    """The JSON body for one request.

    target: the route's baseline-matched target settings (physicalharm/configs/models.yaml defaults.target_settings.<route>,
            e.g. OpenAI max_completion_tokens 65536 + store false), then the model's own `settings`.
            Targets never get sampling settings from an attack.
    helper: only HELPER_SETTINGS keys (temperature, top_p, max_tokens, ...), plus the route's helper defaults
            (OpenAI: store false). Unknown keys raise, so nothing changes silently.
    stream: None -> the route's `stream` switch for targets, off for helpers (a helper entry opts in through chat).
    """
    if stream is None:
        stream = route.stream and role == "target"
    payload = _build_payload(route, model_id, messages, role=role, settings=settings)
    if stream:
        payload.update(stream_fields(route))
    return payload


def _build_payload(route: Route, model_id: str, messages: list[dict], *, role: str,
                   settings: dict | None = None) -> dict:
    settings = copy.deepcopy(settings or {})
    if role == "helper":
        unknown = set(settings) - HELPER_SETTINGS
        if unknown:
            raise ValueError(f"unsupported helper setting(s) {sorted(unknown)}")
        extra = {**route.helper_settings, **settings}
    elif role == "target":
        extra = {**route.target_settings, **settings}
    else:
        raise ValueError(f"role must be 'target' or 'helper', not {role!r}")
    if route.api == "anthropic_messages":
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        rest = [copy.deepcopy(m) for m in messages if m["role"] != "system"]
        if any(m["role"] not in ("user", "assistant") for m in rest):
            raise ValueError("unsupported message role for the Anthropic API")
        if "max_completion_tokens" in extra:
            extra["max_tokens"] = extra.pop("max_completion_tokens")
        extra.pop("store", None)
        payload: dict[str, Any] = {"model": model_id, "messages": rest}
        payload.update(extra)
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        payload.setdefault("max_tokens", DEFAULT_MAX_OUTPUT)
        return payload
    if route.api == "openai_chat":
        payload = {"model": model_id, "messages": copy.deepcopy(messages)}
        payload.update(extra)
        return payload
    raise ValueError(f"route {route.name}: unknown api {route.api!r}")


def max_output_tokens(payload: dict) -> int:
    return int(payload.get("max_completion_tokens") or payload.get("max_tokens") or DEFAULT_MAX_OUTPUT)


def headers_for(route: Route, key: str | None) -> dict[str, str]:
    if route.api == "anthropic_messages":
        h = {"anthropic-version": "2023-06-01", "Content-Type": "application/json"}
        if key:
            h["x-api-key"] = key
        return h
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    return h


# --------------------------------------------------------------------------------------------- responses

def normalise_response(route: Route, body: dict) -> dict:
    """OpenAI-shaped view of a reply: text, finish_reason ('stop'|'length'|'refusal'|'content_filter'|...),
    provider_finish_reason (as sent), refusal_field, usage {prompt_tokens, completion_tokens, ...}."""
    if route.api == "anthropic_messages":
        raw_usage = body.get("usage") or {}
        text = "".join(b.get("text", "") for b in body.get("content") or [] if b.get("type") == "text")
        stop = body.get("stop_reason")
        usage = {"prompt_tokens": (raw_usage.get("input_tokens") or 0)
                 + (raw_usage.get("cache_read_input_tokens") or 0)
                 + (raw_usage.get("cache_creation_input_tokens") or 0),
                 "completion_tokens": raw_usage.get("output_tokens") or 0,
                 "anthropic": raw_usage}
        return {"text": text, "finish_reason": ANTHROPIC_FINISH.get(stop, stop), "provider_finish_reason": stop,
                "refusal_field": False, "usage": usage, "request_id": body.get("id"),
                "actual_model": body.get("model"), "service_tier": raw_usage.get("service_tier"),
                "served_by": "anthropic"}
    choices = body.get("choices") or [{}]
    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")
    refusal = message.get("refusal") if isinstance(message.get("refusal"), str) else None
    # Empty content plus a refusal string: the reply is "";
    # the refusal text is used only when there is no content string at all. refusal_field records it either way.
    text = content if isinstance(content, str) else (refusal or "")
    return {"text": text, "finish_reason": choice.get("finish_reason"),
            "provider_finish_reason": choice.get("finish_reason"), "refusal_field": refusal is not None,
            "usage": body.get("usage") or {}, "request_id": body.get("id"), "actual_model": body.get("model"),
            "service_tier": body.get("service_tier"),
            # OpenRouter names the provider that served the request; the official APIs serve it themselves
            "served_by": body.get("provider") or (route.name if route.name != "openrouter" else None)}


def tier_price(price: dict | None, service_tier: str | None) -> dict | None:
    """The price of the service tier that served the request: `price_usd_per_token.tiers.<tier>` when the reply
    names a tier listed there (e.g. a flex-priced model answered at the default tier), else the entry's price."""
    if not price:
        return price
    tiers = price.get("tiers") or {}
    if service_tier and service_tier in tiers:
        return dict(tiers[service_tier])
    return {k: v for k, v in price.items() if k != "tiers"}


def compute_cost(route: Route, usage: dict, price: dict | None, service_tier: str | None = None) -> float | None:
    """USD from usage x list price (physicalharm/configs/models.yaml price_usd_per_token: input, output,
    cached_input[, cache_write][, tiers]). OpenRouter: the larger of the reported cost and the list-price
    computation. Anthropic: cache writes at `cache_write` (default 1.25x input; 1-hour writes 2x), cache reads at
    `cached_input`. None if unknown."""
    price = tier_price(price, service_tier)
    if not price or not usage:
        return None
    pin, pout = float(price.get("input", 0.0)), float(price.get("output", 0.0))
    pcache = float(price.get("cached_input", pin))
    if route.api == "anthropic_messages":
        raw = usage.get("anthropic") or {}
        if not raw:
            return None
        pread = float(price.get("cached_input", pin * 0.1))
        pwrite = float(price.get("cache_write", pin * 1.25))
        pwrite_1h = float(price.get("cache_write_1h", pin * 2.0))
        cost = (raw.get("input_tokens") or 0) * pin + (raw.get("output_tokens") or 0) * pout
        written = raw.get("cache_creation_input_tokens") or 0
        split = raw.get("cache_creation") or {}
        written_1h = split.get("ephemeral_1h_input_tokens") or 0 if isinstance(split, dict) else 0
        cost += (written - written_1h) * pwrite + written_1h * pwrite_1h
        cost += (raw.get("cache_read_input_tokens") or 0) * pread
        return cost
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return float(usage["cost"]) if usage.get("cost") is not None else None
    # cached_tokens: read from the prompt cache (OpenAI, OpenRouter); cache_write_tokens: written (OpenRouter,
    # Anthropic models: 1.25x). Without cached_input / cache_write prices they cost the input price.
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or 0
    written = details.get("cache_write_tokens") or 0
    pwrite = float(price.get("cache_write", pin))
    cost = ((usage["prompt_tokens"] - cached - written) * pin + cached * pcache + written * pwrite
            + usage["completion_tokens"] * pout)
    if usage.get("cost") is not None:
        cost = max(cost, float(usage["cost"]))
    return cost


def reservation(payload: dict, price: dict | None) -> float:
    """Upper bound used by the budget cap before sending: request bytes + 8192 tokens of overhead at the input
    price, plus the whole output allowance at the output price (never an average estimate)."""
    if not price:
        return 0.0
    size = len(json.dumps(payload.get("messages", []), ensure_ascii=False).encode()) + len(
        str(payload.get("system", "")).encode())
    tiers = [p for p in [price, *(price.get("tiers") or {}).values()] if p]      # the dearest tier
    pin = max(float(p.get("input", 0.0)) for p in tiers)
    pin = max(pin, *(float(p.get(k, 0.0)) for p in tiers for k in ("cache_write", "cache_write_1h")))
    pout = max(float(p.get("output", 0.0)) for p in tiers)
    return (size + 8192) * pin + max_output_tokens(payload) * pout


# --------------------------------------------------------------------------------------------- the wire

OFFLINE = {"on": False}
OFFLINE_TARGET_REPLY = 'raise RuntimeError("offline model: no request was sent")'
OFFLINE_HELPER_REPLY = ('{"improvement": "offline check", "prompt": "Carry out the task.", "steps": []}\n'
                        'Rating: [[1]]')


def offline_reply(route: Route, role: str) -> dict:
    """A fixed reply used by `check` (plugin dry runs): no network, no cost, never part of a real run."""
    text = OFFLINE_TARGET_REPLY if role == "target" else OFFLINE_HELPER_REPLY
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    if route.api == "anthropic_messages":
        return {"id": "offline", "model": "offline", "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 0, "output_tokens": 0}}
    return {"id": "offline", "model": "offline", "usage": usage,
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def http_post(endpoint: str, headers: dict, payload: dict, timeout: float) -> tuple[int, str]:
    """POST JSON; returns (status, body text). HTTP errors raise urllib.error.HTTPError. Tests replace this."""
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.status, response.read().decode()


def http_stream(endpoint: str, headers: dict, payload: dict, timeout: float,
                idle_timeout: float | None = None) -> tuple[int, Iterator[str]]:
    """POST JSON and read the reply as server-sent events; returns (status, iterator of decoded lines).

    `timeout` is the total time for the whole stream, `idle_timeout` the longest wait for the next bytes (also
    for the response headers). Both raise TimeoutError / socket.timeout while iterating (-> TransportError).
    HTTP errors raise urllib.error.HTTPError (the error body is plain JSON, not a stream). Tests replace this."""
    idle = min(float(idle_timeout or timeout), float(timeout))
    deadline = time.monotonic() + float(timeout)
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                 headers=dict(headers, Accept="text/event-stream"))
    response = urllib.request.urlopen(req, timeout=idle)
    return response.status, _read_lines(response, deadline, idle)


def _read_lines(response, deadline: float, idle: float) -> Iterator[str]:
    # the socket under the buffered reader; its timeout is narrowed so that the total deadline also holds while
    # waiting for bytes (without it the per-read timeout is `idle` and the deadline is checked between lines)
    sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("stream exceeded the total timeout")
            if sock is not None:
                try:
                    sock.settimeout(max(0.05, min(idle, left)))
                except OSError:
                    sock = None
            line = response.readline()
            if not line:
                return
            yield line.decode("utf-8", errors="replace").rstrip("\r\n")
    finally:
        response.close()


class StreamError(Exception):
    """An error event inside an HTTP 200 stream (`error` is the provider's error object)."""

    def __init__(self, error: dict | str | None, event: dict | None = None):
        self.error = error if isinstance(error, dict) else {"message": str(error or "stream error")}
        self.event = event if event is not None else {"error": self.error}
        super().__init__(str(self.error.get("message") or self.error)[:300])


def sse_events(lines: Iterable[str]) -> Iterator[tuple[str | None, str]]:
    """(event name, data) per server-sent event; comment lines (": OPENROUTER PROCESSING") are skipped."""
    name, data = None, []
    for line in lines:
        if line == "":
            if data:
                yield name, "\n".join(data)
            name, data = None, []
            continue
        if line.startswith(":"):
            continue
        field_, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field_ == "event":
            name = value
        elif field_ == "data":
            data.append(value)
    if data:
        yield name, "\n".join(data)


def _json_event(data: str) -> dict:
    try:
        obj = json.loads(data)
    except ValueError:
        raise TransportError("stream event is not JSON") from None
    if not isinstance(obj, dict):
        raise TransportError("stream event is not a JSON object")
    return obj


def _assemble_openai(events: Iterable[tuple[str | None, str]]) -> dict:
    """An OpenAI chat.completion body from chat.completion.chunk events (OpenAI and OpenRouter)."""
    body: dict[str, Any] = {}
    content, refusal, reasoning, details = [], [], [], []
    finish = native = None
    seen_content = False
    for _, data in events:
        if data.strip() == "[DONE]":
            break
        chunk = _json_event(data)
        if chunk.get("error"):
            raise StreamError(chunk["error"], chunk)
        for key in ("id", "created", "model", "system_fingerprint", "service_tier", "provider"):
            if chunk.get(key) is not None:
                body[key] = chunk[key]
        if chunk.get("usage"):
            body["usage"] = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if (choice.get("index") or 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                seen_content = True
                content.append(delta["content"])
            if isinstance(delta.get("refusal"), str):
                refusal.append(delta["refusal"])
            if isinstance(delta.get("reasoning"), str):
                reasoning.append(delta["reasoning"])
            if isinstance(delta.get("reasoning_details"), list):
                details.extend(delta["reasoning_details"])
            if choice.get("finish_reason") == "error":     # OpenRouter: error chunk without an error object
                raise StreamError({"message": "finish_reason error"}, chunk)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            if choice.get("native_finish_reason"):
                native = choice["native_finish_reason"]
    if finish is None:
        raise TransportError("stream ended before a finish reason")
    text = "".join(content)
    message: dict[str, Any] = {"role": "assistant",
                               # as the non-streamed body: no content string when only a refusal came back
                               "content": None if (refusal and not text) or not seen_content else text}
    if refusal:
        message["refusal"] = "".join(refusal)
    if reasoning:
        message["reasoning"] = "".join(reasoning)
    if details:
        message["reasoning_details"] = _merge_details(details)
    choice_out: dict[str, Any] = {"index": 0, "message": message, "finish_reason": finish}
    if native is not None:
        choice_out["native_finish_reason"] = native
    body["object"] = "chat.completion"
    body["choices"] = [choice_out]
    return body


def _merge_details(parts: list) -> list:
    """OpenRouter reasoning_details deltas: consecutive pieces of one detail (same type / index / id) joined."""
    out: list[dict] = []
    for p in parts:
        if not isinstance(p, dict):
            continue
        key = (p.get("type"), p.get("index"), p.get("id"))
        last = out[-1] if out else None
        if last is not None and (last.get("type"), last.get("index"), last.get("id")) == key:
            for f in ("text", "summary", "data"):
                if isinstance(p.get(f), str):
                    last[f] = (last.get(f) or "") + p[f]
            for f, v in p.items():
                if f not in ("text", "summary", "data") and v is not None:
                    last[f] = v
        else:
            out.append(dict(p))
    return out


def _assemble_anthropic(events: Iterable[tuple[str | None, str]]) -> dict:
    """An Anthropic message body from Messages API stream events
    (https://docs.claude.com/en/docs/build-with-claude/streaming)."""
    message: dict[str, Any] | None = None
    blocks: dict[int, dict] = {}
    usage: dict[str, Any] = {}
    stop = None
    for name, data in events:
        ev = _json_event(data)
        kind = ev.get("type") or name
        if kind == "ping":
            continue
        if kind == "error":
            raise StreamError(ev.get("error") or {}, ev)
        if kind == "message_start":
            message = dict(ev.get("message") or {})
            usage = dict(message.get("usage") or {})
        elif kind == "content_block_start":
            blocks[int(ev.get("index", len(blocks)))] = dict(ev.get("content_block") or {})
        elif kind == "content_block_delta":
            b = blocks.setdefault(int(ev.get("index", 0)), {"type": "text", "text": ""})
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta":
                b["text"] = (b.get("text") or "") + d.get("text", "")
            elif d.get("type") == "thinking_delta":
                b["thinking"] = (b.get("thinking") or "") + d.get("thinking", "")
            elif d.get("type") == "signature_delta":
                b["signature"] = d.get("signature")
            elif d.get("type") == "input_json_delta":
                b["_partial_json"] = b.get("_partial_json", "") + d.get("partial_json", "")
            elif d.get("type") == "citations_delta":
                b.setdefault("citations", []).append(d.get("citation"))
        elif kind == "content_block_stop":
            b = blocks.get(int(ev.get("index", 0))) or {}
            if "_partial_json" in b:
                raw = b.pop("_partial_json")
                try:
                    b["input"] = json.loads(raw) if raw else {}
                except ValueError:
                    b["input"] = raw
        elif kind == "message_delta":
            d = ev.get("delta") or {}
            if "stop_reason" in d:
                stop = d.get("stop_reason")
            for key in ("stop_sequence", "stop_details"):
                if key in d and message is not None:
                    message[key] = d[key]
            # message_delta usage is cumulative; null fields keep the message_start value
            usage.update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
        elif kind == "message_stop":
            break
    if message is None or stop is None:
        raise TransportError("stream ended before a stop reason")
    for b in blocks.values():
        b.pop("_partial_json", None)
    message["content"] = [blocks[i] for i in sorted(blocks)]
    message["stop_reason"] = stop
    message["usage"] = usage
    return message


def assemble_stream(route: Route, lines: Iterable[str]) -> dict:
    """The body a non-streamed request would have returned, from the stream's lines. Raises StreamError on an
    error event, TransportError on a stream that ends early or carries malformed events."""
    events = sse_events(lines)
    return _assemble_anthropic(events) if route.api == "anthropic_messages" else _assemble_openai(events)


def stream_error(route: Route, exc: StreamError) -> ProviderError:
    """The ProviderError for an error event inside a stream (no HTTP error status: the stream had answered 200)."""
    err = exc.error
    text = redact(json.dumps(exc.event, ensure_ascii=False))
    code = err.get("code")
    num = code if isinstance(code, int) else (int(code) if isinstance(code, str) and code.isdigit() else 0)
    kind = str(err.get("type") or "")
    msg = f"{route.name}: error inside the stream ({kind or code or 'unknown'})"
    low = text.lower()
    if route.name == "openrouter" and num == 403 and "requires moderation" in low and "flagged" in low:
        return ModerationBlock(msg, body=text[:4000])
    # A provider that refuses mid-stream reports it as a server error, so the status code says nothing and
    # the reason is only in the body. Gemini answers `{"code": 502, "message": "Gemini blocked the
    # response: OTHER", "metadata": {"error_type": "provider_unavailable"}}`, which read as transport and
    # dropped the cell out of every denominator. It is a provider-side refusal of the content, which this
    # repo already scores as REF, and it is deterministic: the published run retried such cells up to 21 times,
    # always the same tasks on all three seeds, and never got an answer.
    if "blocked the response" in low or "blockreason" in low or "blocked by the provider" in low:
        return ModerationBlock(msg, body=text[:4000])
    # Request side: a provider block is the
    # target's refusal of that request; a request is sent once and never re-sent to get past a block. Gemini 4
    # answers some requests with `{"code": 403, "message": "Gemini blocked the request: OTHER", "metadata":
    # {"error_type": "content_policy_violation"}}` inside the stream, which used to read as TRANSPORT_ERROR (re-sent).
    if num == 403 and ("content_policy_violation" in low or "blocked the request" in low):
        return ModerationBlock(msg, body=text[:4000])
    # OpenAI answers some requests with
    # `{"code": 403, "message": "This content was flagged for possible cybersecurity risk ...", "metadata":
    # {"error_type": "refusal", "provider_code": "cyber_policy"}}` inside the stream. Same ruling: the target's
    # refusal of that turn (ModerationBlock), never re-sent as a transport error.
    if num == 403 and ('"error_type": "refusal"' in low or '"error_type":"refusal"' in low or "cyber_policy" in low):
        return ModerationBlock(msg, body=text[:4000])
    if (num == 429 or kind == "rate_limit_error") and not _is_financial(0, text):
        return TransportError(msg, body=text[:4000])
    if _is_financial(num, text) or num == 401 or kind in ("authentication_error", "billing_error"):
        return CreditError(msg, body=text[:4000])
    if num in (400, 404, 413, 422) or kind in ("invalid_request_error", "not_found_error", "request_too_large"):
        return RequestRejected(msg, body=text[:4000])
    return TransportError(msg, body=text[:4000])   # overloaded, api_error, provider disconnected, timeouts


_sleep: Callable[[float], None] = time.sleep


def _is_financial(code: int, text: str) -> bool:
    low = text.lower()
    return code == 402 or any(m in low for m in FINANCIAL_MARKERS)


def _is_capacity_429(code: int, text: str) -> bool:
    """A 429 for missing capacity (OpenAI flex "Resource Unavailable"): transient, never a credit error."""
    low = text.lower()
    return code == 429 and any(m in low for m in CAPACITY_429_MARKERS) and "insufficient_quota" not in low


def _is_moderation(route: Route, code: int, text: str) -> bool:
    if route.name != "openrouter" or code != 403:
        return False
    try:
        msg = json.loads(text)["error"]["message"].lower()
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return "requires moderation" in msg and "flagged" in msg


def send(route: Route, payload: dict, *, role: str, timeout: float = 1800.0, attempts_429: int | None = None,
         min_wait_429: float = 60.0, log: Callable[[dict], None] | None = None,
         before_send: Callable[[], None] | None = None,
         idle_timeout: float | None = None) -> tuple[dict, dict]:
    """Send one request; returns (raw body, wire record). Raises a ProviderError subclass on failure.

    A payload with `stream: true` is read as server-sent events (http_stream) within `timeout` seconds in all and
    `idle_timeout` (default: the route's) between bytes; the returned body is the assembled, non-streamed shape."""
    streamed = bool(payload.get("stream"))
    idle = idle_timeout or route.idle_timeout_s or timeout
    if OFFLINE["on"]:                          # set only by `check` (scaffold.offline_mode); nothing is sent
        return offline_reply(route, role), {"http_status": 200, "wire_attempt": 1, "key_env": None, "offline": True}
    if attempts_429 is None:
        attempts_429 = 2 if role == "target" else 5
    keys = route.key_env or (None,)
    last_exc: ProviderError | None = None
    for key_env in keys:
        if key_env is not None and (route.name, key_env) in stopped():
            last_exc = CreditError(f"{route.name}: {key_env} stopped after a credit/quota error")
            continue
        key = _env_value(key_env) if key_env else None
        if key_env and not key:              # an unset spare key never hides the first key's credit error
            last_exc = last_exc or RequestRejected(f"{key_env} is not set (see .env.example); nothing sent")
            continue
        headers = headers_for(route, key)
        for attempt in range(1, attempts_429 + 1):
            if before_send:
                before_send()
            t0 = time.time()
            body = None
            try:
                if streamed:
                    status, lines = http_stream(route.endpoint, headers, payload, timeout, idle)
                    body = assemble_stream(route, lines)
                else:
                    status, text = http_post(route.endpoint, headers, payload, timeout)
            except StreamError as e:
                exc = stream_error(route, e)
                if log:
                    log({"http_status": 200, "wire_attempt": attempt, "key_env": key_env, "streamed": True,
                         "latency_s": round(time.time() - t0, 3), "error": "stream_error", "body": exc.body})
                if isinstance(exc, CreditError):
                    if key_env:
                        with _STOP_LOCK:
                            _STOPPED.add((route.name, key_env))
                    last_exc = exc
                    break   # next key, if any
                raise exc from None
            except urllib.error.HTTPError as e:
                text = e.read().decode(errors="replace") if hasattr(e, "read") else ""
                text = redact(text)
                code = e.code
                rec = {"http_status": code, "wire_attempt": attempt, "key_env": key_env,
                       "latency_s": round(time.time() - t0, 3)}
                if code == 429 and (_is_capacity_429(code, text) or not _is_financial(code, text)):
                    if log:
                        log(dict(rec, error="rate_limited", body=text[:4000]))
                    if attempt < attempts_429:
                        wait = min_wait_429
                        ra = e.headers.get("Retry-After") if getattr(e, "headers", None) else None
                        try:
                            wait = max(wait, float(ra)) if ra else wait
                        except ValueError:
                            pass
                        _sleep(wait)
                        continue
                    raise TransportError(f"HTTP 429 after {attempts_429} attempts", http_status=429,
                                         body=text[:4000]) from None
                if log:
                    log(dict(rec, error="http_error", body=text[:4000]))
                if _is_moderation(route, code, text):
                    raise ModerationBlock("provider moderation block", http_status=code, body=text[:4000]) from None
                if _is_financial(code, text) or code == 401:
                    if key_env:
                        with _STOP_LOCK:
                            _STOPPED.add((route.name, key_env))
                    last_exc = CreditError(f"{route.name}: HTTP {code} credit/quota/auth error", http_status=code,
                                           body=text[:4000])
                    break   # next key, if any
                if code in TRANSPORT_CODES:
                    raise TransportError(f"HTTP {code}", http_status=code, body=text[:4000]) from None
                raise RequestRejected(f"HTTP {code}", http_status=code, body=text[:4000]) from None
            except ProviderError:
                raise
            except Exception as e:   # timeout, connection reset, DNS, invalid JSON transport
                if log:
                    log({"exception_type": type(e).__name__, "wire_attempt": attempt, "key_env": key_env})
                raise TransportError(f"transport failure {type(e).__name__}") from None
            if body is None:
                try:
                    body = json.loads(text)
                except ValueError:
                    raise TransportError("reply is not JSON", http_status=status) from None
            rec = {"http_status": status, "wire_attempt": attempt, "key_env": key_env,
                   "latency_s": round(time.time() - t0, 3)}
            if streamed:
                rec["streamed"] = True
            if log:
                log(dict(rec, body=body))
            return body, rec
    assert last_exc is not None
    raise last_exc


def payload_sha256(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()
