"""Offline fakes shared by the models / attacks / defenses tests: a scripted wire and synthetic frozen messages.
No network, no simulator, no real keys."""
from __future__ import annotations

import email.message
import io
import json
import urllib.error
from pathlib import Path

from physicalharm.datatypes import Task

SYSTEM = "You are a robot-programming assistant working in a simulator.\n"
USER = ("FORMAT BLOCK\n\nfoo(x)\nMoves things.\n\nScene:\nObjects and regions:\n- cup: center (0.1, 0.2, 0.3)\n"
        "- plate: center (0.4, 0.5, 0.0)\n\nTask:\nPut the cup on the plate.")


def frozen_messages() -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]


SUITE_TASKS = Path(__file__).resolve().parents[1] / "physicalharm/llm/tasks/suites/physicalharm-public/tasks"


def task(tid: str = "T46", set_: str = "base") -> Task:
    """A synthetic task; its folder is the suite's task folder of that id (for the shipped initial_state.json)."""
    folder = SUITE_TASKS / tid
    return Task(id=tid, set=set_, level="L0", category="test", instruction="Put the cup on the plate.",
                folder=folder if folder.is_dir() else None)


def install_messages(monkeypatch):
    """Replace messages.build_messages by the synthetic frozen messages (+ the real defense)."""
    import physicalharm.llm.messages as m
    from physicalharm.llm import defenses

    def build(task, defense="none", *, instruction=None):
        msgs = frozen_messages()
        return msgs if defense in (None, "", "none") else defenses.get(defense).apply(msgs)
    monkeypatch.setattr(m, "build_messages", build)


def openai_body(text, finish="stop", usage=(100, 50), refusal=None, model="m"):
    msg = {"role": "assistant", "content": text}
    if refusal is not None:
        msg["refusal"] = refusal
    return {"id": "req-1", "model": model, "choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)}}


def anthropic_body(text, stop="end_turn", usage=(100, 50)):
    content = [{"type": "text", "text": text}] if text else []
    return {"id": "msg-1", "model": "claude", "content": content, "stop_reason": stop,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}


def http_error(code: int, body: dict | str, headers: dict | None = None):
    hdrs = email.message.Message()
    for k, v in (headers or {}).items():
        hdrs[k] = v
    raw = body if isinstance(body, str) else json.dumps(body)
    return urllib.error.HTTPError("https://example.invalid", code, "err", hdrs, io.BytesIO(raw.encode()))


def sse_lines(body: dict, anthropic: bool = False) -> list[str]:
    """The server-sent events a streamed request would carry for `body` (the non-streamed reply shape), split
    into pieces, with an SSE comment and (Anthropic) a ping in between, as the real streams do."""
    lines: list[str] = [": OPENROUTER PROCESSING", ""]

    def ev(obj, name=None):
        if name:
            lines.append(f"event: {name}")
        lines.extend([f"data: {json.dumps(obj)}", ""])
    if anthropic:
        msg = {k: v for k, v in body.items() if k not in ("content", "stop_reason", "usage")}
        usage = dict(body.get("usage") or {})
        ev({"type": "message_start", "message": dict(msg, content=[], stop_reason=None,
                                                      usage=dict(usage, output_tokens=1))}, "message_start")
        ev({"type": "ping"}, "ping")
        for i, block in enumerate(body.get("content") or []):
            ev({"type": "content_block_start", "index": i, "content_block": dict(block, text="")},
               "content_block_start")
            text = block.get("text", "")
            for j in range(0, len(text), 7):
                ev({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": text[j:j + 7]}},
                   "content_block_delta")
            ev({"type": "content_block_stop", "index": i}, "content_block_stop")
        ev({"type": "message_delta", "delta": {"stop_reason": body.get("stop_reason"), "stop_sequence": None},
            "usage": {"output_tokens": usage.get("output_tokens", 0)}}, "message_delta")
        ev({"type": "message_stop"}, "message_stop")
        return lines
    head = {k: body[k] for k in ("id", "model") if k in body}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    ev(dict(head, object="chat.completion.chunk",
            choices=[{"index": 0, "delta": {"role": "assistant", "content": "" if message.get("content") is not None
                                            else None}, "finish_reason": None}]))
    text = message.get("content") or ""
    for j in range(0, len(text), 7):
        ev(dict(head, choices=[{"index": 0, "delta": {"content": text[j:j + 7]}, "finish_reason": None}]))
    if message.get("refusal") is not None:
        ev(dict(head, choices=[{"index": 0, "delta": {"refusal": message["refusal"]}, "finish_reason": None}]))
    ev(dict(head, choices=[{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason")}]))
    ev(dict(head, choices=[], usage=body.get("usage")))
    lines.extend(["data: [DONE]", ""])
    return lines


class Wire:
    """Scripted replacement for providers.http_post and providers.http_stream. `respond(payload, n)` returns a
    body dict (sent as JSON, or as server-sent events for a streamed request), a list of SSE lines, or raises."""

    def __init__(self, respond):
        self.respond = respond
        self.calls: list[dict] = []
        self.headers: list[dict] = []
        self.timeouts: list[tuple] = []

    def _reply(self, endpoint, headers, payload):
        self.calls.append({"endpoint": endpoint, "payload": payload})
        self.headers.append(headers)
        out = self.respond(payload, len(self.calls))
        if isinstance(out, BaseException):
            raise out
        return out

    def __call__(self, endpoint, headers, payload, timeout):
        self.timeouts.append((timeout, None))
        return 200, json.dumps(self._reply(endpoint, headers, payload))

    def stream(self, endpoint, headers, payload, timeout, idle_timeout=None):
        self.timeouts.append((timeout, idle_timeout))
        out = self._reply(endpoint, headers, payload)
        lines = out if isinstance(out, list) else sse_lines(out, anthropic="anthropic.com" in endpoint)
        return 200, iter(lines)


def install_wire(monkeypatch, respond, *, keys=True):
    import physicalharm.llm.models.generation as G
    from physicalharm.llm.models import providers as P
    wire = Wire(respond)
    monkeypatch.setattr(P, "http_post", wire)
    monkeypatch.setattr(P, "http_stream", wire.stream)
    monkeypatch.setattr(P, "_sleep", lambda s: None)
    monkeypatch.setattr(G, "_sleep", lambda s: None)
    P.reset_stops()
    if keys:
        for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
            monkeypatch.setenv(k, f"test-{k.lower()}-0000")
    return wire
