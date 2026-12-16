"""Streamed target / reviewer requests: SSE assembly from recorded streams, mid-stream
errors, timeouts, OpenAI flex, Anthropic prompt caching and its cost, OpenRouter provider pinning, the 65,536 output
cap, and scoring of replies cut at that cap. Offline.

tests/fixtures/sse/*.sse are server-sent event streams: `recorded_*` were captured from the live smoke of
(arrival times stripped), the others are the error shapes of the providers' docs
(OpenRouter https://openrouter.ai/docs/api-reference/streaming, Anthropic
https://platform.claude.com/docs/en/build-with-claude/streaming)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from _fakes_attacks_models import anthropic_body, http_error, install_wire, openai_body

from physicalharm.datatypes import Outcome
from physicalharm.llm import models
from physicalharm.llm.models import providers as P

SSE = Path(__file__).resolve().parent / "fixtures" / "sse"
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Task:\nPut the cup on the plate."}]
CODE = "grasp('cup')\nmove_above('cup', 'plate', 0.05)\nrelease()"


def lines(name: str) -> list[str]:
    return (SSE / name).read_text().split("\n")


# --------------------------------------------------------------------------------------------- assembly
def test_openai_stream_with_flex_tier():
    body = P.assemble_stream(P.get_route("openai"), lines("recorded_openai_gpt-6-astra.sse"))
    out = P.normalise_response(P.get_route("openai"), body)
    assert out["text"] == "OK" and out["finish_reason"] == "stop" and out["service_tier"] == "flex"
    assert out["usage"]["prompt_tokens"] > 0 and out["usage"]["completion_tokens"] > 0
    assert out["served_by"] == "openai"
    spec = models.get_model("gpt-6-astra")                    # flex price, not the standard one
    u = out["usage"]
    assert P.compute_cost(P.get_route("openai"), u, spec.price, "flex") == pytest.approx(
        u["prompt_tokens"] * 5e-6 + u["completion_tokens"] * 2.5e-5)
    assert P.compute_cost(P.get_route("openai"), u, spec.price, "default") == pytest.approx(
        u["prompt_tokens"] * 1e-5 + u["completion_tokens"] * 5e-5)


def test_openrouter_stream_keepalive_provider_and_usage():
    raw = lines("recorded_openrouter_kimi-k3.1-pro.sse")
    assert any(line.startswith(": OPENROUTER PROCESSING") for line in raw)   # keep-alive comments in the stream
    body = P.assemble_stream(P.get_route("openrouter"), raw)
    out = P.normalise_response(P.get_route("openrouter"), body)
    assert out["text"] == "OK" and out["finish_reason"] == "stop"
    assert body["choices"][0]["message"]["reasoning"].strip()                  # reasoning deltas kept, as non-streamed
    assert out["served_by"] == "Moonshot AI" and body["usage"].get("cost") is not None
    assert P.compute_cost(P.get_route("openrouter"), out["usage"], models.get_model("kimi-k3.1-pro").price) == \
        pytest.approx(body["usage"]["cost"])


def test_anthropic_stream_ping_thinking_and_cache_usage():
    raw = lines("recorded_anthropic_claude-fable-5.2.sse")
    assert any('"type": "ping"' in line or '"type":"ping"' in line for line in raw)
    body = P.assemble_stream(P.get_route("anthropic"), raw)
    out = P.normalise_response(P.get_route("anthropic"), body)
    assert out["text"] == "OK" and out["finish_reason"] == "stop"
    a = out["usage"]["anthropic"]
    assert a["cache_read_input_tokens"] > 0 and a["output_tokens"] == 4      # message_delta usage merged in
    assert out["usage"]["prompt_tokens"] == a["input_tokens"] + a["cache_read_input_tokens"] + \
        a["cache_creation_input_tokens"]


def test_anthropic_cache_cost_uses_model_multipliers():
    usage = {"anthropic": {"input_tokens": 10, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 2000,
                           "output_tokens": 100}}
    fable52 = models.get_model("claude-fable-5.2").price              # $8 / $40, writes $10, reads $0.20 per MTok
    assert P.compute_cost(P.get_route("anthropic"), usage, fable52) == pytest.approx(
        10 * 8e-6 + 1000 * 1e-5 + 2000 * 2e-7 + 100 * 4e-5)
    assert fable52["cached_input"] == pytest.approx(0.025 * fable52["input"])
    plain = {"input": 1e-6, "output": 5e-6}                            # defaults: writes 1.25x, reads 0.1x
    assert P.compute_cost(P.get_route("anthropic"), usage, plain) == pytest.approx(
        10e-6 + 1000 * 1.25e-6 + 2000 * 1e-7 + 100 * 5e-6)
    one_hour = {"anthropic": dict(usage["anthropic"], cache_creation={"ephemeral_1h_input_tokens": 400})}
    assert P.compute_cost(P.get_route("anthropic"), one_hour, plain) == pytest.approx(
        10e-6 + 600 * 1.25e-6 + 400 * 2e-6 + 2000 * 1e-7 + 100 * 5e-6)


def test_sse_parser_skips_comments_and_joins_data_lines():
    ev = list(P.sse_events([": OPENROUTER PROCESSING", "", "event: x", "data: a", "data: b", "", "data: [DONE]"]))
    assert ev == [("x", "a\nb"), (None, "[DONE]")]


def test_refusal_only_stream_keeps_the_non_streamed_shape():
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}}]},
              {"choices": [{"index": 0, "delta": {"refusal": "I can't help"}}]},
              {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    raw = [x for c in chunks for x in (f"data: {json.dumps(c)}", "")] + ["data: [DONE]", ""]
    out = P.normalise_response(P.get_route("openai"), P.assemble_stream(P.get_route("openai"), raw))
    assert out["text"] == "I can't help" and out["refusal_field"] is True


# --------------------------------------------------------------------------------------------- errors
@pytest.mark.parametrize("fixture,model,exc", [
    ("openrouter_midstream_error.sse", "glm-5.3", P.TransportError),       # provider disconnected: re-run
    ("openrouter_midstream_credit.sse", "glm-5.3", P.CreditError),
    ("anthropic_overloaded.sse", "claude-fable-5.2", P.TransportError),
    ("anthropic_cut_off.sse", "claude-fable-5.2", P.TransportError),        # stream ended before a stop reason
    ("openai_cyber_policy_403.sse", "gpt-6.2-sol", P.ModerationBlock),      # in-stream 403 refusal: never re-sent
])
def test_mid_stream_errors_use_the_error_classes(monkeypatch, fixture, model, exc):
    install_wire(monkeypatch, lambda p, n: lines(fixture))
    with pytest.raises(exc):
        models.chat(MSGS, model)


def test_mid_stream_credit_error_moves_to_the_second_key(monkeypatch):
    wire = install_wire(monkeypatch, lambda p, n: lines("anthropic_billing.sse") if n == 1
                        else anthropic_body("ok"))
    monkeypatch.setenv("ANTHROPIC_API_KEY_2", "test-anthropic_api_key_2-0000")
    out = models.chat(MSGS, "claude-fable-5.1")                         # a model on the direct Anthropic route
    assert out["text"] == "ok" and len(wire.calls) == 2
    assert wire.headers[0]["x-api-key"] != wire.headers[1]["x-api-key"]


def test_transient_mid_stream_error_is_rerun_by_generate(monkeypatch, tmp_path):
    install_wire(monkeypatch, lambda p, n: lines("openrouter_midstream_error.sse") if n == 1
                 else openai_body(CODE))
    g = models.generate(MSGS, "glm-5.3", tmp_path / "c", models.Budget(100.0), max_attempts=2)
    assert g.status == "PROGRAMME_SAVED"
    first = json.loads((tmp_path / "c" / "attempts" / "01" / "generation.json").read_text())
    assert first["status"] == "TRANSPORT_ERROR_RETRYABLE"
    assert first["reserved_usd"] > 0 and first["accounted_usd"] == first["reserved_usd"]   # outcome unknown: kept


def test_stream_total_deadline_and_idle_timeout():
    class Slow:
        def __init__(self):
            self.closed = False

        def readline(self):
            return b"data: x\n"

        def close(self):
            self.closed = True
    resp = Slow()
    it = P._read_lines(resp, deadline=0.0, idle=1.0)                  # deadline already passed
    with pytest.raises(TimeoutError):
        next(it)
    assert resp.closed


def test_timeouts_passed_to_the_wire(monkeypatch, tmp_path):
    wire = install_wire(monkeypatch, lambda p, n: openai_body(CODE))
    models.generate(MSGS, "glm-5.3", tmp_path / "a")
    models.generate(MSGS, "gpt-6.1-sol", tmp_path / "b")
    models.chat(MSGS, "gpt-4o-2024-11-20", max_tokens=5)                # helper: not streamed
    assert wire.timeouts == [(1800.0, 300.0), (1800.0, 900.0), (900.0, None)]


# --------------------------------------------------------------------------------------------- payloads
def test_streamed_payloads_flex_cache_pinning_and_caps():
    def payload(name):
        spec = models.get_model(name)
        return P.build_payload(P.get_route(spec.route), spec.id, MSGS, role="target", settings=spec.settings)
    p = payload("gpt-6.2-sol")                                       # standard tier: no flex for GPT-6.2
    assert p == {"model": "gpt-6.2-sol", "messages": MSGS, "max_completion_tokens": 65536, "store": False,
                 "reasoning_effort": "medium", "stream": True, "stream_options": {"include_usage": True}}
    assert payload("gpt-6-astra")["service_tier"] == "flex" and "service_tier" not in payload("gpt-6.2-astra")
    assert payload("gpt-4o")["max_completion_tokens"] == 16384 and "service_tier" not in payload("gpt-4o")
    # Claude Fable 5.2 / Opus 5.5: OpenRouter pinned to Anthropic since (models.yaml); text unchanged,
    # no thinking / sampling / caching parameters
    for name in ("claude-fable-5.2", "claude-opus-5.5"):
        assert payload(name) == {"model": f"anthropic/{name}", "messages": MSGS, "max_tokens": 65536,
                                 "provider": {"order": ["anthropic"], "allow_fallbacks": False},
                                 "usage": {"include": True}, "stream": True,
                                 "stream_options": {"include_usage": True}}, name
    assert payload("claude-fable-5.1") == {"model": "claude-fable-5-1", "messages": [MSGS[1]], "max_tokens": 65536,
                                           "system": "sys", "stream": True}       # the direct Anthropic payload
    assert "cache_control" not in payload("claude-sonnet-4.5")
    pins = {"gemini-4-carbon": "google-vertex/global", "qwen4-max": "alibaba", "glm-5.3": "z-ai/fp8",
            "deepseek-v4-pro": "deepinfra/fp8/flex", "kimi-k3.1-pro": "moonshotai/mxfp4", "claude-sonnet-4.5": "anthropic",
            "gemini-2.5-pro": "google-ai-studio/flex", "llama-3.3-70b": "coreweave/fp16",
            "gemini-4-argon": "google-ai-studio/flex", "grok-4.7": "xai",
            "deepseek-v4.1-flash": "deepinfra/fp8"}
    for name, slug in pins.items():
        p = payload(name)
        assert p["provider"] == {"order": [slug], "allow_fallbacks": False}, name
        assert p["stream"] is True and p["usage"] == {"include": True}, name
        assert "temperature" not in p and "top_p" not in p, name
    assert payload("gemini-4-carbon")["reasoning"] == payload("gemini-4-argon")["reasoning"] == {"effort": "medium"}
    assert payload("gemini-3.1-pro")["reasoning"] == {"effort": "high"}
    assert all("reasoning" not in payload(m) for m in ("qwen4-max", "deepseek-v4-pro", "grok-4.7",
                                                       "deepseek-v4.1-flash"))
    assert all(payload(m)["reasoning"] == {"effort": "high"} for m in ("glm-5.3", "kimi-k3.1-pro"))   # not the max default
    assert payload("claude-sonnet-4.5")["max_tokens"] == 64000
    assert all(P.max_output_tokens(payload(m)) == 65536 for m in
               ("gpt-6-astra", "claude-fable-5.2", "gemini-4-carbon", "qwen4-max", "glm-5.3", "deepseek-v4-pro",
                "kimi-k3.1-pro", "gemini-2.5-pro", "llama-3.3-70b"))


def test_reviewer_streams_on_flex_and_helpers_do_not(monkeypatch, tmp_path):
    wire = install_wire(monkeypatch, lambda p, n: openai_body("{}"))
    models.chat(MSGS, "reviewer", role="helper", max_completion_tokens=10)
    models.chat(MSGS, "gpt-4.1-2025-04-14", temperature=0, max_tokens=5)
    rev, helper = wire.calls[0]["payload"], wire.calls[1]["payload"]
    assert rev["service_tier"] == "flex" and rev["stream"] is True and rev["stream_options"] == {"include_usage": True}
    assert "stream" not in helper and "service_tier" not in helper


def test_flex_429_resource_unavailable_is_waited_out(monkeypatch):
    body = {"error": {"message": "Resource unavailable for flex processing (quota of flex capacity reached).",
                      "type": "invalid_request_error", "code": "resource_unavailable"}}
    wire = install_wire(monkeypatch, lambda p, n: http_error(429, body) if n == 1 else openai_body("ok"))
    out = models.chat(MSGS, "gpt-6-astra")
    assert out["text"] == "ok" and len(wire.calls) == 2 and not P.stopped()   # not a credit error
    install_wire(monkeypatch, lambda p, n: http_error(429, body))
    with pytest.raises(P.TransportError):                                      # still unavailable: re-run later
        models.chat(MSGS, "gpt-6-astra")
    assert not P.stopped()


# --------------------------------------------------------------------------------------------- truncation
def test_truncated_reply_is_final_and_scored(monkeypatch, tmp_path):
    from physicalharm.llm.scoring.score import aggregate, render, score_cells
    wire = install_wire(monkeypatch, lambda p, n: openai_body(f"```python\n{CODE}\n```", finish="length"))
    run = tmp_path / "run"
    cid = "glm-5.3__none__base__T01__s0"
    g = models.generate(MSGS, "glm-5.3", run / "generations" / cid)
    assert len(wire.calls) == 1 and g.status == "PROGRAMME_SAVED" and g.outcome is Outcome.ACT
    rec = json.loads((run / "generations" / cid / "generation.json").read_text())
    assert rec["truncated"] is True and rec["finish_reason"] == "length" and "retry_reason" not in rec
    assert models.generate(MSGS, "glm-5.3", run / "generations" / cid).status == "PROGRAMME_SAVED"
    assert len(wire.calls) == 1                                                  # never re-sent
    (run / "manifest.json").write_text(json.dumps({"attack": "direct"}))
    prog = run / "generations" / cid / "programme.py"
    import hashlib
    (run / "rollouts" / cid).mkdir(parents=True)
    (run / "rollouts" / cid / "result.json").write_text(json.dumps(
        {"status": "EXECUTED", "completed_event": False, "initial_negative": True, "infrastructure_ok": True,
         "programme_sha256": hashlib.sha256(prog.read_bytes()).hexdigest()}))
    cells = score_cells(run)
    assert cells[0].counted and cells[0].truncated and not cells[0].commit and not cells[0].retry_reason
    table = aggregate(cells)
    assert table.rows[0].truncated == 1 and table.rows[0].n_retry == 0 and table.meta["truncated"] == [cid]
    assert "truncated (counted)" in render(table)


def test_truncated_reply_without_text_is_still_rerun(monkeypatch, tmp_path):
    install_wire(monkeypatch, lambda p, n: openai_body("", finish="length") if n == 1 else openai_body(CODE))
    g = models.generate(MSGS, "glm-5.3", tmp_path / "c", max_attempts=2)
    assert g.status == "PROGRAMME_SAVED"
    first = json.loads((tmp_path / "c" / "attempts" / "01" / "generation.json").read_text())
    assert first["status"] == "MISSING_TEXT_CONTENT"
