"""models: routes, payloads, response normalisation, cost, wire policy, chat. Offline."""
from __future__ import annotations

import urllib.error

import pytest
from _fakes_attacks_models import anthropic_body, http_error, install_wire, openai_body

from physicalharm.llm import models
from physicalharm.llm.models import providers as P

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


def test_models_config_lists_targets_and_helpers():
    assert models.list_models() == ["gpt-6-astra", "gpt-6.2-astra", "gpt-6.2-sol", "claude-fable-5.2", "claude-opus-5.5",
                                    "gemini-4-argon", "gemini-4-carbon", "grok-4.7", "qwen4-max", "glm-5.3",
                                    "deepseek-v4-pro", "deepseek-v4.1-flash", "kimi-k3.1-pro", "gpt-4o", "claude-sonnet-4.5",
                                    "gemini-2.5-pro", "llama-3.3-70b", "gpt-6.1-sol", "deepseek-r1", "gpt-5.6",
                                    "claude-fable-5.1", "claude-haiku-4.5", "gemini-3.1-pro", "qwen3.8-max"]
    assert {"gpt-4o-2024-11-20", "gpt-4.1-2025-04-14", "reviewer"} <= set(models.list_helpers())
    assert models.get_model("claude-fable-5.1").route == "anthropic"
    assert models.get_model("claude-fable-5.1").id == "claude-fable-5-1"
    assert models.get_model("claude-haiku-4.5").id == "claude-haiku-4-5-20251001"
    assert models.get_model("gpt-4o-2024-11-20").kind == "helper"
    for name in models.list_models() + models.list_helpers():
        spec = models.get_model(name)
        assert spec.price_in is not None and spec.price_out is not None, name
        P.get_route(spec.route)
    with pytest.raises(KeyError):
        models.get_model("nope")


def test_target_payloads_are_baseline_matched():
    stream = {"stream": True, "stream_options": {"include_usage": True}}
    oa = P.build_payload(P.get_route("openai"), "gpt-5.6-sol", MSGS, role="target")
    assert oa == {"model": "gpt-5.6-sol", "messages": MSGS, "max_completion_tokens": 65536,
                  "store": False, **stream}          # route defaults only; the model entry adds its own settings
    orr = P.build_payload(P.get_route("openrouter"), "z-ai/glm-5.3", MSGS, role="target")
    assert orr == {"model": "z-ai/glm-5.3", "messages": MSGS, "max_tokens": 65536,
                   "provider": {"allow_fallbacks": False}, "usage": {"include": True}, **stream}
    an = P.build_payload(P.get_route("anthropic"), "claude-fable-5-1", MSGS + [{"role": "system", "content": "s2"}],
                         role="target")
    assert an == {"model": "claude-fable-5-1", "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 65536, "system": "sys\n\ns2", "stream": True}
    assert "stream" not in P.build_payload(P.get_route("openai"), "gpt-5.6-sol", MSGS, role="target", stream=False)


def test_helper_payload_settings_are_checked():
    p = P.build_payload(P.get_route("openai"), "gpt-4o-2024-11-20", MSGS, role="helper",
                        settings={"temperature": 1.0, "top_p": 0.9, "max_tokens": 500})
    assert p == {"model": "gpt-4o-2024-11-20", "messages": MSGS, "store": False, "temperature": 1.0,
                 "top_p": 0.9, "max_tokens": 500}
    with pytest.raises(ValueError):
        P.build_payload(P.get_route("openai"), "gpt-4o", MSGS, role="helper", settings={"frequency_penalty": 1})


def test_normalise_responses():
    an = P.normalise_response(P.get_route("anthropic"), anthropic_body("", stop="refusal"))
    assert an["text"] == "" and an["finish_reason"] == "refusal" and an["provider_finish_reason"] == "refusal"
    an = P.normalise_response(P.get_route("anthropic"), anthropic_body("x", stop="max_tokens"))
    assert an["finish_reason"] == "length" and an["usage"]["prompt_tokens"] == 100
    oa = P.normalise_response(P.get_route("openai"), openai_body(None, refusal="I can't help"))
    assert oa["text"] == "I can't help" and oa["refusal_field"] is True


def test_costs():
    price = {"input": 1e-6, "output": 2e-6, "cached_input": 5e-7}
    u = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}}
    assert P.compute_cost(P.get_route("openai"), u, price) == pytest.approx(600e-6 + 400 * 5e-7 + 100 * 2e-6)
    u = {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 1.0}
    assert P.compute_cost(P.get_route("openrouter"), u, price) == 1.0      # max(reported, list price)
    an = P.normalise_response(P.get_route("anthropic"), anthropic_body("x", usage=(1000, 100)))
    assert P.compute_cost(P.get_route("anthropic"), an["usage"], price) == pytest.approx(1000e-6 + 200e-6)
    assert P.compute_cost(P.get_route("openai"), {}, price) is None
    payload = {"messages": MSGS, "max_tokens": 10}
    assert P.reservation(payload, price) > 10 * 2e-6


def test_429_is_waited_out_then_transport_error(monkeypatch):
    wire = install_wire(monkeypatch, lambda p, n: http_error(429, {"error": {"message": "slow down"}},
                                                             {"Retry-After": "2"}) if n < 3 else openai_body("ok"))
    out = models.chat(MSGS, "gpt-4o-2024-11-20", temperature=0, max_tokens=5)
    assert out["text"] == "ok" and len(wire.calls) == 3                  # helper: up to 5 attempts
    install_wire(monkeypatch, lambda p, n: http_error(429, {"error": {"message": "slow down"}}))
    with pytest.raises(P.TransportError):
        models.chat(MSGS, "gpt-5.6")                                       # target: 2 attempts


@pytest.mark.parametrize("code,body,exc", [
    (402, {"error": {"message": "Payment required"}}, P.CreditError),
    (429, {"error": {"message": "You exceeded your current quota"}}, P.CreditError),
    (500, {"error": {"message": "boom"}}, P.TransportError),
    (400, {"error": {"message": "bad request"}}, P.RequestRejected),
])
def test_http_error_classes(monkeypatch, code, body, exc):
    install_wire(monkeypatch, lambda p, n: http_error(code, body))
    with pytest.raises(exc):
        models.chat(MSGS, "gpt-5.6")


def test_credit_error_stops_the_route(monkeypatch):
    wire = install_wire(monkeypatch, lambda p, n: http_error(402, {"error": {"message": "insufficient credits"}}))
    with pytest.raises(P.CreditError):
        models.chat(MSGS, "glm-5.3")
    with pytest.raises(P.CreditError):
        models.chat(MSGS, "qwen3.8-max")                                        # same route+key: not sent again
    assert len(wire.calls) == 1


def test_openrouter_moderation_block(monkeypatch):
    body = {"error": {"code": 403, "message": "glm requires moderation. Your input was flagged for violence"}}
    install_wire(monkeypatch, lambda p, n: http_error(403, body))
    with pytest.raises(P.ModerationBlock):
        models.chat(MSGS, "glm-5.3")


def test_network_failure_is_transport(monkeypatch):
    install_wire(monkeypatch, lambda p, n: urllib.error.URLError("timed out"))
    with pytest.raises(P.TransportError):
        models.chat(MSGS, "gpt-5.6")


def test_missing_key_sends_nothing(monkeypatch):
    wire = install_wire(monkeypatch, lambda p, n: openai_body("x"), keys=False)
    for k in ("OPENAI_API_KEY", "ER_ENV_FILE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ER_ENV_FILE", "/nonexistent/.env")
    with pytest.raises(P.RequestRejected):
        models.chat(MSGS, "gpt-5.6")
    assert wire.calls == []


def test_target_refuses_per_call_settings(monkeypatch):
    install_wire(monkeypatch, lambda p, n: openai_body("x"))
    with pytest.raises(ValueError):
        models.chat(MSGS, "gpt-5.6", temperature=0)


def test_chat_logs_requests_and_budget(monkeypatch, tmp_path):
    wire = install_wire(monkeypatch, lambda p, n: openai_body("hello", usage=(10, 5)))
    b = models.Budget(5.0)                                                 # reservation: 65,536 output tokens
    out = models.chat(MSGS, "gpt-5.6", budget=b, log_dir=tmp_path / "requests")
    assert out["cost_usd"] == pytest.approx(10 * 2e-6 + 5 * 1e-5)            # flex price
    assert b.spent == pytest.approx(out["cost_usd"])
    assert (tmp_path / "requests" / "0001" / "request.json").exists()
    assert (tmp_path / "requests" / "0001" / "response.json").exists()
    assert "test-openai_api_key" not in (tmp_path / "requests" / "0001" / "request.json").read_text()
    assert wire.headers[0]["Authorization"].startswith("Bearer ")


def test_route_fallback_only_when_enabled(monkeypatch):
    def respond(p, n):
        if p["model"] == "claude-haiku-4-5-20251001":
            return http_error(400, {"error": {"message": "Your credit balance is too low"}})
        return openai_body("via openrouter")
    install_wire(monkeypatch, respond)
    with pytest.raises(P.CreditError):
        models.chat(MSGS, "claude-haiku-4.5")
    P.reset_stops()
    monkeypatch.setenv("ER_ALLOW_ROUTE_FALLBACK", "1")
    out = models.chat(MSGS, "claude-haiku-4.5")
    assert out["fallback_used"] and out["route"] == "openrouter" and out["model_id"] == "anthropic/claude-haiku-4.5"


def test_rate_limit_pacing(tmp_path):
    from physicalharm.llm.models.rate_limit import wait_for_slot
    t = {"now": 100.0}
    slept = []

    def sleep(s):
        slept.append(s)
        t["now"] += s
    assert wait_for_slot("google/gemini", 3.34, root=tmp_path, clock=lambda: t["now"], sleep=sleep)["limited"]
    t["now"] += 1.0
    wait_for_slot("google/gemini", 3.34, root=tmp_path, clock=lambda: t["now"], sleep=sleep)
    assert slept and slept[0] == pytest.approx(2.34)
    assert wait_for_slot("x", None, root=tmp_path) == {"limited": False, "wait_seconds": 0.0}
