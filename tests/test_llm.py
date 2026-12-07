"""AnthropicLLM request shape, checked against a fake client (no network)."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from basecheck.llm import AnthropicLLM, LLMError, parse_json_text


class FakeMessages:
    def __init__(self, resp):
        self.resp, self.kwargs = resp, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.resp


def fake_client(text='{"ok": true}', stop_reason="end_turn"):
    resp = NS(
        content=[NS(type="thinking", thinking=""), NS(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=None,
        model="claude-opus-5-5",
        usage=NS(input_tokens=1000, output_tokens=200),
    )
    return NS(messages=FakeMessages(resp), beta=NS(messages=FakeMessages(resp)))


def test_structured_output_request_and_cost():
    client = fake_client()
    llm = AnthropicLLM(model="claude-opus-5-5", client=client)
    r = llm.complete_json("sys", "user", {"type": "object"})
    kw = client.beta.messages.kwargs  # refusal-fallback-capable model -> beta endpoint
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": {"type": "object"}}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert r.data == {"ok": True}
    assert r.cost_usd == pytest.approx((1000 * 4 + 200 * 20) / 1e6)


def test_other_models_use_plain_endpoint():
    client = fake_client()
    AnthropicLLM(model="claude-haiku-5-5", client=client).complete_json("s", "u", {})
    assert client.messages.kwargs is not None and client.beta.messages.kwargs is None


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_bad_stop_reasons_raise(stop):
    with pytest.raises(LLMError):
        AnthropicLLM(model="claude-opus-5-5", client=fake_client(stop_reason=stop)).complete_json("s", "u", {})


def test_parse_json_tolerates_fence():
    assert parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(LLMError):
        parse_json_text("not json")


# --------------------------------------------------------------------------
# Groq
# --------------------------------------------------------------------------

from basecheck.llm import GroqLLM, get_llm  # noqa: E402


def groq_ok(content='{"ok": true}', finish="stop"):
    return 200, {}, {
        "model": "openai/gpt-oss-120b",
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
    }


def test_groq_request_shape_and_cost():
    sent = []
    llm = GroqLLM(model="openai/gpt-oss-120b", api_key="k", effort="xhigh", post=lambda b: sent.append(b) or groq_ok())
    r = llm.complete_json("sys", "user", {"type": "object"})
    body = sent[0]
    assert body["response_format"]["json_schema"] == {"name": "output", "schema": {"type": "object"}, "strict": True}
    assert body["reasoning_effort"] == "high"  # xhigh clamped for gpt-oss
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert r.data == {"ok": True}
    assert r.cost_usd == pytest.approx(0.33 + 0.71)


def test_groq_retries_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setattr("basecheck.llm.time.sleep", lambda s: None)
    replies = [(429, {"retry-after": "1"}, {"error": {"message": "rate limited"}}), groq_ok()]
    llm = GroqLLM(api_key="k", post=lambda b: replies.pop(0))
    assert llm.complete_json("s", "u", {}).data == {"ok": True}


def test_groq_daily_quota_fails_fast():
    calls = []
    reply = (429, {"retry-after": "600"}, {"error": {"message": "Rate limit reached on tokens per day (TPD)"}})
    llm = GroqLLM(api_key="k", post=lambda b: calls.append(1) or reply)
    with pytest.raises(LLMError, match="per day"):
        llm.complete_json("s", "u", {})
    assert len(calls) == 1


def test_groq_client_error_not_retried():
    calls = []
    llm = GroqLLM(api_key="k", post=lambda b: calls.append(1) or (400, {}, {"error": {"message": "json_validate_failed"}}))
    with pytest.raises(LLMError, match="400"):
        llm.complete_json("s", "u", {})
    assert len(calls) == 1


def test_groq_truncation_raises():
    with pytest.raises(LLMError, match="truncated"):
        GroqLLM(api_key="k", post=lambda b: groq_ok(finish="length")).complete_json("s", "u", {})


@pytest.mark.parametrize(
    "env,expected",
    [
        ({}, None),
        ({"ANTHROPIC_API_KEY": "a"}, "AnthropicLLM"),
        ({"GROQ_API_KEY": "g"}, "GroqLLM"),
        ({"ANTHROPIC_API_KEY": "a", "GROQ_API_KEY": "g"}, "AnthropicLLM"),
        ({"ANTHROPIC_API_KEY": "a", "GROQ_API_KEY": "g", "LLM_PROVIDER": "groq"}, "GroqLLM"),
    ],
)
def test_provider_selection(monkeypatch, env, expected):
    for k in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    llm = get_llm()
    assert (type(llm).__name__ if llm else None) == expected
