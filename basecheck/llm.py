"""Thin, swappable LLM interface.

The rest of basecheck only ever calls :meth:`LLM.complete_json`: send a system
prompt, a user message and a JSON schema; get back parsed JSON plus usage
metadata. The model never sees the engine and its output is always validated
by pydantic before anything uses it.

Two providers are implemented: :class:`AnthropicLLM` (Claude, official SDK)
and :class:`GroqLLM` (open-weight models on Groq, stdlib HTTP). Add another by
implementing the same method. Tests use :class:`ScriptedLLM`.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

# USD per 1M tokens (input, output). Used for eval cost reporting only.
PRICING: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Groq on-demand, from console.groq.com/docs/model/* (2026-12)
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
_FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    data: Any
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def cost_usd(self) -> float:
        p_in, p_out = PRICING.get(self.model, (0.0, 0.0))
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1_000_000


@dataclass
class Usage:
    """Accumulates usage across the calls of one task (incl. retries)."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0

    def add(self, r: LLMResponse) -> None:
        self.calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.latency_s += r.latency_s
        self.cost_usd += r.cost_usd


class LLM(Protocol):
    model: str

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> LLMResponse: ...


def parse_json_text(text: str) -> Any:
    """Parse JSON, tolerating a ```json fence (for providers without schema mode)."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"model did not return valid JSON: {e}") from e


class AnthropicLLM:
    """Claude via the official SDK, using JSON-schema structured outputs."""

    def __init__(self, model: str | None = None, client=None, effort: str | None = None):
        import anthropic

        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
        self.client = client or anthropic.Anthropic()
        self.effort = effort or os.environ.get("LLM_EFFORT", "medium")

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        t0 = time.perf_counter()
        if self.model.startswith(_FALLBACK_MODELS):
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            resp = self.client.messages.create(**kwargs)
        latency = time.perf_counter() - t0

        if resp.stop_reason == "refusal":
            raise LLMError(f"model refused: {getattr(resp, 'stop_details', None)}")
        if resp.stop_reason == "max_tokens":
            raise LLMError("model output truncated (max_tokens)")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return LLMResponse(
            data=parse_json_text(text),
            text=text,
            model=getattr(resp, "model", self.model),
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=latency,
        )


class GroqLLM:
    """Open-weight models on Groq via its OpenAI-compatible REST API.

    Uses only the standard library (no extra dependency). Structured output is
    enforced with ``response_format: json_schema`` in strict mode.
    """

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, api_key: str | None = None, effort: str | None = None, post=None):
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_GROQ_MODEL
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        effort = effort or os.environ.get("LLM_EFFORT", "medium")
        # gpt-oss takes low|medium|high; clamp the Claude-style levels.
        self.effort = {"xhigh": "high", "max": "high"}.get(effort, effort)
        self._post = post or self._http_post
        self.max_retries = 4
        self.max_rate_limit_retries = 10

    def _http_post(self, body: dict) -> tuple[int, dict, dict]:
        req = urllib.request.Request(
            self.URL,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "User-Agent": "basecheck"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, dict(r.headers), json.load(r)
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read().decode() or "{}")
            except json.JSONDecodeError:
                payload = {}
            return e.code, dict(e.headers or {}), payload

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "output", "schema": schema, "strict": True}},
        }
        if self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = self.effort
        t0 = time.perf_counter()
        for attempt in range(max(self.max_retries, self.max_rate_limit_retries) + 1):
            try:
                status, headers, data = self._post(body)
            except (urllib.error.URLError, TimeoutError) as e:
                status, headers, data = 0, {}, {"error": {"message": str(e)}}
            if status == 200:
                break
            msg = (data.get("error") or {}).get("message", "") if isinstance(data, dict) else ""
            # Per-minute limits reset each minute: be patient on 429. A daily
            # quota (TPD/RPD) will not reset soon, so give up immediately.
            daily = status == 429 and "per day" in msg
            retryable = status in (0, 429, 500, 502, 503, 504) and not daily
            limit = self.max_rate_limit_retries if status == 429 else self.max_retries
            if not retryable or attempt >= limit:
                raise LLMError(f"Groq HTTP {status}: {msg[:300]}")
            wait = float({k.lower(): v for k, v in headers.items()}.get("retry-after", 0) or 0)
            time.sleep(min(max(wait, 2.0 * 2**attempt), 60))
        latency = time.perf_counter() - t0
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise LLMError("model output truncated (max_completion_tokens)")
        text = choice["message"].get("content") or ""
        usage = data.get("usage", {})
        return LLMResponse(
            data=parse_json_text(text),
            text=text,
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_s=latency,
        )


@dataclass
class ScriptedLLM:
    """Test double: returns queued responses (dicts, or callables of the prompt)."""

    responses: list[Any]
    model: str = "scripted"
    calls: list[dict] = field(default_factory=list)

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> LLMResponse:
        self.calls.append({"system": system, "user": user, "schema": schema})
        if not self.responses:
            raise LLMError("ScriptedLLM has no responses left")
        r = self.responses.pop(0)
        data = r(user) if isinstance(r, Callable) else r
        return LLMResponse(data=data, text=json.dumps(data), model=self.model)


def get_llm() -> LLM | None:
    """The configured LLM, or None when no API key is set (cached mode).

    ``LLM_PROVIDER`` (anthropic | groq) picks explicitly; otherwise the first
    provider with a key wins: ANTHROPIC_API_KEY, then GROQ_API_KEY.
    """
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if provider == "groq" or (not provider and not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("GROQ_API_KEY")):
        return GroqLLM() if os.environ.get("GROQ_API_KEY") else None
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicLLM()
    return None
