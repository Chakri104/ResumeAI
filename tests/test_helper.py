# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 2 tests for helper.py.

Every test uses a fake client - no network access and no paid API calls.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
from anthropic.types import Message
from pydantic import BaseModel

import helper
from helper import (
    ConfigurationError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMInvalidOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMTimeoutError,
    LLMTruncatedError,
    Pricing,
    Settings,
    UsageTracker,
    estimate_cost,
    llm,
    llm_json,
    validate_settings,
)

FAKE_KEY = "sk-ant-test-not-a-real-key"
MODEL = "claude-sonnet-5-5"
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


# --- Fixtures & builders ----------------------------------------------------
class SkillSummary(BaseModel):
    """Small fictional schema used to test structured output."""

    name: str
    skills: list[str]


@pytest.fixture
def settings() -> Settings:
    return Settings(anthropic_api_key=FAKE_KEY, anthropic_model=MODEL, max_tokens=256)


@pytest.fixture
def tracker() -> UsageTracker:
    return UsageTracker()


def make_message(
    text: str | None = "Hello from Claude",
    stop_reason: str = "end_turn",
    input_tokens: int = 100,
    output_tokens: int = 20,
    stop_details: dict[str, Any] | None = None,
) -> Message:
    content = [] if text is None else [{"type": "text", "text": text}]
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
    )


def fake_client(*responses: Message | Exception) -> MagicMock:
    """A stand-in for anthropic.Anthropic whose messages.create returns/raises in order."""
    client = MagicMock(spec=anthropic.Anthropic)
    client.messages.create.side_effect = list(responses)
    return client


def status_error(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    return cls("error", response=httpx2.Response(code, request=REQUEST), body=None)


# --- Successful text generation --------------------------------------------
def test_llm_returns_text(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message("Hi Alex!"))
    assert llm("Say hi", settings=settings, client=client, tracker=tracker) == "Hi Alex!"


def test_llm_sends_thinking_off_by_default(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message())
    llm("Say hi", system="Be brief.", settings=settings, client=client, tracker=tracker)
    request = client.messages.create.call_args.kwargs
    assert request["model"] == MODEL
    assert request["max_tokens"] == 256  # from settings
    assert request["thinking"] == {"type": "between_tools"}
    assert request["output_config"] == {"effort": "low"}
    assert request["system"] == "Be brief."
    assert "temperature" not in request  # rejected by Sonnet 5.5


def test_llm_thinking_on_and_max_tokens_override(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message())
    llm("Hard task", thinking=True, effort="high", max_tokens=2000,
        settings=settings, client=client, tracker=tracker)
    request = client.messages.create.call_args.kwargs
    assert request["thinking"] == {"type": "adaptive"}
    assert request["max_tokens"] == 2000


def test_effort_above_high_requires_thinking(settings: Settings, tracker: UsageTracker) -> None:
    with pytest.raises(ValueError):
        llm("x", effort="xhigh", settings=settings, client=fake_client(), tracker=tracker)


# --- Successful structured output -------------------------------------------
def test_llm_json_returns_validated_model(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message('{"name": "Alex Rivera", "skills": ["Python", "SQL"]}'))
    result = llm_json("Extract", SkillSummary, settings=settings, client=client, tracker=tracker)
    assert isinstance(result, SkillSummary)
    assert result.skills == ["Python", "SQL"]
    output_format = client.messages.create.call_args.kwargs["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    assert output_format["schema"]["additionalProperties"] is False


# --- Missing configuration --------------------------------------------------
@pytest.mark.parametrize(
    ("key", "model", "expected"),
    [
        (None, MODEL, "ANTHROPIC_API_KEY"),
        (FAKE_KEY, None, "ANTHROPIC_MODEL"),
        (FAKE_KEY, "some-other-model", "ANTHROPIC_MODEL"),
    ],
)
def test_missing_or_invalid_config(key: str | None, model: str | None, expected: str) -> None:
    bad = Settings(anthropic_api_key=key, anthropic_model=model)
    client = fake_client()
    with pytest.raises(ConfigurationError, match=expected):
        llm("hi", settings=bad, client=client)
    client.messages.create.assert_not_called()


def test_config_errors_never_echo_the_key() -> None:
    bad = Settings(anthropic_api_key=FAKE_KEY, anthropic_model="wrong", max_tokens=0)
    assert all(FAKE_KEY not in problem for problem in validate_settings(bad))
    assert FAKE_KEY not in repr(bad)


def test_load_settings_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helper, "load_dotenv", lambda *_: None)  # ignore any real .env
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_MODEL", MODEL)
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "512")
    loaded = helper.load_settings()
    assert loaded.is_configured and loaded.max_tokens == 512


def test_non_numeric_env_value_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helper, "load_dotenv", lambda *_: None)
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "lots")
    with pytest.raises(ConfigurationError, match="ANTHROPIC_MAX_TOKENS"):
        helper.load_settings()


# --- API failures (after the SDK's own retries) -----------------------------
@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [
        (status_error(anthropic.AuthenticationError, 401), LLMAuthenticationError),
        (status_error(anthropic.PermissionDeniedError, 403), LLMAuthenticationError),
        (status_error(anthropic.RateLimitError, 429), LLMRateLimitError),
        (anthropic.APITimeoutError(request=REQUEST), LLMTimeoutError),
        (anthropic.APIConnectionError(request=REQUEST), LLMConnectionError),
        (status_error(anthropic.InternalServerError, 500), helper.LLMAPIError),
    ],
)
def test_sdk_errors_are_translated(
    sdk_error: Exception, expected: type[Exception], settings: Settings, tracker: UsageTracker
) -> None:
    client = fake_client(sdk_error)
    with pytest.raises(expected) as info:
        llm("hi", settings=settings, client=client, tracker=tracker)
    assert FAKE_KEY not in str(info.value)
    assert client.messages.create.call_count == 1  # no extra app-level retry loop
    assert tracker.request_count == 0  # nothing billed, nothing recorded


# --- Empty, truncated and refused responses ---------------------------------
def test_empty_response(settings: Settings, tracker: UsageTracker) -> None:
    with pytest.raises(LLMEmptyResponseError):
        llm("hi", settings=settings, client=fake_client(make_message(text=None)), tracker=tracker)


def test_whitespace_only_response(settings: Settings, tracker: UsageTracker) -> None:
    with pytest.raises(LLMEmptyResponseError):
        llm("hi", settings=settings, client=fake_client(make_message("   ")), tracker=tracker)


def test_truncated_response_still_records_usage(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message("Partial answ", stop_reason="max_tokens", output_tokens=256))
    with pytest.raises(LLMTruncatedError):
        llm("hi", settings=settings, client=client, tracker=tracker)
    assert tracker.total_output_tokens == 256  # tokens were spent and billed


def test_truncated_json_is_not_parsed_or_retried(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message('{"name": "Al', stop_reason="max_tokens"))
    with pytest.raises(LLMTruncatedError):
        llm_json("x", SkillSummary, settings=settings, client=client, tracker=tracker)
    assert client.messages.create.call_count == 1


def test_refusal(settings: Settings, tracker: UsageTracker) -> None:
    refusal = make_message(
        text=None, stop_reason="refusal",
        stop_details={"type": "refusal", "category": "general_harms", "explanation": None},
    )
    with pytest.raises(LLMRefusalError) as info:
        llm("hi", settings=settings, client=fake_client(refusal), tracker=tracker)
    assert info.value.category == "general_harms"


# --- Invalid JSON and schema validation -------------------------------------
def test_invalid_json_retries_then_fails(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message("not json"), make_message("still not json"))
    with pytest.raises(LLMInvalidOutputError):
        llm_json("x", SkillSummary, validation_retries=1,
                 settings=settings, client=client, tracker=tracker)
    assert client.messages.create.call_count == 2  # bounded: 1 try + 1 retry
    assert tracker.request_count == 2  # both attempts were billed


def test_schema_mismatch_recovers_on_retry(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(
        make_message('{"name": "Alex"}'),  # missing "skills"
        make_message('{"name": "Alex", "skills": ["Python"]}'),
    )
    result = llm_json("x", SkillSummary, settings=settings, client=client, tracker=tracker)
    assert result.skills == ["Python"]


def test_schema_mismatch_without_retries(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(make_message('{"name": 123, "skills": "Python"}'))
    with pytest.raises(LLMInvalidOutputError):
        llm_json("x", SkillSummary, validation_retries=0,
                 settings=settings, client=client, tracker=tracker)


# --- Token usage tracking ---------------------------------------------------
def test_usage_is_tracked_across_calls(settings: Settings, tracker: UsageTracker) -> None:
    client = fake_client(
        make_message(input_tokens=100, output_tokens=20),
        make_message('{"name": "A", "skills": []}', input_tokens=300, output_tokens=40),
    )
    llm("one", settings=settings, client=client, tracker=tracker)
    llm_json("two", SkillSummary, settings=settings, client=client, tracker=tracker)
    assert tracker.request_count == 2
    assert tracker.total_input_tokens == 400
    assert tracker.total_output_tokens == 60
    assert [r.operation for r in tracker.records] == ["text", "json"]


def test_usage_records_contain_no_prompt_text(settings: Settings, tracker: UsageTracker) -> None:
    secret_resume = "Alex Rivera, 42 Private Street"
    llm(secret_resume, settings=settings, client=fake_client(make_message("ok")), tracker=tracker)
    assert secret_resume not in repr(tracker.records)
    assert "ok" not in [str(v) for v in vars(tracker.records[0]).values()]


# --- Estimated cost ---------------------------------------------------------
def test_estimate_cost_uses_sonnet_5_5_prices() -> None:
    # 1M input at $2 + 1M output at $10 = $12
    assert estimate_cost(1_000_000, 1_000_000, Pricing()) == pytest.approx(12.0)
    # A typical small call: 1,000 in + 200 out = $0.002 + $0.002 = $0.004
    assert estimate_cost(1_000, 200, Pricing()) == pytest.approx(0.004)


def test_estimate_cost_includes_cache_tokens() -> None:
    cost = estimate_cost(0, 0, Pricing(), cache_creation_input_tokens=1_000_000,
                         cache_read_input_tokens=1_000_000)
    assert cost == pytest.approx(2.50 + 0.10)


def test_custom_pricing_is_respected() -> None:
    assert estimate_cost(1_000_000, 0, Pricing(input_per_mtok=5.0)) == pytest.approx(5.0)


def test_tracker_total_cost(settings: Settings, tracker: UsageTracker) -> None:
    llm("hi", settings=settings, tracker=tracker,
        client=fake_client(make_message(input_tokens=1_000, output_tokens=200)))
    assert tracker.total_cost_usd == pytest.approx(0.004)
    assert tracker.summary()["estimated_cost_usd"] == pytest.approx(0.004)


# --- Lazy client -------------------------------------------------------------
def test_client_is_created_lazily_and_reused(settings: Settings) -> None:
    helper.reset_client()
    try:
        first = helper.get_client(settings)
        assert helper.get_client(settings) is first
        assert first.max_retries == settings.max_retries
    finally:
        helper.reset_client()
