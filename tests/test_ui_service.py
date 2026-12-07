# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Tests for ui_service.py (pure Python, no Streamlit) and scoring.effective_weights."""

from __future__ import annotations

import copy
import json
from typing import Any

import anthropic
import pytest

import helper
import ui_service as svc
from helper import EXAMPLES_DIR, Settings, load_example
from matcher import InputValidationError
from scoring import SCORE_WEIGHTS, effective_weights
from tests.test_helper import FAKE_KEY, MODEL, REQUEST, fake_client, make_message, status_error

RESUME = load_example("sample_resume.txt")
JOB = load_example("sample_job.txt")
SAMPLE = json.loads((EXAMPLES_DIR / "sample_analysis.json").read_text(encoding="utf-8"))
SETTINGS = Settings(anthropic_api_key=FAKE_KEY, anthropic_model=MODEL)


@pytest.fixture(autouse=True)
def clean_client() -> Any:
    helper.reset_client()
    helper.usage_tracker.reset()
    yield
    helper.reset_client()
    assert helper.usage_tracker.request_count == 0  # never the process-wide tracker


def reply(data: dict[str, Any], output_tokens: int = 2_000) -> anthropic.types.Message:
    return make_message(json.dumps(data), input_tokens=5_000, output_tokens=output_tokens)


# --- effective_weights -------------------------------------------------------------
def test_effective_weights_all_applicable_equal_score_weights() -> None:
    assert effective_weights() == pytest.approx(SCORE_WEIGHTS)


def test_effective_weights_redistribute_and_sum_to_one() -> None:
    weights = effective_weights(["required_skills", "experience_level", "domain_knowledge"])
    assert "tools_and_technologies" not in weights
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["required_skills"] == pytest.approx(0.50 / 0.90)


# --- fingerprint, escaping, bands --------------------------------------------------
def test_fingerprint() -> None:
    assert svc.fingerprint(RESUME, JOB) == svc.fingerprint(f"  {RESUME}\n", JOB)
    assert svc.fingerprint(RESUME, JOB) != svc.fingerprint(RESUME + "x", JOB)
    assert svc.fingerprint("ab", "c") != svc.fingerprint("a", "bc")  # parts are separated
    assert RESUME[:20] not in svc.fingerprint(RESUME, JOB)


@pytest.mark.parametrize(
    "attack",
    ["[click](https://evil.example)", "![pixel](https://evil.example/t.png)", "<b>bold</b>",
     "$x^2$", ":red[alarm]", "# Heading", "**bold**", "`code`"],
)
def test_escape_markdown_neutralises_formatting(attack: str) -> None:
    escaped = svc.escape_markdown(attack)
    assert escaped != attack
    # Every special character is preceded by a backslash.
    for char in "[]()!<>$:#*`":
        assert f"{char}" not in escaped.replace(f"\\{char}", "")


def test_escape_markdown_keeps_plain_text() -> None:
    assert svc.escape_markdown("Python and SQL") == "Python and SQL"


@pytest.mark.parametrize(("score", "band"), [(100, "Strong"), (90, "Strong"), (89, "Good"),
                                             (70, "Good"), (69, "Partial"), (40, "Partial"),
                                             (39, "Weak"), (1, "Weak"), (0, "None")])
def test_score_band(score: int, band: str) -> None:
    assert svc.score_band(score) == band


# --- Friendly errors -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("exc", "title"),
    [
        (InputValidationError("The resume is empty."), "Check your input"),
        (helper.ConfigurationError("ANTHROPIC_API_KEY is not set."), "API not configured"),
        (helper.LLMAuthenticationError("bad key"), "Authentication failed"),
        (helper.LLMRateLimitError("slow down"), "Rate limit reached"),
        (helper.LLMTimeoutError("timeout"), "Network problem"),
        (helper.LLMConnectionError("offline"), "Network problem"),
        (helper.LLMRefusalError("declined", category="cyber"), "Claude declined this request"),
        (helper.LLMTruncatedError("cut"), "Analysis was cut off"),
        (helper.LLMInvalidOutputError("bad"), "Invalid analysis returned"),
        (helper.LLMAPIError("500"), "Anthropic API error"),
        (KeyError("resume text in a key"), "Unexpected error"),
    ],
)
def test_friendly_error_titles(exc: Exception, title: str) -> None:
    assert svc.friendly_error(exc).title == title


def test_unknown_errors_never_echo_their_message() -> None:
    error = svc.friendly_error(ValueError("ALEX RIVERA private detail"))
    assert "ALEX RIVERA" not in error.message


def test_check_inputs() -> None:
    assert svc.check_inputs(RESUME, JOB) is None
    problem = svc.check_inputs("", JOB)
    assert problem is not None and "resume is empty" in problem.message


def test_config_status_reports_problems_without_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helper, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    settings, problems = svc.config_status()
    assert settings is not None and problems == ["ANTHROPIC_MODEL is not set."]
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "lots")
    assert svc.config_status() == (None, ["ANTHROPIC_MAX_TOKENS must be a number."])


# --- Live analysis wrapper (mocked) ---------------------------------------------------------
def test_run_live_analysis_success_attributes_usage_to_the_run() -> None:
    helper._client = fake_client(reply(SAMPLE))
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS)
    assert outcome.error is None and outcome.run is not None
    run = outcome.run
    assert not run.is_demo and run.model == MODEL
    assert run.result.final_score == 79
    assert run.usage == outcome.usage and len(run.usage) == 1
    assert run.cost_usd == pytest.approx(5_000 * 2e-6 + 2_000 * 10e-6)
    assert run.fingerprint == svc.fingerprint(RESUME, JOB)


def test_run_live_analysis_keeps_usage_of_failed_billed_attempts() -> None:
    broken = copy.deepcopy(SAMPLE)
    del broken["score_breakdown"]
    helper._client = fake_client(reply(broken), reply(broken))
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS)
    assert outcome.run is None
    assert outcome.error is not None and outcome.error.title == "Invalid analysis returned"
    assert len(outcome.usage) == 2  # first attempt + the one validation retry


@pytest.mark.parametrize(
    "sdk_error",
    [status_error(anthropic.AuthenticationError, 401), anthropic.APIConnectionError(request=REQUEST)],
)
def test_run_live_analysis_never_raises(sdk_error: Exception) -> None:
    helper._client = fake_client(sdk_error)
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS)
    assert outcome.run is None and outcome.error is not None and outcome.usage == ()


def test_run_live_analysis_without_settings() -> None:
    outcome = svc.run_live_analysis(RESUME, JOB, None)
    assert outcome.error is not None and outcome.error.title == "API not configured"


def test_run_live_analysis_rejects_bad_input_before_any_request() -> None:
    client = fake_client()
    helper._client = client
    outcome = svc.run_live_analysis("   ", JOB, SETTINGS)
    assert outcome.error is not None and outcome.error.title == "Check your input"
    client.messages.create.assert_not_called()


# --- Demo ------------------------------------------------------------------------------------
def test_demo_run_is_offline_free_and_labelled() -> None:
    client = fake_client()
    helper._client = client
    run = svc.load_demo_run()
    assert run.is_demo
    assert run.usage == () and run.cost_usd == 0 and run.model is None
    assert run.result.final_score == 79
    assert run.result.evidence_issues == []
    assert run.fingerprint == svc.fingerprint(RESUME, JOB)
    client.messages.create.assert_not_called()
