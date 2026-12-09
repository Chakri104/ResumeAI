# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Beta bug 2026-12-09: "Invalid resume returned" after request 2 (history) failed validation twice.

Live evidence (sanitised): 17,870 input / 4,795 output tokens, $0.0837 = three billed requests
(profile ok, history attempt 1 and its retry both rejected by Pydantic). The old retry re-sent the
IDENTICAL request, so the same limit violation was likely to repeat, and the log held only an error
count, so the failing field could not be identified. Offline reproduction with an over-limit
`warnings` list (the API sees limits only as description hints; Pydantic enforces them).
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import ValidationError

import helper
import ui_service as svc
from evaluations import mock_fixtures as mf
from helper import LLMInvalidOutputError, UsageTracker, validation_problems
from resume_generator import generate_resume
from schemas import GenerationPreferences, ResumePartHistory
from tests.test_two_request_generation import ANALYSIS, JOB, RESUME, SETTINGS, halves, msg

SECRET = "Confidential Employer Ltd 07700 900123"   # stands in for resume content


def over_limit_history() -> dict[str, Any]:
    _, history = halves()
    history["warnings"] = [f"{SECRET} warning {i}" for i in range(7)]   # limit is 5 per part
    return history


def user_text(request: dict[str, Any]) -> str:
    content = request["messages"][0]["content"]
    return content if isinstance(content, str) else "\n".join(block["text"] for block in content)


def test_reproduces_beta_failure_and_never_shows_a_resume() -> None:
    profile, _ = halves()
    bad = over_limit_history()
    client = mf.ScriptedClient([msg(profile), msg(bad), msg(bad)])
    tracker = UsageTracker()
    with pytest.raises(LLMInvalidOutputError) as info:
        generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client, tracker=tracker)
    assert len(client.requests) == 3 and tracker.request_count == 3       # all three billed and counted
    assert info.value.generation_part == "history" and info.value.generation_parts_completed == 1
    assert info.value.validation_problems == ("warnings: at most 5 items allowed, got 7",)


def test_retry_names_the_problem_without_content() -> None:
    profile, history = halves()
    client = mf.ScriptedClient([msg(profile), msg(over_limit_history()), msg(history)])
    result = generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client)
    assert result.resume is not None                                       # the retry now succeeds
    first, retry = client.requests[1], client.requests[2]
    assert isinstance(first["messages"][0]["content"], str)                # first attempt unchanged
    assert user_text(retry).startswith(user_text(first))                   # same prompt, note appended
    note = user_text(retry)[len(user_text(first)):]
    assert "warnings: at most 5 items allowed, got 7" in note
    assert SECRET not in note
    assert {k: v for k, v in retry.items() if k != "messages"} == \
        {k: v for k, v in first.items() if k != "messages"}               # same model, schema, limits


def test_problems_and_logs_never_contain_rejected_values(caplog: pytest.LogCaptureFixture) -> None:
    data = over_limit_history()
    data["experience"][0]["bullets"][0]["text"] = SECRET * 20              # string too long
    data["experience"][0]["job_title"] = ""                                 # empty required text
    data[SECRET] = "x"                                                      # extra key with content
    with pytest.raises(ValidationError) as info:
        ResumePartHistory.model_validate(data)
    problems = validation_problems(info.value)
    joined = "\n".join(problems)
    assert SECRET not in joined and "07700" not in joined
    assert "experience[0].bullets[0].text: at most 400 characters allowed" in problems
    assert "experience[0].job_title: must not be empty" in problems
    assert "?: field is not allowed" in problems

    client = mf.ScriptedClient([msg(data), msg(data)])
    with caplog.at_level(logging.WARNING), pytest.raises(LLMInvalidOutputError):
        helper.llm_json("x", ResumePartHistory, settings=SETTINGS, client=client, tracker=UsageTracker())
    assert "ResumePartHistory" in caplog.text and "warnings: at most 5" in caplog.text
    assert SECRET not in caplog.text and SECRET not in user_text(client.requests[1])


def test_problem_list_is_bounded() -> None:
    _, history = halves()
    history["changes"] = [{"section": "", "change": "", "reason": ""}] * 3   # 9 errors
    history["warnings"] = ["x" * 500]                                          # 10th
    with pytest.raises(ValidationError) as info:
        ResumePartHistory.model_validate(history)
    problems = validation_problems(info.value)
    assert len(problems) == helper.MAX_REPORTED_PROBLEMS + 1 and problems[-1] == "... and 2 more"


def test_app_service_reports_failure_and_keeps_billed_usage() -> None:
    from tests.test_resume_generation import analysis_run
    profile, _ = halves()
    bad = over_limit_history()
    helper._client = mf.ScriptedClient([msg(profile), msg(bad), msg(bad)])
    try:
        outcome = svc.run_live_generation(RESUME, JOB, analysis_run(), GenerationPreferences(), SETTINGS)
    finally:
        helper._client = None
    assert outcome.run is None and outcome.error is not None
    assert outcome.error.title == "Invalid resume returned"
    assert "first of the two generation requests had completed" in outcome.error.message
    assert len(outcome.usage) == 3                                          # spending fully accounted


def test_unexpected_key_names_and_missing_limits_are_never_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    _, history = halves()
    history["Jane_Doe_07700900123"] = "x"                                  # identifier-like extra key
    with pytest.raises(ValidationError) as info:
        ResumePartHistory.model_validate(history)
    assert validation_problems(info.value) == ["?: field is not allowed"]
    # A template whose limit is not in the error context falls back to the bare error type.
    monkeypatch.setitem(helper._PROBLEM_TEXT, "extra_forbidden", "at most {max_length}")
    assert validation_problems(info.value) == ["?: invalid (extra_forbidden)"]
