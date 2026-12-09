# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 11 step 2: the service layer reserves and settles beta spend in the persistent ledger.

The ledger is tests.fake_limit_store.FakeLimitStore (in memory); the real Postgres SQL is
tested in tests/test_usage_limits.py. All Anthropic clients are mocked.

The claims checked here:
* An invited beta viewer's analysis, generation and cover letter each reserve their worst case
  ONCE before anything is sent, and settle the estimated actual cost afterwards (success or failure).
* A limit or an unavailable ledger refuses the operation: no request, no usage (fail closed).
* A failed settlement never loses a successful result, and logs no email, pseudonym or DSN.
* Private live mode and the public demo never touch the ledger.
* A beta without RESUMEAI_DATABASE_URL or with a short RESUMEAI_USER_HASH_KEY blocks invited viewers.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pytest

import app_mode
import ui_service as svc
import usage_limits
from helper import UsageRecord
from schemas import CoverLetterPreferences, GenerationPreferences
from tests.fake_limit_store import FakeLimitStore
from tests.test_app import analysis_reply, install_client, offline  # noqa: F401 - autouse guard
from tests.test_beta import (  # noqa: F401 - fixtures
    INVITED,
    INVITED_VIEWER,
    JOB,
    PLACEHOLDER_HASH_KEY,
    RESUME,
    SETTINGS,
    beta,
    beta_no_consent,
    beta_app,
    limit_store,
    signed_in,
)

CREDENTIAL_MARKER = "do-not-leak-this-dsn"   # stands in for a real connection string


def _record(cost: float) -> UsageRecord:
    return UsageRecord(datetime.now(timezone.utc), "json", "claude-sonnet-5-5", 100, 50, 0, 0, cost, "end_turn", None)


def _fake_generation(monkeypatch: pytest.MonkeyPatch, cost: float, *, fail: bool = False) -> None:
    demo = svc.load_demo_generation()
    monkeypatch.setattr(svc, "generation_blocker", lambda *a: None)

    def fake(*args: Any, tracker: Any, before_request: Any = None, **kwargs: Any) -> Any:
        tracker.add(_record(cost / 2))
        tracker.add(_record(cost / 2))
        if fail:
            raise RuntimeError("second request failed")
        return demo.result

    monkeypatch.setattr(svc, "generate_resume", fake)


def _fake_letter(monkeypatch: pytest.MonkeyPatch, cost: float) -> None:
    demo = svc.load_demo_cover_letter()
    monkeypatch.setattr(svc, "cover_letter_blocker", lambda *a: None)

    def fake(*args: Any, tracker: Any, **kwargs: Any) -> Any:
        tracker.add(_record(cost))
        return demo.result

    monkeypatch.setattr(svc, "generate_cover_letter", fake)


def _generation(viewer: app_mode.Viewer = INVITED_VIEWER) -> svc.GenerationOutcome:
    return svc.run_live_generation(RESUME, JOB, svc.load_demo_run(), GenerationPreferences(), SETTINGS,
                                   viewer=viewer)


def _letter(viewer: app_mode.Viewer = INVITED_VIEWER) -> svc.CoverLetterOutcome:
    gen = svc.load_demo_generation()
    return svc.run_live_cover_letter(RESUME, JOB, svc.load_demo_run(), gen, gen.sections, "x", "ats",
                                     CoverLetterPreferences(), SETTINGS, viewer=viewer)


# --- Reserve, then settle ----------------------------------------------------------------
def test_invited_analysis_reserves_worst_case_then_settles_actual(beta: None, limit_store: FakeLimitStore) -> None:
    client = install_client(analysis_reply())
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.error is None and outcome.run is not None
    assert client.messages.create.call_count == 1
    worst = svc.estimate_analysis(RESUME, JOB, SETTINGS).worst_usd
    expected_user = usage_limits.pseudonymise(INVITED, PLACEHOLDER_HASH_KEY.encode())
    assert limit_store.reserve_calls == [(expected_user, worst)]
    actual = sum(r.estimated_cost_usd for r in outcome.usage)
    assert actual > 0 and limit_store.settle_calls == [(1, pytest.approx(actual))]
    assert limit_store.rows[1]["actual"] == pytest.approx(actual) and actual < worst


def test_failed_analysis_still_settles_the_billed_cost(beta: None, limit_store: FakeLimitStore) -> None:
    install_client(analysis_reply({"not": "valid"}), analysis_reply({"not": "valid"}))
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.run is None and outcome.error is not None and len(outcome.usage) == 2
    assert limit_store.settle_calls == [(1, pytest.approx(sum(r.estimated_cost_usd for r in outcome.usage)))]


def test_generation_reserves_once_with_the_whole_generation_worst_case(
        beta: None, limit_store: FakeLimitStore, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_generation(monkeypatch, 0.04)
    outcome = _generation()
    assert outcome.error is None and outcome.run is not None
    worst = svc.estimate_generation(RESUME, JOB, svc.load_demo_run(), SETTINGS).worst_usd
    assert [w for _, w in limit_store.reserve_calls] == [worst]
    assert limit_store.settle_calls == [(1, pytest.approx(0.04))]


def test_failed_generation_settles_what_was_billed(beta: None, limit_store: FakeLimitStore,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_generation(monkeypatch, 0.03, fail=True)
    outcome = _generation()
    assert outcome.run is None and len(outcome.usage) == 2
    assert len(limit_store.reserve_calls) == 1 and limit_store.settle_calls == [(1, pytest.approx(0.03))]


def test_cover_letter_reserves_once_and_settles(beta: None, limit_store: FakeLimitStore,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_letter(monkeypatch, 0.02)
    outcome = _letter()
    assert outcome.error is None and outcome.run is not None
    assert len(limit_store.reserve_calls) == 1 and limit_store.settle_calls == [(1, pytest.approx(0.02))]


# --- Refusals: nothing sent, no usage --------------------------------------------------------
@pytest.mark.parametrize("scope, title, resets", [
    ("user_daily", "Daily limit reached", "midnight UTC"),
    ("global_monthly", "Beta monthly limit reached", "1st of next month"),
])
def test_limit_reached_sends_nothing(beta: None, limit_store: FakeLimitStore, monkeypatch: pytest.MonkeyPatch,
                                     scope: str, title: str, resets: str) -> None:
    limit_store.fail_reserve = usage_limits.LimitExceeded(scope, 0.97, 1.0)  # type: ignore[arg-type]
    client = install_client(analysis_reply())
    _fake_generation(monkeypatch, 0.04)
    _fake_letter(monkeypatch, 0.02)
    for outcome in (svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER), _generation(), _letter()):
        assert outcome.run is None and outcome.usage == ()
        assert outcome.error.title == title
        assert "Nothing was sent" in outcome.error.message and resets in outcome.error.message
        if scope == "user_daily":   # the user's own usage is shown ...
            assert "$0.97" in outcome.error.message and "$1.00" in outcome.error.message
        else:                       # ... but never the shared pool's total (other people's usage)
            assert "$" not in outcome.error.message
    client.messages.create.assert_not_called()
    assert limit_store.settle_calls == []


def test_settled_actuals_count_instead_of_worst_cases(
        beta: None, limit_store: FakeLimitStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc, "estimate_analysis", lambda *a: svc.Estimate("analysis", 1, 0.05, 0.10))
    install_client(*[analysis_reply() for _ in range(10)])
    for _ in range(10):   # each settles at the actual (~$0.035), so more than 10 fit in $1.00
        assert svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER).error is None
    monkeypatch.setenv("RESUMEAI_USER_DAILY_LIMIT_USD", "0.40")
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.error.title == "Daily limit reached" and outcome.usage == ()


@pytest.mark.parametrize("failure", [usage_limits.StoreUnavailable(), RuntimeError(CREDENTIAL_MARKER)])
def test_unavailable_ledger_fails_closed(beta: None, limit_store: FakeLimitStore, monkeypatch: pytest.MonkeyPatch,
                                         caplog: pytest.LogCaptureFixture, failure: Exception) -> None:
    limit_store.fail_reserve = failure
    client = install_client(analysis_reply())
    _fake_generation(monkeypatch, 0.04)
    _fake_letter(monkeypatch, 0.02)
    with caplog.at_level(logging.DEBUG):
        outcomes = [svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER), _generation(), _letter()]
    for outcome in outcomes:
        assert outcome.run is None and outcome.usage == ()
        assert outcome.error.title == "Spending checks unavailable"
        assert CREDENTIAL_MARKER not in outcome.error.message
    client.messages.create.assert_not_called()
    assert CREDENTIAL_MARKER not in caplog.text and INVITED.casefold() not in caplog.text.casefold()


def test_store_factory_error_fails_closed(beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc, "limit_store", lambda: (_ for _ in ()).throw(OSError(CREDENTIAL_MARKER)))
    client = install_client(analysis_reply())
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.error.title == "Spending checks unavailable" and outcome.usage == ()
    client.messages.create.assert_not_called()


def test_settle_failure_keeps_the_result_and_logs_metadata_only(
        beta: None, limit_store: FakeLimitStore, caplog: pytest.LogCaptureFixture) -> None:
    limit_store.fail_settle = usage_limits.StoreUnavailable()
    install_client(analysis_reply())
    with caplog.at_level(logging.DEBUG):
        outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.error is None and outcome.run is not None and len(outcome.usage) == 1
    assert "settlement failed" in caplog.text
    user_hash = usage_limits.pseudonymise(INVITED, PLACEHOLDER_HASH_KEY.encode())
    for secret in (INVITED.casefold(), user_hash, "placeholder.invalid", PLACEHOLDER_HASH_KEY):
        assert secret not in caplog.text.casefold()
    assert limit_store.rows[1]["actual"] is None   # keeps counting at the worst case


# --- Other modes never touch the ledger ----------------------------------------------------
@pytest.mark.parametrize("deployment", ["live", "demo"])
def test_private_live_and_demo_never_touch_the_ledger(monkeypatch: pytest.MonkeyPatch, deployment: str) -> None:
    monkeypatch.setenv("RESUMEAI_MODE", deployment)
    monkeypatch.setattr(svc, "limit_store", lambda: pytest.fail("ledger used outside the beta"))
    _fake_generation(monkeypatch, 0.04)
    _fake_letter(monkeypatch, 0.02)
    client = install_client(analysis_reply())
    outcomes = [svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER), _generation(), _letter()]
    if deployment == "live":
        assert all(o.error is None for o in outcomes) and client.messages.create.call_count == 1
    else:
        assert all(o.run is None for o in outcomes)
        client.messages.create.assert_not_called()


# --- Missing secrets block invited viewers (fail closed) ---------------------------------
@pytest.mark.parametrize("variable, value", [
    ("RESUMEAI_DATABASE_URL", None),
    ("RESUMEAI_DATABASE_URL", "   "),
    ("RESUMEAI_USER_HASH_KEY", None),
    ("RESUMEAI_USER_HASH_KEY", "x" * 31),
])
def test_missing_ledger_settings_block_invited_viewers(beta: None, limit_store: FakeLimitStore,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       variable: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)
    config = svc.mode_config(INVITED_VIEWER)
    assert not config.is_live and any(variable in p for p in config.problems)
    assert all("placeholder.invalid" not in p and PLACEHOLDER_HASH_KEY not in p for p in config.problems)
    client = install_client(analysis_reply())
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.run is None and outcome.error.title == "Live mode is misconfigured" and outcome.usage == ()
    client.messages.create.assert_not_called()
    assert limit_store.reserve_calls == []
    # Visitors who are not invited still get the plain demo, with no server details.
    assert svc.mode_config(app_mode.ANONYMOUS).problems == ()


def test_private_live_mode_does_not_need_ledger_settings() -> None:
    config = app_mode.load_mode_config()
    assert config.is_live and config.problems == ()


# --- Limit settings ------------------------------------------------------------------------
def test_limit_defaults_and_overrides(beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    config = app_mode.load_mode_config()
    assert (config.user_daily_limit_usd, config.global_monthly_limit_usd) == (1.00, 8.00)
    monkeypatch.setenv("RESUMEAI_USER_DAILY_LIMIT_USD", "0.5")
    monkeypatch.setenv("RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD", "100")
    config = app_mode.load_mode_config()
    assert (config.user_daily_limit_usd, config.global_monthly_limit_usd) == (0.5, 100.0)
    assert config.problems == ()


@pytest.mark.parametrize("variable", ["RESUMEAI_USER_DAILY_LIMIT_USD", "RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD"])
@pytest.mark.parametrize("value", ["0", "-1", "100.01", "abc", "nan", "inf"])
def test_invalid_limits_block_the_beta_and_keep_defaults(beta: None, monkeypatch: pytest.MonkeyPatch,
                                                          variable: str, value: str) -> None:
    monkeypatch.setenv(variable, value)
    config = svc.mode_config(INVITED_VIEWER)
    assert not config.is_live and any(variable in p for p in config.problems)
    assert (config.user_daily_limit_usd, config.global_monthly_limit_usd) == (1.00, 8.00)


def test_invalid_limits_do_not_affect_private_live_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESUMEAI_USER_DAILY_LIMIT_USD", "abc")
    assert app_mode.load_mode_config().is_live


# --- UI ----------------------------------------------------------------------------------------
def test_account_popover_shows_the_configured_limits_without_a_database_query(
        beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESUMEAI_USER_DAILY_LIMIT_USD", "0.75")
    monkeypatch.setattr(svc, "limit_store", lambda: pytest.fail("ledger queried on page render"))
    at = beta_app(signed_in(INVITED))
    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    assert "Beta spending limits" in captions and "0.75" in captions and "8.00" in captions


def test_limit_error_is_shown_in_the_app(beta: None, limit_store: FakeLimitStore) -> None:
    limit_store.fail_reserve = usage_limits.LimitExceeded("user_daily", 0.97, 1.0)
    client = install_client(analysis_reply())
    at = beta_app(signed_in(INVITED))
    at.text_area(key="resume_text").input(RESUME)
    at.text_area(key="job_text").input(JOB)
    at.button(key="analyze").click().run()
    assert not at.exception
    shown = " ".join(str(e.proto) for e in at.main)
    assert "Daily limit reached" in shown
    client.messages.create.assert_not_called()


def test_uninvited_beta_visitor_does_not_see_limits(beta: None) -> None:
    at = beta_app(signed_in("someone.else@example.com"))
    assert not at.exception
    assert "Beta spending limits" not in " ".join(c.value for c in at.caption)


# --- A request that failed without a response may still be billed --------------------------
def _no_response_error(kind: str) -> Exception:
    from helper import APIErrorDetails, LLMError
    error = LLMError("request failed")
    error.details = APIErrorDetails(status=None, error_type=kind, message=None, request_id=None, retryable=True)
    return error


@pytest.mark.parametrize("kind", ["timeout", "connection_error"])
def test_no_response_failure_keeps_the_worst_case_reserved(beta: None, limit_store: FakeLimitStore,
                                                           monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise _no_response_error(kind)
    monkeypatch.setattr(svc, "analyze_match", fail)
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.run is None and outcome.error is not None
    assert len(limit_store.reserve_calls) == 1
    assert limit_store.settle_calls == []      # left at its worst case, never released to $0


def test_failure_with_a_response_is_settled(beta: None, limit_store: FakeLimitStore,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    from helper import APIErrorDetails, LLMError
    def fail(*args: object, **kwargs: object) -> None:
        error = LLMError("bad request")
        error.details = APIErrorDetails(status=400, error_type="invalid_request_error", message=None,
                                        request_id=None, retryable=False)
        raise error
    monkeypatch.setattr(svc, "analyze_match", fail)
    svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert limit_store.settle_calls == [(1, 0.0)]   # the API answered: nothing was billed
