# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 11 step 1: the invite-only beta (RESUMEAI_MODE=beta).

The claims checked here:
* A beta deployment gives every visitor the public demo, except a signed-in visitor whose
  provider-VERIFIED email is on RESUMEAI_BETA_EMAILS, who gets live mode.
* The service layer enforces this itself: a paid request or PDF parse with an anonymous,
  unverified or uninvited viewer is refused before any client is used, and the API key is
  never read for them.
* Demo and live deployments ignore sign-in completely.
* The invite list is never shown to visitors.

All sign-ins are simulated with AppTest's `user`; no real identity provider is contacted.
"""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import app_mode
import privacy_notice
import ui_service as svc
import usage_limits
from schemas import CoverLetterPreferences, GenerationPreferences
from tests.fake_limit_store import FakeLimitStore
from tests.pdf_fixtures import make_pdf
from tests.test_app import (  # noqa: F401 - `offline` is the autouse no-live-client guard
    APP_PATH,
    analysis_reply,
    install_client,
    keys_of,
    offline,
    titles,
)
from tests.test_helper import FAKE_KEY, MODEL

INVITED = "Invited.User@Example.com"
OTHER_INVITEE = "second.person@example.com"
RESUME = "Alex Rivera\nPython developer at Acme (fictional), 2020-2024.\nBuilt REST APIs with Django."
JOB = "Backend Engineer at Example Ltd (fictional). Requires Python, Django and REST APIs."
SETTINGS = svc.Settings(FAKE_KEY, MODEL)

INVITED_VIEWER = app_mode.Viewer("invited.user@example.com", email_verified=True)
UNVERIFIED_VIEWER = app_mode.Viewer("invited.user@example.com", email_verified=False)
STRANGER = app_mode.Viewer("someone.else@example.com", email_verified=True)


# Placeholders only: the ledger is the in-memory FakeLimitStore, so no database is contacted.
PLACEHOLDER_DATABASE_URL = "postgresql://placeholder.invalid/not-used"
PLACEHOLDER_HASH_KEY = "test-only-hash-key-0123456789abcdef"
PRIVACY_CONTACT = "privacy@example.com"   # fictional operator contact (published in the notice)


def user_hash(email: str) -> str:
    return usage_limits.pseudonymise(email, PLACEHOLDER_HASH_KEY.encode())


@pytest.fixture
def limit_store(monkeypatch: pytest.MonkeyPatch) -> FakeLimitStore:
    """One in-memory store for both the spending ledger and the consent log (one database)."""
    store = FakeLimitStore()
    monkeypatch.setattr(svc, "limit_store", lambda: store)
    monkeypatch.setattr(svc, "consent_store", lambda: store)
    return store


@pytest.fixture
def beta_no_consent(monkeypatch: pytest.MonkeyPatch, limit_store: FakeLimitStore) -> FakeLimitStore:
    """A configured beta in which nobody has agreed to the privacy notice yet (Phase 11 step 3)."""
    monkeypatch.setenv("RESUMEAI_MODE", "beta")
    monkeypatch.setenv("RESUMEAI_BETA_EMAILS", f"{INVITED}, {OTHER_INVITEE}")
    monkeypatch.setenv("RESUMEAI_DATABASE_URL", PLACEHOLDER_DATABASE_URL)
    monkeypatch.setenv("RESUMEAI_USER_HASH_KEY", PLACEHOLDER_HASH_KEY)
    monkeypatch.setenv("RESUMEAI_PRIVACY_CONTACT", PRIVACY_CONTACT)
    return limit_store


@pytest.fixture
def beta(beta_no_consent: FakeLimitStore) -> None:
    """A configured beta whose invitees have already agreed to the current privacy notice."""
    for email in (INVITED, OTHER_INVITEE):
        beta_no_consent.record_consent(user_hash(email), privacy_notice.NOTICE_VERSION)
    beta_no_consent.consent_calls.clear()


def beta_app(user: dict[str, Any] | None = None, *, auth: bool = True) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    if auth:   # names only; no real provider is contacted
        at.secrets["auth"] = {"redirect_uri": "http://localhost:8501/oauth2callback",
                              "cookie_secret": "test-only", "google": {"client_id": "test-only"}}
    at.user = user if user is not None else {"is_logged_in": False}
    return at.run()


def signed_in(email: str, verified: bool = True) -> dict[str, Any]:
    return {"is_logged_in": True, "provider": "google", "email": email, "email_verified": verified,
            "name": "Test User"}


# --- Configuration (pure) ------------------------------------------------------------
def test_beta_deployment_is_never_live_without_a_viewer(beta: None) -> None:
    config = app_mode.load_mode_config()
    assert config.deployment == "beta" and config.is_beta
    assert config.mode == "demo" and not config.is_live
    assert config.beta_emails == {"invited.user@example.com", "second.person@example.com"}


def test_invite_list_parsing_is_case_insensitive_and_drops_junk() -> None:
    emails = app_mode.parse_emails(" A@Example.com,b@example.com;; not-an-email\nc@x.io ")
    assert emails == {"a@example.com", "b@example.com", "c@x.io"}
    assert app_mode.parse_emails("") == frozenset()


@pytest.mark.parametrize("viewer, mode", [
    (INVITED_VIEWER, "live"),
    (app_mode.Viewer("INVITED.USER@EXAMPLE.COM ", True), "live"),
    (UNVERIFIED_VIEWER, "demo"),
    (STRANGER, "demo"),
    (app_mode.ANONYMOUS, "demo"),
])
def test_effective_mode_per_viewer(beta: None, viewer: app_mode.Viewer, mode: str) -> None:
    assert svc.mode_config(viewer).mode == mode


@pytest.mark.parametrize("deployment, expected", [("demo", "demo"), ("live", "live")])
def test_demo_and_live_deployments_ignore_sign_in(monkeypatch: pytest.MonkeyPatch, deployment: str,
                                                   expected: str) -> None:
    monkeypatch.setenv("RESUMEAI_MODE", deployment)
    monkeypatch.setenv("RESUMEAI_BETA_EMAILS", INVITED)
    for viewer in (INVITED_VIEWER, STRANGER, app_mode.ANONYMOUS):
        config = svc.mode_config(viewer)
        assert config.mode == expected and not config.invited and config.beta_emails == frozenset()


def test_empty_invite_list_is_a_problem_but_not_shown_to_visitors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESUMEAI_MODE", "beta")
    monkeypatch.delenv("RESUMEAI_BETA_EMAILS", raising=False)
    assert any("RESUMEAI_BETA_EMAILS" in p for p in app_mode.load_mode_config().problems)
    assert svc.mode_config(INVITED_VIEWER).problems == ()   # not invited -> plain demo


def test_invited_viewer_still_blocked_by_a_bad_budget(beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESUMEAI_SESSION_BUDGET_USD", "99")
    config = svc.mode_config(INVITED_VIEWER)
    assert config.mode == "live" and not config.is_live and config.problems


# --- Service layer refuses for everyone not invited ----------------------------------
@pytest.mark.parametrize("viewer", [app_mode.ANONYMOUS, UNVERIFIED_VIEWER, STRANGER])
def test_uninvited_config_status_never_reads_the_key(beta: None, monkeypatch: pytest.MonkeyPatch,
                                                     viewer: app_mode.Viewer) -> None:
    monkeypatch.setattr(svc, "load_settings", lambda: pytest.fail("settings loaded for an uninvited viewer"))
    settings, problems = svc.config_status(viewer)
    assert settings is None and app_mode.BETA_DEMO_REASON in problems


@pytest.mark.parametrize("viewer", [app_mode.ANONYMOUS, UNVERIFIED_VIEWER, STRANGER])
def test_uninvited_viewers_cannot_send_paid_requests(beta: None, monkeypatch: pytest.MonkeyPatch,
                                                     viewer: app_mode.Viewer) -> None:
    client = install_client(analysis_reply())
    monkeypatch.setattr(svc, "generation_blocker", lambda *a: None)
    monkeypatch.setattr(svc, "cover_letter_blocker", lambda *a: None)
    monkeypatch.setattr(svc, "_parse_pdf", lambda *a: pytest.fail("PDF parsed for an uninvited viewer"))
    analysis, generation = svc.load_demo_run(), svc.load_demo_generation()

    outcomes = [
        svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=viewer),
        svc.run_live_generation(RESUME, JOB, analysis, GenerationPreferences(), SETTINGS, viewer=viewer),
        svc.run_live_cover_letter(RESUME, JOB, analysis, generation, generation.sections, "x", "ats",
                                  CoverLetterPreferences(), SETTINGS, viewer=viewer),
    ]
    for outcome in outcomes:
        assert outcome.run is None and outcome.error and "switched off" in outcome.error.title
        assert outcome.usage == ()
    pdf = svc.extract_resume_pdf(make_pdf(["Alex Rivera, Python developer"]), "cv.pdf", viewer)
    assert pdf.result is None and pdf.error is not None
    client.messages.create.assert_not_called()


def test_forgetting_the_viewer_fails_safe(beta: None) -> None:
    client = install_client(analysis_reply())
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS)   # no viewer -> anonymous
    assert outcome.run is None and "switched off" in outcome.error.title
    client.messages.create.assert_not_called()


def test_invited_viewer_can_run_one_analysis(beta: None) -> None:
    client = install_client(analysis_reply())
    settings, problems = svc.config_status(INVITED_VIEWER)
    assert settings is not None and problems == []
    outcome = svc.run_live_analysis(RESUME, JOB, settings, viewer=INVITED_VIEWER)
    assert outcome.error is None and outcome.run is not None and not outcome.run.is_demo
    assert client.messages.create.call_count == 1


# --- UI --------------------------------------------------------------------------------
def test_anonymous_beta_visitor_gets_the_demo_and_a_sign_in_button(beta: None) -> None:
    client = install_client(analysis_reply())
    at = beta_app()
    assert not at.exception
    assert "Public demo mode" in titles(at.info)
    assert not at.button(key="beta_sign_in").disabled
    assert "resume_source" not in keys_of(at, "segmented_control") and not at.get("file_uploader")
    at.button(key="load_samples").click().run()
    assert at.button(key="analyze").disabled
    client.messages.create.assert_not_called()


def test_sign_in_disabled_when_auth_is_not_configured(beta: None) -> None:
    at = beta_app(auth=False)
    assert not at.exception and at.button(key="beta_sign_in").disabled


def test_invited_user_gets_live_mode(beta: None) -> None:
    client = install_client(analysis_reply())
    at = beta_app(signed_in(INVITED))
    assert not at.exception
    assert "Public demo mode" not in titles(at.info)
    assert "resume_source" in keys_of(at, "segmented_control")       # PDF upload offered
    assert not at.text_area(key="resume_text").disabled
    at.text_area(key="resume_text").input(RESUME)
    at.text_area(key="job_text").input(JOB)
    at.button(key="analyze").click().run()
    assert not at.exception
    assert client.messages.create.call_count == 1
    assert at.session_state["analysis_run"] is not None and not at.session_state["analysis_run"].is_demo


@pytest.mark.parametrize("user", [
    signed_in("someone.else@example.com"),
    signed_in(INVITED, verified=False),
    {**signed_in(INVITED), "email_verified": "true"},      # a string is not a verified flag
    {**signed_in(INVITED), "provider": "other"},           # only our provider counts
    {**signed_in(INVITED), "is_logged_in": "yes"},
], ids=["stranger", "unverified", "verified-as-string", "other-provider", "logged-in-as-string"])
def test_uninvited_or_unverified_user_gets_the_demo(beta: None, user: dict[str, Any]) -> None:
    client = install_client(analysis_reply())
    at = beta_app(user)
    assert not at.exception
    assert "Public demo mode" in titles(at.info)
    at.button(key="load_samples").click().run()
    assert at.button(key="analyze").disabled
    at.session_state["pending"] = True      # even a forced flag sends nothing
    at.run()
    client.messages.create.assert_not_called()


def test_invite_list_is_never_rendered(beta: None) -> None:
    for user in ({"is_logged_in": False}, signed_in("someone.else@example.com"), signed_in(INVITED)):
        at = beta_app(user)
        page = " ".join(str(e.proto) for e in at.main) + " ".join(str(e.proto) for e in at.sidebar)
        assert OTHER_INVITEE not in page.casefold()


def test_query_parameters_cannot_grant_beta_access(beta: None) -> None:
    client = install_client(analysis_reply())
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.user = {"is_logged_in": False}
    at.query_params["mode"] = "live"
    at.query_params["email"] = INVITED
    at.run()
    at.button(key="load_samples").click().run()
    assert at.button(key="analyze").disabled
    client.messages.create.assert_not_called()


def test_sign_out_returns_to_the_demo(beta: None) -> None:
    at = beta_app({**signed_in(INVITED)})
    assert "Public demo mode" not in titles(at.info)
    at.button(key="beta_sign_out").click().run()
    assert not at.exception
    assert "Public demo mode" in titles(at.info)
    assert at.button(key="analyze").disabled


def test_forced_upload_for_an_uninvited_user_parses_nothing(beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc, "_parse_pdf", lambda *a: pytest.fail("PDF parsed for an uninvited viewer"))
    stranger = app_mode.Viewer("someone.else@example.com", email_verified=True)
    outcome = svc.extract_resume_pdf(make_pdf(["Alex Rivera"]), "cv.pdf", stranger)
    assert outcome.result is None and outcome.error.title == "PDF upload not available"


def test_invited_user_pdf_upload_reaches_the_parser(beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real = svc._parse_pdf
    monkeypatch.setattr(svc, "_parse_pdf", lambda data, name, isolation: calls.append(name) or real(data, name, False))
    outcome = svc.extract_resume_pdf(make_pdf(["Alex Rivera, Python developer"]), "cv.pdf", INVITED_VIEWER)
    assert outcome.error is None and outcome.result is not None and calls == ["cv.pdf"]
