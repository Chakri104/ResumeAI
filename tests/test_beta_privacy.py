# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 11 step 3: the beta privacy notice, consent and data deletion.

The consent log is tests.fake_limit_store.FakeLimitStore (in memory); the real Postgres SQL is
tested in tests/test_usage_limits.py. All Anthropic clients are mocked and sign-ins simulated.

The claims checked here:
* RESUMEAI_PRIVACY_CONTACT is required for a beta (invited users blocked without it) and
  RESUMEAI_DATA_REGION is validated; neither matters for the demo or private live mode.
* The notice is versioned, escapes the two configured values, shows the configured limits and
  contains no email address other than the operator's contact.
* Without a stored consent for the current version, an invited viewer's paid requests and PDF
  parsing are refused before any request, reservation or usage; store errors fail closed.
* Consent can be recorded, withdrawn and given again; Delete my data removes the consent rows,
  unlinks the ledger rows, clears the session and signs out.
* The demo and private live mode never touch the consent store.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timezone
from typing import Any

import pytest

import app_mode
import privacy_notice
import ui_service as svc
import usage_limits
from schemas import CoverLetterPreferences, GenerationPreferences
from tests.fake_limit_store import FakeLimitStore
from tests.pdf_fixtures import make_pdf
from tests.test_app import analysis_reply, install_client, keys_of, offline, titles  # noqa: F401 - autouse guard
from tests.test_beta import (  # noqa: F401 - fixtures
    INVITED,
    INVITED_VIEWER,
    JOB,
    OTHER_INVITEE,
    PLACEHOLDER_HASH_KEY,
    PRIVACY_CONTACT,
    RESUME,
    SETTINGS,
    beta,
    beta_app,
    beta_no_consent,
    limit_store,
    signed_in,
    user_hash,
)
from tests.test_beta_limits import _fake_generation, _fake_letter, _generation, _letter

CREDENTIAL_MARKER = "do-not-leak-this-dsn"
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def _unescape(text: str) -> str:
    """The notice as a reader sees it: escapes removed, line wrapping collapsed."""
    return " ".join(text.replace("\\", "").split())


def _three_outcomes(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    _fake_generation(monkeypatch, 0.04)
    _fake_letter(monkeypatch, 0.02)
    return [svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER), _generation(), _letter()]


# --- Configuration -----------------------------------------------------------------------------
def test_beta_with_contact_has_no_problems(beta: None) -> None:
    config = app_mode.load_mode_config()
    assert config.problems == () and config.privacy_contact == PRIVACY_CONTACT
    assert config.data_region is None
    assert svc.mode_config(INVITED_VIEWER).is_live


@pytest.mark.parametrize("value", [None, "  ", "not-an-email", "a@b", "two@example.com, three@example.com",
                                   "x@example.com<script>", "[x](y)@example.com", "a" * 250 + "@example.com"])
def test_missing_or_invalid_contact_blocks_invited_viewers(beta: None, monkeypatch: pytest.MonkeyPatch,
                                                           value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("RESUMEAI_PRIVACY_CONTACT")
    else:
        monkeypatch.setenv("RESUMEAI_PRIVACY_CONTACT", value)
    config = svc.mode_config(INVITED_VIEWER)
    assert not config.is_live and config.privacy_contact is None
    assert any("RESUMEAI_PRIVACY_CONTACT" in p for p in config.problems)
    if value and value.strip():
        assert all(value not in p for p in config.problems)   # the bad value is never echoed
    client = install_client(analysis_reply())
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.run is None and outcome.error.title == "Live mode is misconfigured"
    client.messages.create.assert_not_called()
    assert svc.mode_config(app_mode.ANONYMOUS).problems == ()   # visitors see no server details


@pytest.mark.parametrize("region", ["AWS US East (Ohio)", "Azure East US 2", "eu-central-1, Frankfurt."])
def test_valid_data_region(beta: None, monkeypatch: pytest.MonkeyPatch, region: str) -> None:
    monkeypatch.setenv("RESUMEAI_DATA_REGION", region)
    config = app_mode.load_mode_config()
    assert config.data_region == region and config.problems == ()


@pytest.mark.parametrize("region", ["x" * 61, "Ohio [link](https://evil.example)", "US*East", "Ohio<br>",
                                    "Ohio\nEast"])
def test_invalid_data_region_is_a_beta_problem(beta: None, monkeypatch: pytest.MonkeyPatch, region: str) -> None:
    monkeypatch.setenv("RESUMEAI_DATA_REGION", region)
    config = svc.mode_config(INVITED_VIEWER)
    assert config.data_region is None and not config.is_live
    assert any("RESUMEAI_DATA_REGION" in p for p in config.problems)
    assert all(region not in p for p in config.problems)


@pytest.mark.parametrize("deployment", ["live", "demo"])
def test_privacy_settings_do_not_affect_demo_or_live(monkeypatch: pytest.MonkeyPatch, deployment: str) -> None:
    monkeypatch.setenv("RESUMEAI_MODE", deployment)
    monkeypatch.setenv("RESUMEAI_DATA_REGION", "bad*region")   # ignored outside a beta
    config = app_mode.load_mode_config()
    assert config.problems == () and config.privacy_contact is None and config.data_region is None
    assert config.is_live == (deployment == "live")


# --- Notice content ----------------------------------------------------------------------------
def test_notice_is_versioned_and_shows_contact_region_and_limits() -> None:
    text = privacy_notice.notice_markdown("privacy.owner@example.com", "AWS US East (Ohio)",
                                          daily_limit_usd=0.75, monthly_limit_usd=6.5)
    plain = _unescape(text)
    assert privacy_notice.NOTICE_VERSION == "2026-12-09" and "version 2026-12-09" in plain
    assert "privacy.owner@example.com" in plain and "AWS US East (Ohio)" in plain
    assert "$0.75 per user per day" in plain and "$6.50 per month" in plain
    assert "\\$0.75" in text   # escaped so Streamlit does not start LaTeX
    for fact in ("free, non-commercial test", "Anthropic PBC (USA)", "within 30 days", "up to 2 years",
                 "not used to train models", "Neon", "Snowflake Inc.", "about 3 months",
                 "UK GDPR Art. 6(1)(a)", "India DPDP Act 2023 s.6", "Art. 6(1)(f)", "ico.org.uk",
                 "Data Protection Board of India", "under 18", "Delete my data", "special-category",
                 "never written to a database or log", "keyed-hash pseudonym"):
        assert fact in plain, fact


def test_notice_fallbacks_without_region_or_contact() -> None:
    plain = _unescape(privacy_notice.notice_markdown(None, None))
    assert privacy_notice.REGION_FALLBACK in plain and "not configured" in plain
    assert "$1.00" in plain and "$8.00" in plain   # defaults


def test_notice_escapes_configured_values() -> None:
    text = privacy_notice.notice_markdown("first_last@example.com", "US-East (Ohio).")
    assert "first\\_last@example\\.com" in text and "US\\-East \\(Ohio\\)\\." in text
    for sample in ("[x](javascript:alert(1))", "**bold** :red[x] $x$ <b>", "a_b-c.d!"):
        assert privacy_notice._escape(sample) == svc.escape_markdown(sample)


def test_notice_contains_no_email_other_than_the_contact() -> None:
    plain = _unescape(privacy_notice.notice_markdown(PRIVACY_CONTACT, "AWS US East (Ohio)"))
    assert set(EMAIL_RE.findall(plain)) == {PRIVACY_CONTACT}
    assert set(EMAIL_RE.findall(_unescape(privacy_notice.notice_markdown(None, None)))) == set()


def test_service_notice_uses_the_configured_values(beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESUMEAI_DATA_REGION", "AWS US East (Ohio)")
    monkeypatch.setenv("RESUMEAI_USER_DAILY_LIMIT_USD", "0.50")
    plain = _unescape(svc.privacy_notice_markdown(svc.mode_config(app_mode.ANONYMOUS)))
    assert PRIVACY_CONTACT in plain and "AWS US East (Ohio)" in plain and "$0.50" in plain
    assert INVITED.casefold() not in plain.casefold() and OTHER_INVITEE not in plain


# --- Fake store keeps the same rules --------------------------------------------------------------
def test_fake_store_consent_lifecycle_and_deletion() -> None:
    store, user, other = FakeLimitStore(), user_hash(INVITED), user_hash(OTHER_INVITEE)
    v = privacy_notice.NOTICE_VERSION
    assert not store.has_consent(user, v)
    store.record_consent(user, v)
    store.record_consent(user, v)                     # idempotent
    assert store.has_consent(user, v) and not store.has_consent(user, "old") and len(store.consents) == 1
    store.withdraw_consent(user)
    assert not store.has_consent(user, v)
    store.record_consent(user, v)
    store.record_consent(other, v)
    limits = usage_limits.Limits(1.0, 8.0)
    store.reserve(user, 0.5, limits)
    store.reserve(other, 0.25, limits)
    store.delete_user_data(user)
    assert all(c["user_hash"] != user for c in store.consents) and store.has_consent(other, v)
    assert [r["user_hash"] for r in store.rows.values()] == [usage_limits.ANONYMISED_HASH, other]
    with pytest.raises(ValueError):
        store.record_consent(usage_limits.ANONYMISED_HASH, v)


def test_fake_store_purges_on_reserve() -> None:
    store, limits = FakeLimitStore(), usage_limits.Limits(1.0, 8.0)
    store.reserve(user_hash(INVITED), 0.1, limits, datetime(2026, 9, 30, 23, 0, tzinfo=timezone.utc))
    store.reserve(user_hash(INVITED), 0.1, limits, datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc))
    store.reserve(user_hash(INVITED), 0.1, limits, datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc))
    assert sorted(r["day"] for r in store.rows.values()) == [date(2026, 10, 1), date(2026, 12, 8)]


# --- Service layer: no consent, no processing ------------------------------------------------------
def test_no_consent_refuses_every_paid_request_before_reserving(beta_no_consent: FakeLimitStore,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    client = install_client(analysis_reply())
    for outcome in _three_outcomes(monkeypatch):
        assert outcome.run is None and outcome.usage == ()
        assert outcome.error.title == "Consent needed" and "Nothing was sent" in outcome.error.message
    client.messages.create.assert_not_called()
    assert beta_no_consent.reserve_calls == [] and beta_no_consent.rows == {}


def test_no_consent_refuses_pdf_parsing(beta_no_consent: FakeLimitStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc, "_parse_pdf", lambda *a: pytest.fail("PDF parsed without consent"))
    outcome = svc.extract_resume_pdf(make_pdf(["Alex Rivera, Python developer"]), "cv.pdf", INVITED_VIEWER)
    assert outcome.result is None and outcome.error.title == "Consent needed"


def test_consent_for_an_old_notice_version_does_not_count(beta_no_consent: FakeLimitStore) -> None:
    beta_no_consent.record_consent(user_hash(INVITED), "2000-01-01")
    assert svc.consent_blocker(INVITED_VIEWER).title == "Consent needed"


@pytest.mark.parametrize("failure", [usage_limits.StoreUnavailable(), RuntimeError(CREDENTIAL_MARKER)])
def test_consent_store_errors_fail_closed(beta: None, limit_store: FakeLimitStore, monkeypatch: pytest.MonkeyPatch,
                                          caplog: pytest.LogCaptureFixture, failure: Exception) -> None:
    limit_store.fail_consent = failure
    monkeypatch.setattr(svc, "_parse_pdf", lambda *a: pytest.fail("PDF parsed without a consent check"))
    client = install_client(analysis_reply())
    with caplog.at_level(logging.DEBUG):
        outcomes = _three_outcomes(monkeypatch)
        pdf = svc.extract_resume_pdf(make_pdf(["Alex Rivera"]), "cv.pdf", INVITED_VIEWER)
        changes = [svc.record_consent(INVITED_VIEWER), svc.withdraw_consent(INVITED_VIEWER),
                   svc.delete_my_data(INVITED_VIEWER)]
    for outcome in outcomes:
        assert outcome.run is None and outcome.usage == () and outcome.error.title == "Privacy checks unavailable"
    assert pdf.result is None and pdf.error.title == "Privacy checks unavailable"
    assert all(c is not None and c.title == "Privacy checks unavailable" for c in changes)
    client.messages.create.assert_not_called()
    assert limit_store.reserve_calls == []
    log = caplog.text.casefold()
    for secret in (CREDENTIAL_MARKER, INVITED.casefold(), user_hash(INVITED), PLACEHOLDER_HASH_KEY):
        assert secret not in log
    assert all(CREDENTIAL_MARKER not in (c.message if c else "") for c in changes)


def test_consent_store_factory_error_fails_closed(beta: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc, "consent_store", lambda: (_ for _ in ()).throw(OSError(CREDENTIAL_MARKER)))
    client = install_client(analysis_reply())
    outcome = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert outcome.error.title == "Privacy checks unavailable" and CREDENTIAL_MARKER not in outcome.error.message
    client.messages.create.assert_not_called()


def test_record_withdraw_and_consent_again(beta_no_consent: FakeLimitStore) -> None:
    client = install_client(analysis_reply(), analysis_reply())
    assert svc.record_consent(INVITED_VIEWER) is None
    assert svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER).error is None
    assert svc.withdraw_consent(INVITED_VIEWER) is None
    blocked = svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER)
    assert blocked.error.title == "Consent needed" and blocked.usage == ()
    assert client.messages.create.call_count == 1 and len(beta_no_consent.reserve_calls) == 1
    assert svc.record_consent(INVITED_VIEWER) is None
    assert svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER).error is None
    assert client.messages.create.call_count == 2
    # The store holds pseudonyms only.
    assert {c["user_hash"] for c in beta_no_consent.consents} == {user_hash(INVITED)}


def test_delete_my_data_removes_consent_and_unlinks_ledger_rows(beta: None, limit_store: FakeLimitStore) -> None:
    install_client(analysis_reply())
    assert svc.run_live_analysis(RESUME, JOB, SETTINGS, viewer=INVITED_VIEWER).error is None
    assert svc.delete_my_data(INVITED_VIEWER) is None
    assert all(c["user_hash"] != user_hash(INVITED) for c in limit_store.consents)
    assert [r["user_hash"] for r in limit_store.rows.values()] == [usage_limits.ANONYMISED_HASH]
    assert svc.consent_blocker(INVITED_VIEWER).title == "Consent needed"
    # The other invitee keeps their consent.
    assert svc.consent_blocker(app_mode.Viewer(OTHER_INVITEE, True)) is None


@pytest.mark.parametrize("viewer", [app_mode.ANONYMOUS, app_mode.Viewer(INVITED, False),
                                    app_mode.Viewer("someone.else@example.com", True)])
def test_uninvited_viewers_never_touch_the_consent_store(beta: None, monkeypatch: pytest.MonkeyPatch,
                                                         viewer: app_mode.Viewer) -> None:
    monkeypatch.setattr(svc, "consent_store", lambda: pytest.fail("consent store used for an uninvited viewer"))
    assert svc.consent_blocker(viewer) is None   # refused elsewhere (live_blocker)
    for change in (svc.record_consent, svc.withdraw_consent, svc.delete_my_data):
        assert change(viewer).title == "Not available"


@pytest.mark.parametrize("deployment", ["live", "demo"])
def test_private_live_and_demo_never_touch_the_consent_store(monkeypatch: pytest.MonkeyPatch,
                                                             deployment: str) -> None:
    monkeypatch.setenv("RESUMEAI_MODE", deployment)
    monkeypatch.setattr(svc, "consent_store", lambda: pytest.fail("consent store used outside the beta"))
    monkeypatch.setattr(svc, "limit_store", lambda: pytest.fail("ledger used outside the beta"))
    client = install_client(analysis_reply())
    outcomes = _three_outcomes(monkeypatch)
    assert svc.consent_blocker(INVITED_VIEWER) is None
    if deployment == "live":
        assert all(o.error is None for o in outcomes) and client.messages.create.call_count == 1
    else:
        assert all(o.run is None for o in outcomes)
        client.messages.create.assert_not_called()


# --- UI ------------------------------------------------------------------------------------------------
def _page(at: Any) -> str:
    return " ".join(str(e.proto) for e in at.main) + " ".join(str(e.proto) for e in at.sidebar)


def _expander_labels(at: Any) -> list[str]:
    return [e.label for e in at.expander]


def test_consent_panel_blocks_paid_controls_until_agreed(beta_no_consent: FakeLimitStore) -> None:
    client = install_client(analysis_reply())
    at = beta_app(signed_in(INVITED))
    assert not at.exception
    assert "Read the privacy notice" in _expander_labels(at)
    assert at.button(key="analyze").disabled and at.button(key="beta_consent_agree").disabled
    source = next(e for e in at.get("segmented_control") if e.key == "resume_source")
    assert source.disabled                                   # no PDF upload before consent
    at.text_area(key="resume_text").input(RESUME)
    at.text_area(key="job_text").input(JOB)
    at.run()
    assert at.button(key="analyze").disabled
    at.session_state["pending"] = True        # even a forced flag sends nothing without consent
    at.run()
    client.messages.create.assert_not_called()
    assert beta_no_consent.reserve_calls == []

    at.checkbox(key="beta_consent_check").check().run()
    assert not at.button(key="beta_consent_agree").disabled
    at.button(key="beta_consent_agree").click().run()
    assert not at.exception
    assert beta_no_consent.has_consent(user_hash(INVITED), privacy_notice.NOTICE_VERSION)
    assert "beta_consent_agree" not in keys_of(at, "button")       # the panel is gone
    assert at.session_state["beta_consent"]["version"] == privacy_notice.NOTICE_VERSION
    at.text_area(key="resume_text").input(RESUME + " ")
    at.button(key="analyze").click().run()
    assert not at.exception and client.messages.create.call_count == 1


def test_consent_is_checked_once_per_session(beta: None, limit_store: FakeLimitStore) -> None:
    at = beta_app(signed_in(INVITED))
    assert "beta_consent_agree" not in keys_of(at, "button")
    at.button(key="load_samples").click().run()
    at.run()
    assert limit_store.consent_calls == ["has_consent"]


def test_store_unavailable_shows_privacy_checks_unavailable(beta: None, limit_store: FakeLimitStore) -> None:
    limit_store.fail_consent = usage_limits.StoreUnavailable()
    client = install_client(analysis_reply())
    at = beta_app(signed_in(INVITED))
    assert not at.exception
    assert "Privacy checks unavailable" in titles(at.error)
    at.button(key="load_samples").click().run()
    assert at.button(key="analyze").disabled
    limit_store.fail_consent = None
    at.button(key="beta_consent_retry").click().run()
    assert "beta_consent_retry" not in keys_of(at, "button") and not at.button(key="analyze").disabled
    client.messages.create.assert_not_called()


@pytest.mark.parametrize("user", [None, signed_in("someone.else@example.com")], ids=["anonymous", "stranger"])
def test_no_consent_panel_for_visitors_but_the_notice_is_reachable(beta_no_consent: FakeLimitStore,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    user: dict[str, Any] | None) -> None:
    monkeypatch.setattr(svc, "consent_store", lambda: pytest.fail("consent store used for a visitor"))
    at = beta_app(user)
    assert not at.exception
    assert "beta_consent_agree" not in keys_of(at, "button")
    assert "Privacy notice" in _expander_labels(at) and PRIVACY_CONTACT.replace(".", "\\\\.") in _page(at)


@pytest.mark.parametrize("deployment", ["demo", "live"])
def test_demo_and_live_ui_have_no_beta_privacy_elements(monkeypatch: pytest.MonkeyPatch, deployment: str) -> None:
    from streamlit.testing.v1 import AppTest
    from tests.test_app import APP_PATH

    monkeypatch.setenv("RESUMEAI_MODE", deployment)
    monkeypatch.setattr(svc, "consent_store", lambda: pytest.fail("consent store used outside the beta"))
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert "Privacy notice" not in _expander_labels(at) and "Read the privacy notice" not in _expander_labels(at)
    assert "beta_consent_agree" not in keys_of(at, "button") and "rai-consent" not in _page(at)


def test_withdraw_blocks_and_consent_again_reenables(beta: None, limit_store: FakeLimitStore) -> None:
    at = beta_app(signed_in(INVITED))
    at.button(key="load_samples").click().run()
    assert not at.button(key="analyze").disabled
    at.button(key="beta_withdraw_consent").click().run()
    assert not at.exception
    assert not limit_store.has_consent(user_hash(INVITED), privacy_notice.NOTICE_VERSION)
    assert at.button(key="analyze").disabled and "beta_consent_agree" in keys_of(at, "button")
    assert at.button(key="beta_withdraw_consent").disabled
    at.checkbox(key="beta_consent_check").check().run()
    at.button(key="beta_consent_agree").click().run()
    assert not at.button(key="analyze").disabled


def test_consent_withdrawn_elsewhere_brings_the_consent_panel_back(beta: None,
                                                                   limit_store: FakeLimitStore) -> None:
    """This tab cached "granted"; consent was withdrawn in another tab. The refused run must not leave
    the user stuck without a way to agree again."""
    client = install_client(analysis_reply())
    at = beta_app(signed_in(INVITED))
    at.button(key="load_samples").click().run()
    assert "beta_consent_agree" not in keys_of(at, "button")
    limit_store.withdraw_consent(user_hash(INVITED))      # the other tab
    at.button(key="analyze").click().run()
    assert not at.exception
    client.messages.create.assert_not_called()
    assert "beta_consent_agree" in keys_of(at, "button")


def test_delete_my_data_clears_the_session_and_signs_out(beta: None, limit_store: FakeLimitStore) -> None:
    install_client(analysis_reply())
    at = beta_app(signed_in(INVITED))
    at.text_area(key="resume_text").input(RESUME)
    at.text_area(key="job_text").input(JOB)
    at.button(key="analyze").click().run()
    assert at.session_state["analysis_run"] is not None and len(limit_store.rows) == 1
    usage_before = list(at.session_state["session_usage"])
    assert at.button(key="beta_delete_data").disabled              # needs the confirmation first
    at.checkbox(key="beta_delete_confirm").check().run()
    at.button(key="beta_delete_data").click().run()
    assert not at.exception
    assert all(c["user_hash"] != user_hash(INVITED) for c in limit_store.consents)
    assert [r["user_hash"] for r in limit_store.rows.values()] == [usage_limits.ANONYMISED_HASH]
    assert at.session_state["resume_text"] == "" and at.session_state["job_text"] == ""
    assert at.session_state["analysis_run"] is None and at.session_state["generation_run"] is None
    assert list(at.session_state["session_usage"]) == usage_before   # usage totals are kept
    assert "Public demo mode" in titles(at.info)                     # signed out
    assert RESUME.splitlines()[1] not in _page(at)


def test_failed_delete_shows_the_error_and_changes_nothing(beta: None, limit_store: FakeLimitStore) -> None:
    at = beta_app(signed_in(INVITED))
    at.text_area(key="resume_text").input(RESUME).run()
    limit_store.fail_consent = usage_limits.StoreUnavailable()
    at.checkbox(key="beta_delete_confirm").check().run()
    at.button(key="beta_delete_data").click().run()
    assert not at.exception
    assert "Privacy checks unavailable" in titles(at.error)
    assert at.session_state["resume_text"] == RESUME
    assert "Public demo mode" not in titles(at.info)                 # still signed in
    assert limit_store._open(user_hash(INVITED), privacy_notice.NOTICE_VERSION)   # nothing removed


def test_sign_out_clears_session_content(beta: None) -> None:
    install_client(analysis_reply())
    at = beta_app(signed_in(INVITED))
    at.text_area(key="resume_text").input(RESUME)
    at.text_area(key="job_text").input(JOB)
    at.button(key="analyze").click().run()
    assert at.session_state["analysis_run"] is not None
    at.button(key="beta_sign_out").click().run()
    assert not at.exception
    assert at.session_state["resume_text"] == "" and at.session_state["analysis_run"] is None
    assert "Public demo mode" in titles(at.info)


def test_consent_panel_never_renders_the_viewer_hash_or_invite_list(beta_no_consent: FakeLimitStore) -> None:
    at = beta_app(signed_in(INVITED))
    page = _page(at).casefold()
    assert user_hash(INVITED) not in page and OTHER_INVITEE not in page
