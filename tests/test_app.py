# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 5 UI tests: drive app.py with Streamlit's AppTest and a mocked backend.

How these tests stay offline
----------------------------
* helper.load_dotenv is disabled, so the real .env (and its key) is never read.
* Fake settings come from environment variables set per test.
* helper._client is a MagicMock, so llm_json() never builds a real client.
* anthropic.Anthropic is replaced by a guard that records any attempt to create a real
  client; an autouse fixture fails the test if that ever happens.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import anthropic
import pytest
from streamlit.testing.v1 import AppTest

import helper
from helper import EXAMPLES_DIR, load_example
from matcher import MAX_RESUME_CHARS
import ui_service
from document_parser import ParserLimits
from tests.pdf_fixtures import RESUME_PAGE_1, RESUME_PAGE_3, encrypted_pdf, make_pdf
from tests.test_helper import FAKE_KEY, MODEL, REQUEST, make_message, status_error

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
REAL_ANTHROPIC = anthropic.Anthropic  # captured before any test patches it
RESUME = load_example("sample_resume.txt")
JOB = load_example("sample_job.txt")
SAMPLE = json.loads((EXAMPLES_DIR / "sample_analysis.json").read_text(encoding="utf-8"))
LIVE_CLIENT_ATTEMPTS: list[str] = []


class _NoLiveClient:
    """Stands in for anthropic.Anthropic during tests: creating it is a test failure."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        LIVE_CLIENT_ATTEMPTS.append("anthropic.Anthropic()")
        raise AssertionError("A live Anthropic client was created during a test.")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> Any:
    LIVE_CLIENT_ATTEMPTS.clear()
    monkeypatch.setattr(helper, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_MODEL", MODEL)
    monkeypatch.setattr(anthropic, "Anthropic", _NoLiveClient)
    helper.reset_client()
    helper.usage_tracker.reset()
    yield
    helper.reset_client()
    assert LIVE_CLIENT_ATTEMPTS == [], "a test tried to reach the live API"
    assert helper.usage_tracker.request_count == 0, "the app must not use the global tracker"


def install_client(*responses: Any) -> MagicMock:
    """Make every backend call in this test use a fake client returning `responses`."""
    client = MagicMock(spec=REAL_ANTHROPIC)
    client.messages.create.side_effect = list(responses)
    helper._client = client
    return client


def analysis_reply(data: dict[str, Any] | None = None, **usage: int) -> anthropic.types.Message:
    return make_message(json.dumps(data or SAMPLE), input_tokens=usage.get("input_tokens", 5_257),
                        output_tokens=usage.get("output_tokens", 2_455))


def new_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def titles(elements: Any) -> list[str]:
    return [element.proto.title for element in elements]


def run_sample_analysis(at: AppTest) -> AppTest:
    at.button(key="load_samples").click().run()
    return at.button(key="analyze").click().run()


# --- Initial page ---------------------------------------------------------------
def test_initial_page_renders() -> None:
    at = new_app()
    assert not at.exception
    assert at.title[0].value == "ResumeAI"
    assert at.text_area(key="resume_text").value == ""
    assert at.text_area(key="job_text").value == ""
    assert not at.button(key="analyze").disabled
    assert any("sent to Anthropic" in c.value for c in at.caption)
    assert any(m.value == "**No analysis yet**" for m in at.markdown)
    assert not at.tabs  # no results dashboard yet


def test_load_sample_documents() -> None:
    at = new_app()
    at.button(key="load_samples").click().run()
    assert at.text_area(key="resume_text").value == RESUME
    assert at.text_area(key="job_text").value == JOB
    assert any(c.value.startswith(f"{len(RESUME):,} / {MAX_RESUME_CHARS:,} characters") for c in at.caption)


def test_clear_inputs() -> None:
    at = new_app()
    at.button(key="load_samples").click().run()
    at.button(key="clear_inputs").click().run()
    assert at.text_area(key="resume_text").value == "" and at.text_area(key="job_text").value == ""


# --- Offline demo --------------------------------------------------------------------
def test_offline_demo_works_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    at = new_app()
    assert at.button(key="analyze").disabled  # live analysis is unavailable

    at.button(key="show_demo").click().run()
    assert not at.exception
    assert metric(at, "Job-fit estimate") == "79 / 100"
    assert "Offline demo" in titles(at.info)          # clearly labelled
    assert "No API usage" in titles(at.info)          # usage tab: nothing billed
    assert metric(at, "Estimated cost") == "$0.0000"  # sidebar session cost unchanged
    assert at.session_state["session_usage"] == []
    assert at.session_state["analysis_run"].is_demo
    assert len(at.tabs) == 6 + 5 + 4  # analysis + tailored resume (Phase 7) + cover letter (Phase 8)


def test_demo_inputs_can_still_be_analysed_live() -> None:
    client = install_client(analysis_reply())
    at = new_app()
    at.button(key="show_demo").click().run()
    assert not at.button(key="analyze").disabled  # a demo is not a live result
    at.button(key="analyze").click().run()
    assert client.messages.create.call_count == 1
    assert not at.session_state["analysis_run"].is_demo


# --- Configuration -----------------------------------------------------------------
@pytest.mark.parametrize("missing", ["ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"])
def test_missing_configuration_disables_live_analysis(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    monkeypatch.delenv(missing)
    at = new_app()
    assert not at.exception
    assert at.button(key="analyze").disabled
    assert any("Live analysis is unavailable" in c.value for c in at.caption)
    # Displayed text = markdown with its escaping backslashes removed.
    sidebar_text = " ".join(m.value for m in at.sidebar.markdown).replace("\\", "")
    assert f"{missing} is not set." in sidebar_text and FAKE_KEY not in sidebar_text


def test_api_key_is_never_rendered() -> None:
    install_client(analysis_reply())
    at = run_sample_analysis(new_app())
    rendered = " ".join(
        str(getattr(e, "value", "")) for e in (*at.markdown, *at.caption, *at.metric, *at.info, *at.warning)
    )
    assert FAKE_KEY not in rendered


# --- Input validation ------------------------------------------------------------
@pytest.mark.parametrize(
    ("resume", "job", "message"),
    [
        ("", JOB, "resume is empty"),
        (RESUME, "", "job description is empty"),
        ("   \n  ", JOB, "resume is empty"),
        ("Too short.", JOB, "too short"),
        # Phase 6: the editor accepts more than the analysis limit, so over-long text is
        # explained by the backend validation instead of being silently refused or cut.
        ("x" * (MAX_RESUME_CHARS + 1), JOB, "too long"),
    ],
)
def test_invalid_input_shows_message_without_api_request(resume: str, job: str, message: str) -> None:
    client = install_client()
    at = new_app()
    at.text_area(key="resume_text").set_value(resume)
    at.text_area(key="job_text").set_value(job)
    at.button(key="analyze").click().run()
    assert not at.exception
    assert "Check your input" in titles(at.warning)
    assert any(message in w.value for w in at.warning)
    client.messages.create.assert_not_called()
    assert at.session_state["pending"] is False


# --- Successful analysis, persistence, staleness, duplicates ------------------------
def test_successful_analysis() -> None:
    client = install_client(analysis_reply())
    at = run_sample_analysis(new_app())
    assert not at.exception
    assert client.messages.create.call_count == 1
    assert metric(at, "Job-fit estimate") == "79 / 100"
    assert metric(at, "Matched qualifications") == "6"
    assert metric(at, "Missing qualifications") == "4"
    assert metric(at, "Suggested rewrites") == "2"
    assert metric(at, "Model") == MODEL
    assert metric(at, "Input tokens") == "5,257"
    assert metric(at, "Estimated cost") == "$0.0351"  # this analysis (main area)
    assert any("not an official ATS score" in c.value for c in at.caption)
    assert "All quotes found" in titles(at.success)
    assert "Offline demo" not in titles(at.info)
    assert [p.value for p in at.progress][:4] == [92, 80, 45, 65]


def test_results_persist_across_reruns() -> None:
    client = install_client(analysis_reply())
    at = run_sample_analysis(new_app())
    at.run()
    at.run()
    assert metric(at, "Job-fit estimate") == "79 / 100"
    assert client.messages.create.call_count == 1  # reruns never repeat the request


def test_stale_results_are_marked() -> None:
    install_client(analysis_reply())
    at = run_sample_analysis(new_app())
    assert "Results are out of date" not in titles(at.warning)
    at.text_area(key="resume_text").set_value(RESUME + "\nAdded a new fictional line.").run()
    assert "Results are out of date" in titles(at.warning)
    assert metric(at, "Job-fit estimate") == "79 / 100"  # old results stay visible
    assert not at.button(key="analyze").disabled          # and can be refreshed


def test_text_typed_right_before_clicking_analyse_is_used() -> None:
    """Regression (found in Phase 6): the browser can send new text together with the
    click. Streamlit drops browser values for widgets drawn disabled in that run, so the
    callback re-assigns the text; otherwise the edit would be lost."""
    client = install_client(analysis_reply())
    at = new_app()
    at.text_area(key="resume_text").set_value(RESUME)
    at.text_area(key="job_text").set_value(JOB)
    at.button(key="analyze").click().run()  # values and click in the same run
    assert client.messages.create.call_count == 1
    assert at.text_area(key="resume_text").value == RESUME
    assert at.text_area(key="job_text").value == JOB
    assert at.session_state["analysis_run"].fingerprint == ui_service.fingerprint(RESUME, JOB)


def test_identical_documents_are_not_reanalysed() -> None:
    client = install_client(analysis_reply())
    at = run_sample_analysis(new_app())
    assert at.button(key="analyze").disabled
    assert any("already been analysed" in c.value for c in at.caption)
    assert client.messages.create.call_count == 1


def test_pending_request_runs_exactly_once_and_disables_controls() -> None:
    client = install_client(analysis_reply())
    at = new_app()
    at.button(key="load_samples").click().run()
    at.session_state["pending"] = True  # as set by the Analyse callback
    at.run()
    assert client.messages.create.call_count == 1
    assert at.session_state["pending"] is False
    at.run()
    assert client.messages.create.call_count == 1


# --- API errors -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("sdk_error", "title"),
    [
        (status_error(anthropic.AuthenticationError, 401), "Authentication failed"),
        (status_error(anthropic.RateLimitError, 429), "Rate limit reached"),
        (anthropic.APIConnectionError(request=REQUEST), "Network problem"),
        (anthropic.APITimeoutError(request=REQUEST), "Network problem"),
    ],
)
def test_api_errors_are_shown_safely(sdk_error: Exception, title: str) -> None:
    install_client(sdk_error)
    at = run_sample_analysis(new_app())
    assert not at.exception
    assert title in titles(at.error) + titles(at.warning)
    assert at.session_state["pending"] is False
    assert at.session_state["analysis_run"] is None
    assert at.text_area(key="resume_text").value == RESUME  # inputs kept
    assert at.session_state["session_usage"] == []          # nothing was billed


def test_unexpected_error_hides_details() -> None:
    install_client(RuntimeError("SECRET-DETAIL from inside the backend"))
    at = run_sample_analysis(new_app())
    assert not at.exception
    assert "Unexpected error" in titles(at.error)
    assert all("SECRET-DETAIL" not in e.value for e in at.error)


def test_failed_billed_response_still_counts_toward_session_cost() -> None:
    install_client(make_message('{"summary": "cut', stop_reason="max_tokens",
                                input_tokens=5_000, output_tokens=8_000))
    at = run_sample_analysis(new_app())
    assert "Analysis was cut off" in titles(at.error)
    assert any("still used" in e.value for e in at.error)
    assert len(at.session_state["session_usage"]) == 1
    assert metric(at, "Estimated cost") == "$0.0900"  # 5,000 x $2/M + 8,000 x $10/M


def test_validation_retry_usage_is_attributed_to_the_analysis() -> None:
    broken = copy.deepcopy(SAMPLE)
    broken["summary"] = ""
    client = install_client(analysis_reply(broken), analysis_reply())
    at = run_sample_analysis(new_app())
    assert client.messages.create.call_count == 2
    assert metric(at, "API requests") == "2"
    assert len(at.session_state["analysis_run"].usage) == 2
    assert len(at.session_state["session_usage"]) == 2


# --- Evidence -----------------------------------------------------------------------
def test_evidence_errors_are_prominent() -> None:
    fabricated = copy.deepcopy(SAMPLE)
    fabricated["matched_skills"][0]["resume_evidence"] = "Ten years of Kubernetes leadership."
    fabricated["suggested_rewrites"][0]["improved"] = "Wrote 250 pytest tests, cutting bugs by 40%."
    install_client(analysis_reply(fabricated))
    at = run_sample_analysis(new_app())
    assert "Analysis not fully verified" in titles(at.error)
    assert "1 unverified claim(s)" in titles(at.error)
    assert "1 warning(s) to review" in titles(at.warning)
    assert "All quotes found" not in titles(at.success)
    assert any("quote checks confirm" in c.value.lower() for c in at.caption)


# --- Per-session usage and isolation ---------------------------------------------------
def test_usage_is_isolated_between_sessions() -> None:
    install_client(analysis_reply(), analysis_reply())
    first = run_sample_analysis(new_app())
    second = new_app()
    assert len(first.session_state["session_usage"]) == 1
    assert second.session_state["session_usage"] == []
    assert second.session_state["analysis_run"] is None
    assert second.text_area(key="resume_text").value == ""
    assert metric(second, "Estimated cost") == "$0.0000"


def test_session_cost_accumulates_across_analyses() -> None:
    install_client(analysis_reply(), analysis_reply())
    at = run_sample_analysis(new_app())
    at.text_area(key="resume_text").set_value(RESUME + "\nA second fictional version.").run()
    at.button(key="analyze").click().run()
    assert len(at.session_state["session_usage"]) == 2
    assert any("2 request(s)" in c.value for c in at.caption)


# --- Reset ----------------------------------------------------------------------------
def test_reset_session_clears_private_data_but_keeps_usage() -> None:
    install_client(analysis_reply())
    at = run_sample_analysis(new_app())
    at.button(key="reset_session").click().run()
    assert not at.exception
    assert at.text_area(key="resume_text").value == ""
    assert at.text_area(key="job_text").value == ""
    assert at.session_state["analysis_run"] is None
    assert not at.tabs
    assert len(at.session_state["session_usage"]) == 1  # money already spent stays visible
    assert any("Session reset" in i.value for i in at.info)


# --- No live requests ---------------------------------------------------------------
def test_guard_blocks_live_client_creation() -> None:
    with pytest.raises(AssertionError):
        anthropic.Anthropic(api_key=FAKE_KEY)
    LIVE_CLIENT_ATTEMPTS.clear()  # this test triggered the guard on purpose


# --- PDF upload (Phase 6) -----------------------------------------------------------
PDF_A = make_pdf([RESUME_PAGE_1])
PDF_B = make_pdf([RESUME_PAGE_3])


def upload(at: AppTest, data: bytes | None, name: str = "resume.pdf") -> AppTest:
    """Switch to PDF input (if needed) and upload `data`; None removes the file."""
    if at.session_state["resume_source"] != "Upload PDF":
        at.segmented_control(key="resume_source").set_value("Upload PDF").run()
    value = None if data is None else (name, data, "application/pdf")
    return at.file_uploader[0].set_value(value).run()


@pytest.fixture
def parse_counter(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count real PDF parses performed by the app (through ui_service)."""
    calls: list[int] = []
    real = ui_service._parse_pdf   # Phase 10: the single parse entry point (worker or in-process)

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(ui_service, "_parse_pdf", counting)
    return calls


def test_upload_mode_shows_uploader_and_local_processing_notice() -> None:
    at = new_app()
    assert not at.file_uploader  # paste mode by default
    at.segmented_control(key="resume_source").set_value("Upload PDF").run()
    assert len(at.file_uploader) == 1
    assert any("read locally" in c.value for c in at.caption)


def test_upload_extracts_text_locally_without_api_request() -> None:
    client = install_client()
    at = upload(new_app(), PDF_A, "Alex resume.pdf")
    assert not at.exception
    assert at.text_area(key="resume_text").value == RESUME_PAGE_1
    doc = at.session_state["resume_doc"]
    assert (doc.filename, doc.page_count, doc.size_bytes) == ("Alex resume.pdf", 1, len(PDF_A))
    assert any("1 page(s)" in c.value and "characters extracted" in c.value for c in at.caption)
    assert any("Alex resume\\.pdf" in m.value for m in at.markdown)  # escaped file name
    assert any("Text extracted" in m.value for m in at.markdown)       # status badge
    # Uploading never analyses and never costs anything.
    client.messages.create.assert_not_called()
    assert at.session_state["pending"] is False
    assert at.session_state["analysis_run"] is None
    assert at.session_state["session_usage"] == []
    app_keys = ["resume_doc", "doc_error", "resume_text", "analysis_run", "notice", "last_error"]
    assert not any(isinstance(at.session_state[key], bytes) for key in app_keys)
    assert all(not isinstance(value, bytes) for value in vars(doc).values())  # metadata only


def test_uploaded_file_name_is_escaped() -> None:
    at = upload(new_app(), PDF_A, "[click](evil)*.pdf")
    names = [m.value for m in at.markdown if "picture_as_pdf" in m.value]
    # Brackets and * are replaced by the sanitiser; the remaining ( ) . are escaped.
    assert names == [":material/picture_as_pdf: **\\_click\\_\\(evil\\)\\_\\.pdf**"]


def test_edited_extracted_text_is_what_gets_analysed() -> None:
    client = install_client(analysis_reply())
    at = upload(new_app(), PDF_A)
    edited = RESUME_PAGE_1 + "\nAdded by hand: Docker basics."
    at.text_area(key="resume_text").set_value(edited)
    at.text_area(key="job_text").set_value(JOB)
    at.button(key="analyze").click().run()
    assert client.messages.create.call_count == 1
    sent = json.dumps(client.messages.create.call_args.kwargs["messages"])
    assert "Added by hand: Docker basics." in sent
    assert "%PDF" not in sent  # only text is sent, never the file


def test_replacing_a_pdf_never_reuses_the_old_text(parse_counter: list[int]) -> None:
    at = upload(new_app(), PDF_A)
    first = at.session_state["resume_doc"].fingerprint
    at = upload(at, PDF_B, "other.pdf")
    assert at.text_area(key="resume_text").value == RESUME_PAGE_3
    assert at.session_state["resume_doc"].fingerprint != first
    assert len(parse_counter) == 2
    # A broken replacement clears the previous document's text instead of keeping it.
    at = upload(at, b"not a pdf", "broken.pdf")
    assert at.text_area(key="resume_text").value == ""
    assert at.session_state["resume_doc"] is None
    assert "Not a PDF" in titles(at.error)


def test_reuploading_the_same_file_keeps_edits_without_reparsing(parse_counter: list[int]) -> None:
    at = upload(new_app(), PDF_A)
    at.text_area(key="resume_text").set_value(RESUME_PAGE_1 + "\nMy edit").run()
    at = upload(at, PDF_A)
    assert len(parse_counter) == 1
    assert at.text_area(key="resume_text").value.endswith("My edit")
    assert any("already loaded" in i.value for i in at.info)


def test_removing_the_pdf_clears_its_text() -> None:
    at = upload(new_app(), PDF_A)
    at = upload(at, None)
    assert at.session_state["resume_doc"] is None
    assert at.text_area(key="resume_text").value == ""
    assert any("PDF removed" in i.value for i in at.info)


def test_no_repeated_parsing_on_unrelated_reruns(parse_counter: list[int]) -> None:
    at = upload(new_app(), PDF_A)
    at.text_area(key="job_text").set_value(JOB).run()
    at.text_area(key="resume_text").set_value(RESUME_PAGE_1 + "\nEdited").run()
    at.run()
    assert len(parse_counter) == 1


def test_scanned_pdf_asks_for_text_pdf_or_paste() -> None:
    at = upload(new_app(), make_pdf([None]))
    assert "No text found" in titles(at.warning)
    assert any("paste your resume" in w.value for w in at.warning)
    assert at.text_area(key="resume_text").value == ""  # editor still available


def test_partially_extracted_pdf_warns() -> None:
    at = upload(new_app(), make_pdf([RESUME_PAGE_1, None]))
    assert "Check the extracted text" in titles(at.warning)
    assert any("Partially extracted" in m.value for m in at.markdown)
    assert at.text_area(key="resume_text").value == RESUME_PAGE_1


def test_password_protected_pdf_error() -> None:
    at = upload(new_app(), encrypted_pdf())
    assert "Password-protected PDF" in titles(at.error)
    assert not at.exception


def test_text_over_analysis_limit_is_kept_whole_and_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ui_service, "PDF_LIMITS", ParserLimits(analysis_char_limit=40))
    at = upload(new_app(), PDF_A)
    assert at.text_area(key="resume_text").value == RESUME_PAGE_1  # not truncated
    assert any("analysis accepts at most 40" in w.value for w in at.warning)


def test_editing_uploaded_text_marks_results_stale() -> None:
    install_client(analysis_reply())
    at = upload(new_app(), PDF_A)
    at.text_area(key="job_text").set_value(JOB)
    at.button(key="analyze").click().run()
    assert "Results are out of date" not in titles(at.warning)
    at.text_area(key="resume_text").set_value(RESUME_PAGE_1 + "\nNew line").run()
    assert "Results are out of date" in titles(at.warning)


def test_switching_to_paste_detaches_the_pdf_but_keeps_text() -> None:
    at = upload(new_app(), PDF_A)
    at.segmented_control(key="resume_source").set_value("Paste text").run()
    assert at.session_state["resume_doc"] is None
    assert at.text_area(key="resume_text").value == RESUME_PAGE_1
    assert not at.file_uploader


def test_load_samples_replaces_uploaded_document() -> None:
    at = upload(new_app(), PDF_A)
    at.button(key="load_samples").click().run()
    assert at.session_state["resume_doc"] is None
    assert at.session_state["resume_source"] == "Paste text"
    assert at.text_area(key="resume_text").value == RESUME


def test_reset_clears_uploaded_document() -> None:
    at = upload(new_app(), PDF_A)
    at.button(key="reset_session").click().run()
    assert at.session_state["resume_doc"] is None
    assert at.session_state["doc_error"] is None
    assert at.text_area(key="resume_text").value == ""
    assert at.session_state["resume_source"] == "Paste text"
    at.segmented_control(key="resume_source").set_value("Upload PDF").run()
    assert at.file_uploader[0].value is None  # a fresh, empty uploader


def test_uploaded_documents_are_isolated_between_sessions() -> None:
    first = upload(new_app(), PDF_A)
    second = new_app()
    assert first.session_state["resume_doc"] is not None
    assert second.session_state["resume_doc"] is None
    assert second.text_area(key="resume_text").value == ""


# --- Tailored resume generation (Phase 7) ---------------------------------------------
GEN_SAMPLE = json.loads((EXAMPLES_DIR / "sample_generated_resume.json").read_text(encoding="utf-8"))["resume"]


def generation_replies(data: dict[str, Any] | None = None) -> list[anthropic.types.Message]:
    """The two replies of one generation (profile half, history half). 8,000/3,000 tokens in total."""
    from resume_generator import split_resume
    return [make_message(json.dumps(half), input_tokens=4_000, output_tokens=1_500)
            for half in split_resume(data or GEN_SAMPLE)]


def analysed(*generation_replies: Any) -> tuple[AppTest, MagicMock]:
    """A session with a live (mocked) analysis of the samples, and queued generation replies."""
    client = install_client(analysis_reply(), *generation_replies)
    return run_sample_analysis(new_app()), client


def sidebar_cost(at: AppTest) -> str:
    return next(m.value for m in at.sidebar.metric if m.label == "Estimated cost")


def generate(at: AppTest) -> AppTest:
    return at.button(key="generate").click().run()


def test_generation_needs_an_analysis_first() -> None:
    at = new_app()
    assert not [b for b in at.button if b.key == "generate"]  # no section without an analysis
    at.button(key="show_demo").click().run()
    assert at.button(key="generate").disabled  # the demo analysis cannot drive a paid request
    assert any("demo analysis cannot be used" in c.value for c in at.caption)


def test_demo_generated_resume_works_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    at = new_app()
    at.button(key="show_demo").click().run()
    assert not at.exception
    run = at.session_state["generation_run"]
    assert run.is_demo and run.usage == ()
    assert titles(at.info).count("Offline demo") == 3  # analysis, generated resume, cover letter
    assert any("not actual Claude output" in i.value for i in at.info)
    assert [t.key for t in at.text_area if t.key.startswith("gen_edit_")]
    assert any("Alex Rivera" in c.value for c in at.code)
    assert at.session_state["generation_usage"] == [] and sidebar_cost(at) == "$0.0000"


def test_analysis_never_triggers_generation() -> None:
    at, client = analysed(*generation_replies())
    assert client.messages.create.call_count == 1
    assert at.session_state["generation_run"] is None
    assert not at.button(key="generate").disabled
    assert any("separate paid request" in c.value for c in at.caption)


def test_live_generation_tracks_cost_separately() -> None:
    at, client = analysed(*generation_replies())
    at = generate(at)
    assert not at.exception
    assert client.messages.create.call_count == 3  # analysis + 2 generation requests
    run = at.session_state["generation_run"]
    assert not run.is_demo and len(run.usage) == 2           # profile + history requests
    assert len(at.session_state["session_usage"]) == 1      # analysis
    assert len(at.session_state["generation_usage"]) == 2   # generation (2 requests)
    captions = " ".join(c.value for c in at.sidebar.caption)
    assert "Analysis $0.0351" in captions and "Generation $0.0460" in captions
    assert sidebar_cost(at) == "$0.0811"
    assert any("This generation: 2 API request(s)" in c.value for c in at.caption)
    # The analysis is still shown, untouched.
    assert metric(at, "Job-fit estimate") == "79 / 100"
    assert at.text_area(key="resume_text").value == RESUME  # original unchanged


def test_regeneration_requires_confirmation() -> None:
    at, client = analysed(*generation_replies(), *generation_replies())
    at = generate(at)
    button = at.button(key="generate")
    assert button.label == "Regenerate tailored resume" and button.disabled
    at.run()
    assert client.messages.create.call_count == 3  # analysis + 2 generation requests; reruns never regenerate
    at.checkbox(key="gen_confirm_regenerate").check().run()
    assert not at.button(key="generate").disabled
    at = generate(at)
    assert client.messages.create.call_count == 5  # the confirmed regeneration sent its 2 requests
    assert at.checkbox(key="gen_confirm_regenerate").value is False  # confirmation is single-use


def test_stale_analysis_blocks_generation() -> None:
    at, client = analysed(*generation_replies())
    at.text_area(key="resume_text").set_value(RESUME + "\nNew fictional line.").run()
    assert at.button(key="generate").disabled
    assert any("changed after the analysis" in c.value for c in at.caption)
    assert client.messages.create.call_count == 1


def test_generated_resume_becomes_stale_when_documents_change() -> None:
    at, _ = analysed(*generation_replies())
    at = generate(at)
    at.text_area(key="job_text").set_value(JOB + "\nExtra fictional requirement.").run()
    assert "Generated resume is out of date" in titles(at.warning)
    assert "Out of date" in titles(at.warning)
    assert not [b for b in at.button if b.key == "approve_resume"]  # cannot be approved
    assert any("out of date, for reference only" in m.value for m in at.markdown)
    assert len(at.code) == 2  # compare view only: no copyable "current" resume


def test_edits_persist_and_invalidate_approval() -> None:
    at = new_app()
    at.button(key="show_demo").click().run()
    at.checkbox(key="gen_review_ack").check().run()
    at.button(key="approve_resume").click().run()
    assert "Approved by you" in titles(at.success)
    at.text_area(key="gen_edit_summary").set_value("Python developer focused on testing.").run()
    assert "Approved by you" not in titles(at.success)
    assert at.session_state["gen_edits"] == {"summary": "Python developer focused on testing."}
    at.run()
    at.run()
    assert at.text_area(key="gen_edit_summary").value == "Python developer focused on testing."
    assert any("Python developer focused on testing" in c.value for c in at.code)
    assert at.text_area(key="resume_text").value == RESUME  # original resume never changes


def test_edited_section_is_rechecked() -> None:
    at = new_app()
    at.button(key="show_demo").click().run()
    at.text_area(key="gen_edit_skills").set_value("Languages: Python\nTools: Streamlit, Pydantic").run()
    warning = " ".join(w.value for w in at.warning)
    assert "Streamlit" in warning and "Pydantic" in warning


def test_discard_edits_restores_generated_version() -> None:
    at = new_app()
    at.button(key="show_demo").click().run()
    original = at.text_area(key="gen_edit_summary").value
    at.text_area(key="gen_edit_summary").set_value("Something else entirely.").run()
    at.button(key="reset_edits").click().run()
    assert at.session_state["gen_edits"] == {}
    assert at.text_area(key="gen_edit_summary").value == original


def test_style_change_is_local_and_keeps_edits_and_approval() -> None:
    at, client = analysed(*generation_replies())
    at = generate(at)
    at.text_area(key="gen_edit_summary").set_value("Edited summary for the test.").run()
    at.checkbox(key="gen_review_ack").check().run()
    at.button(key="approve_resume").click().run()
    for style, heading in (("graduate", "Education"), ("modern", "Selected Projects"), ("ats", "WORK EXPERIENCE")):
        at.segmented_control(key="gen_style").set_value(style).run()
        assert any(heading in c.value and "Edited summary for the test." in c.value for c in at.code)
        assert "Approved by you" in titles(at.success)
    assert client.messages.create.call_count == 3  # analysis + 2 generation requests; no extra request for styles


def test_english_preference_is_sent_with_the_request() -> None:
    at, client = analysed(*generation_replies())
    at.segmented_control(key="gen_english").set_value("american").run()
    generate(at)
    assert "American English" in client.messages.create.call_args.kwargs["messages"][0]["content"]


def test_unsupported_generated_content_is_prominent() -> None:
    data = copy.deepcopy(GEN_SAMPLE)
    data["skill_groups"][1]["skills"].append("Pydantic")
    at, _ = analysed(*generation_replies(data))
    at = generate(at)
    assert "Contains unsupported content" in titles(at.error)
    assert "1 unsupported item(s)" in titles(at.error)


def test_generation_api_error_is_safe() -> None:
    at, _ = analysed(status_error(anthropic.RateLimitError, 429))
    at = generate(at)
    assert not at.exception
    assert "Rate limit reached" in titles(at.warning)
    assert at.session_state["generation_run"] is None
    assert metric(at, "Job-fit estimate") == "79 / 100"  # analysis kept


def test_failed_generation_still_counts_its_cost() -> None:
    at, _ = analysed(make_message('{"contact": {', stop_reason="max_tokens",
                                  input_tokens=8_000, output_tokens=10_000))
    at = generate(at)
    assert "Generation was cut off" in titles(at.error)
    assert any("still used" in e.value for e in at.error)
    assert len(at.session_state["generation_usage"]) == 1
    assert sidebar_cost(at) == "$0.1511"  # 0.0351 analysis + 0.016 + 0.10 generation


def test_reset_clears_generation_but_keeps_costs() -> None:
    at, _ = analysed(*generation_replies())
    at = generate(at)
    at.text_area(key="gen_edit_summary").set_value("Edited.").run()
    at.button(key="reset_session").click().run()
    assert not at.exception
    assert at.session_state["generation_run"] is None
    assert at.session_state["gen_edits"] == {} and at.session_state["gen_approved_hash"] is None
    assert not [t for t in at.text_area if t.key.startswith("gen_edit_")]
    assert len(at.session_state["generation_usage"]) == 2  # both generation requests
    assert sidebar_cost(at) == "$0.0811"


def test_generated_resumes_are_isolated_between_sessions() -> None:
    first, _ = analysed(*generation_replies())
    first = generate(first)
    second = new_app()
    assert first.session_state["generation_run"] is not None
    assert second.session_state["generation_run"] is None
    assert second.session_state["generation_usage"] == []


# --- PDF export and cover letters (Phase 8) ----------------------------------------------
LETTER_SAMPLE = json.loads((EXAMPLES_DIR / "sample_cover_letter.json").read_text(encoding="utf-8"))["letter"]


def letter_reply(data: dict[str, Any] | None = None) -> anthropic.types.Message:
    return make_message(json.dumps(data or LETTER_SAMPLE), input_tokens=5_000, output_tokens=1_500)


def keys_of(at: AppTest, kind: str) -> list[str]:
    return [element.key for element in at.get(kind)]


def approve_resume(at: AppTest) -> AppTest:
    at.checkbox(key="gen_review_ack").check().run()
    return at.button(key="approve_resume").click().run()


def approve_letter(at: AppTest) -> AppTest:
    at.checkbox(key="letter_review_ack").check().run()
    return at.button(key="approve_letter").click().run()


def demo_app() -> AppTest:
    at = new_app()
    return at.button(key="show_demo").click().run()


def pdf_text_of(data: bytes) -> str:
    import pymupdf
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return " ".join(" ".join(page.get_text() for page in doc).split())


def live_with_letter(*letter_replies: Any) -> tuple[AppTest, MagicMock]:
    """Live (mocked) analysis + generated resume, approved; cover letter replies queued."""
    at, client = analysed(*generation_replies(), *letter_replies)
    at = approve_resume(generate(at))
    return at, client


def test_resume_export_requires_approval() -> None:
    at = demo_app()
    assert "prepare_resume_pdf" not in keys_of(at, "button")
    assert not keys_of(at, "download_button")
    assert any("approve this exact version to enable downloads" in c.value for c in at.caption)
    at = approve_resume(at)
    assert at.session_state["resume_pdf"] is None  # never prepared automatically
    assert keys_of(at, "download_button") == ["download_resume_txt"]
    at = at.button(key="prepare_resume_pdf").click().run()
    assert not at.exception
    prepared = at.session_state["resume_pdf"]
    assert prepared.filename == "Alex_Rivera_Resume_ATS.pdf" and prepared.data.startswith(b"%PDF-")
    assert "download_resume_pdf" in keys_of(at, "download_button")
    assert "1 page(s), A4" in " ".join(c.value for c in at.caption)


def test_exported_pdf_contains_approved_edits_not_the_original() -> None:
    at = demo_app()
    at.text_area(key="gen_edit_summary").set_value("Python developer who writes careful tests.").run()
    at = approve_resume(at)
    at = at.button(key="prepare_resume_pdf").click().run()
    text = pdf_text_of(at.session_state["resume_pdf"].data)
    assert "Python developer who writes careful tests." in text
    assert "including a Flask REST API and pytest unit tests" not in text
    assert "Ran weekly lab sessions" not in text  # source quotes never exported


def test_editing_after_export_removes_approval_and_the_prepared_pdf() -> None:
    at = approve_resume(demo_app())
    at = at.button(key="prepare_resume_pdf").click().run()
    at.text_area(key="gen_edit_summary").set_value("A different summary.").run()
    assert at.session_state["resume_pdf"] is None
    assert at.session_state["gen_approved_hash"] is None
    assert not keys_of(at, "download_button")


@pytest.mark.parametrize(("control", "value"), [("resume_paper", "letter"), ("gen_style", "modern")])
def test_layout_or_paper_change_invalidates_the_prepared_pdf(control: str, value: str) -> None:
    at = approve_resume(demo_app())
    at = at.button(key="prepare_resume_pdf").click().run()
    at.segmented_control(key=control).set_value(value).run()
    assert "download_resume_pdf" not in keys_of(at, "download_button")
    assert "Approved by you" in titles(at.success)  # approval is about content, not layout
    at = at.button(key="prepare_resume_pdf").click().run()
    prepared = at.session_state["resume_pdf"]
    assert prepared.key.endswith(f":{value}") or f":{value}:" in prepared.key


def test_stale_documents_block_every_export() -> None:
    at = approve_resume(demo_app())
    at = approve_letter(at)
    at.text_area(key="job_text").set_value(JOB + "\nA new fictional requirement.").run()
    assert not keys_of(at, "download_button")
    assert "prepare_resume_pdf" not in keys_of(at, "button")
    assert "prepare_letter_pdf" not in keys_of(at, "button")
    assert "Cover letter is out of date" in titles(at.warning)


def test_full_offline_demo_exports_everything_for_free(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    client = install_client()  # any request would fail the test
    at = approve_letter(approve_resume(demo_app()))
    for style in ("ats", "modern", "graduate"):
        at.segmented_control(key="gen_style").set_value(style).run()
        at = at.button(key="prepare_resume_pdf").click().run()
        assert at.session_state["resume_pdf"].filename.endswith(".pdf")
    at = at.button(key="prepare_letter_pdf").click().run()
    assert not at.exception
    assert at.session_state["letter_pdf"].filename == "Alex_Rivera_Cover_letter.pdf"
    assert set(keys_of(at, "download_button")) == {
        "download_resume_pdf", "download_resume_txt", "download_letter_pdf", "download_letter_txt"}
    client.messages.create.assert_not_called()
    assert sidebar_cost(at) == "$0.0000"
    assert at.session_state["letter_usage"] == []


def test_demo_cover_letter_is_labelled_and_shows_the_users_facts() -> None:
    at = demo_app()
    assert any("illustrative cover letter" in i.value for i in at.info)
    assert at.text_area(key="letter_context").value.startswith("I enjoy building tools")
    assert any("Facts you supplied" in m.value for m in at.markdown)
    assert at.button(key="generate_letter").disabled  # the demo cannot drive a paid request


def test_letter_edits_persist_and_invalidate_approval() -> None:
    at = approve_letter(demo_app())
    at = at.button(key="prepare_letter_pdf").click().run()
    body = at.text_area(key="letter_edit_body").value + "\n\nI also enjoy mentoring."
    at.text_area(key="letter_edit_body").set_value(body).run()
    at.run()
    assert at.text_area(key="letter_edit_body").value == body
    assert at.session_state["letter_approved_hash"] is None and at.session_state["letter_pdf"] is None
    assert "I also enjoy mentoring." in " ".join(c.value for c in at.code)
    at.button(key="reset_letter_edits").click().run()
    assert at.session_state["letter_edits"] == {}


def test_cover_letter_needs_an_approved_current_resume() -> None:
    at, client = analysed(*generation_replies(), letter_reply())
    at = generate(at)
    assert at.button(key="generate_letter").disabled
    assert any("Approve the current version" in c.value for c in at.caption)
    at = approve_resume(at)
    assert not at.button(key="generate_letter").disabled
    at.text_area(key="gen_edit_summary").set_value("Edited after approval.").run()
    assert at.button(key="generate_letter").disabled
    assert client.messages.create.call_count == 3  # analysis + resume (2 requests) only


def test_live_cover_letter_tracks_cost_separately_and_sends_the_users_notes() -> None:
    at, client = live_with_letter(letter_reply())
    at.text_input(key="letter_manager").set_value("Dr Priya Shah").run()
    at.text_area(key="letter_context").set_value("I enjoy building developer tools.").run()
    assert client.messages.create.call_count == 3  # changing preferences sends nothing
    at = at.button(key="generate_letter").click().run()
    assert not at.exception and client.messages.create.call_count == 4  # + the letter
    content = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "Dr Priya Shah" in content and "I enjoy building developer tools." in content
    assert len(at.session_state["letter_usage"]) == 1
    captions = " ".join(c.value for c in at.sidebar.caption)
    assert "Cover letter $0.0250 (1 request(s))" in captions
    assert sidebar_cost(at) == "$0.1061"  # 0.0351 + 0.0460 + 0.0250
    run = at.session_state["letter_run"]
    assert not run.is_demo and run.preferences.hiring_manager == "Dr Priya Shah"


def test_cover_letter_regeneration_requires_confirmation() -> None:
    at, client = live_with_letter(letter_reply(), letter_reply())
    at = at.button(key="generate_letter").click().run()
    assert at.button(key="generate_letter").disabled
    at.segmented_control(key="letter_tone").set_value("concise").run()
    at.run()
    assert client.messages.create.call_count == 4  # 1 + 2 + 1; reruns and preference changes never regenerate
    at.checkbox(key="letter_confirm_regenerate").check().run()
    at = at.button(key="generate_letter").click().run()
    assert client.messages.create.call_count == 5  # the confirmed regeneration sent 1 request
    assert at.checkbox(key="letter_confirm_regenerate").value is False


def test_letter_becomes_stale_when_the_resume_changes() -> None:
    at, _ = live_with_letter(letter_reply())
    at = at.button(key="generate_letter").click().run()
    at = approve_letter(at)
    at.text_area(key="gen_edit_summary").set_value("Changed after the letter was written.").run()
    assert "Cover letter is out of date" in titles(at.warning)
    assert "approve_letter" not in keys_of(at, "button")
    assert "download_letter_txt" not in keys_of(at, "download_button")


def test_unsupported_letter_content_is_prominent() -> None:
    data = copy.deepcopy(LETTER_SAMPLE)
    data["body"][0]["text"] += " At Google I led a team of 50 engineers."
    at, _ = live_with_letter(letter_reply(data))
    at = at.button(key="generate_letter").click().run()
    assert "Contains unsupported content" in titles(at.error)


def test_cover_letter_api_error_keeps_billed_usage() -> None:
    at, _ = live_with_letter(make_message('{"greeting": "', stop_reason="max_tokens",
                                          input_tokens=5_000, output_tokens=4_000))
    at = at.button(key="generate_letter").click().run()
    assert "Cover letter was cut off" in titles(at.error)
    assert any("still used" in e.value for e in at.error)
    assert len(at.session_state["letter_usage"]) == 1 and at.session_state["letter_run"] is None
    at, _ = live_with_letter(status_error(anthropic.RateLimitError, 429))
    at = at.button(key="generate_letter").click().run()
    assert "Rate limit reached" in titles(at.warning)


def test_overlong_notes_are_limited_by_the_server() -> None:
    # Streamlit enforces max_chars on the server too; CoverLetterPreferences (Pydantic,
    # tested in test_cover_letter.py) is a second limit behind it.
    at, client = live_with_letter(letter_reply())
    at.session_state["letter_context"] = "x" * 1_200  # bypasses the browser's max_chars
    at.run()
    assert len(at.session_state["letter_context"]) == 1_000
    assert client.messages.create.call_count == 3  # nothing was sent after the resume


def test_reset_clears_letters_notes_and_exports_but_keeps_costs() -> None:
    at, _ = live_with_letter(letter_reply())
    at.text_area(key="letter_context").set_value("My private motivation.").run()
    at = at.button(key="generate_letter").click().run()
    at = approve_letter(at)
    at = at.button(key="prepare_letter_pdf").click().run()
    at.button(key="reset_session").click().run()
    assert not at.exception
    for key in ("letter_run", "letter_pdf", "resume_pdf", "letter_approved_hash"):
        assert at.session_state[key] is None, key
    assert at.session_state["letter_context"] == "" and at.session_state["letter_edits"] == {}
    assert len(at.session_state["letter_usage"]) == 1
    assert sidebar_cost(at) == "$0.1061"


def test_cover_letters_and_exports_are_isolated_between_sessions() -> None:
    first = approve_letter(approve_resume(demo_app()))
    first = first.button(key="prepare_letter_pdf").click().run()
    second = new_app()
    assert first.session_state["letter_pdf"] is not None
    for key in ("letter_run", "letter_pdf", "resume_pdf"):
        assert second.session_state[key] is None
