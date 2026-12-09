# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""ResumeAI - Streamlit frontend (Phase 5).

Run with:  streamlit run app.py

How this script works
---------------------
Streamlit re-runs this whole file from top to bottom after every interaction.
Anything that must survive a rerun lives in st.session_state, which is private to
one browser session (one tab). The flow of a live analysis is:

1. The "Analyse resume" button's callback validates the inputs (no API call) and
   sets `pending = True`. Callbacks run before the rerun.
2. The rerun draws every control disabled, then calls ui_service.run_live_analysis()
   once, inside a spinner. That function never raises: it returns a result or a
   safe error, plus the usage records of this analysis.
3. The outcome is stored in session state, `pending` is cleared, and st.rerun()
   redraws the page with the results.

PDF upload (Phase 6)
--------------------
The file uploader's on_change callback runs only when the file changes (new upload,
replacement or removal), never on unrelated reruns. It extracts the text locally via
ui_service.extract_resume_pdf() (document_parser.py, zero API cost), puts the text into
the same editable "Resume" box used for pasting and keeps only metadata
(DocumentInfo) in session state, never the PDF bytes. The reviewed text in that box is
what analyze_match() receives, exactly as for pasted text.

Tailored resume generation (Phase 7)
------------------------------------
Generation is a second, separate paid request with the same pending pattern
(`gen_pending`). It is allowed only when a current LIVE analysis of exactly the documents
in the editors exists, and regenerating requires an explicit confirmation. The generated
resume is stored as a GenerationRun; user edits live in `gen_edits` (a plain dict, so they
survive reruns), and approval is stored as a hash of the content: any edit invalidates it.
The presentation style is applied locally (resume_formatter.py), so switching it is free.

Exports and cover letters (Phase 8)
-----------------------------------
PDFs are rendered locally (pdf_exporter.py, no API) only for APPROVED, current content,
and only when the user clicks "Prepare PDF". The bytes are kept in session state together
with a key (content hash + layout + paper); if the content, style or paper size changes,
the key no longer matches and the download disappears until the PDF is prepared again.
The cover letter is a third paid request (`letter_pending`), allowed only with a current
live analysis and an approved, current tailored resume. It follows the same edit / approve
(hash) / stale rules as the resume. Usage is tracked separately for analysis, resume
generation and cover letters.

Public demo and private live modes (Phase 10)
---------------------------------------------
app_mode.py reads RESUMEAI_MODE from the server environment. The default is the PUBLIC
DEMO: no live AI buttons, no PDF uploads, and ui_service refuses every live request even
if this file had a bug. RESUMEAI_MODE=live (private, local use) restores everything, with
a per-session spending limit checked before each paid request. No widget, URL parameter
or other browser input can change the mode.

Invite-only beta privacy (Phase 11 step 3)
------------------------------------------
In a beta, an invited viewer must agree to the privacy notice (privacy_notice.py) before live
AI or PDF upload: a consent panel sits above the workspace and the paid controls are disabled
until then. The stored consent is checked once per session and cached in `beta_consent`;
ui_service re-checks it before every paid request anyway. The Account menu can withdraw
consent or delete the user's data (which also clears this session and signs out).

Layout (premium UI redesign)
----------------------------
The sidebar is a deterministic workflow assistant (ui_assistant.py: explanations built from
session data, no AI request). The main area is a header bar and a white workspace with six
views chosen by the `view` control. All views are drawn on every run and the inactive ones
are hidden with CSS (ui_style.py), so widgets keep their state when you switch views.

All business logic lives in the backend (matcher, scoring, evidence, document_parser,
resume_generator, resume_validator, resume_formatter) and in ui_service.py. This file only
draws the UI and manages session state.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import pandas as pd
import streamlit as st

import app_mode
import privacy_notice
import ui_assistant
import ui_service as svc
import ui_style
from matcher import MAX_JOB_CHARS, MAX_RESUME_CHARS, MIN_DOCUMENT_CHARS
from pydantic import ValidationError

from schemas import CategoryScore, CoverLetterPreferences, FactCheck, GenerationPreferences, MatchResult
from scoring import SCORE_WEIGHTS, effective_weights

CATEGORY_LABELS = ui_assistant.CATEGORY_LABELS
VIEWS = ui_assistant.VIEWS
CREATOR = "Chakradhar Sunkara"
ACTIVITY_LIMIT = 8                       # assistant replies kept in the panel
BAND_COLORS: dict[str, str] = {
    "Strong": "green", "Good": "blue", "Partial": "orange", "Weak": "red", "None": "gray",
}
SCORE_DISCLAIMER = (
    "Custom AI job-fit estimate: a weighted average of four category scores, calculated in "
    "Python. It is not an official ATS score or a hiring probability."
)
PASTE, UPLOAD = "Paste text", "Upload PDF"
GEN_EDIT_PREFIX = "gen_edit_"            # widget keys of the editable resume sections
LETTER_EDIT_PREFIX = "letter_edit_"      # widget keys of the editable letter parts
KEPT_WIDGETS = ("view", "resume_text", "job_text", "gen_style", "gen_english", "resume_paper",
                "letter_tone", "letter_english", "letter_manager", "letter_context", "letter_paper")
esc = svc.escape_markdown  # every piece of untrusted text is escaped before st.markdown

st.set_page_config(
    page_title="ResumeAI - AI resume and job matcher",
    page_icon=":material/work:",
    layout="wide",
    initial_sidebar_state=410,  # assistant panel width in pixels (about 28% of a laptop screen)
)

# --- Session state (one place, per browser session) -------------------------
st.session_state.setdefault("resume_text", "")
st.session_state.setdefault("job_text", "")
st.session_state.setdefault("analysis_run", None)        # svc.AnalysisRun | None
st.session_state.setdefault("last_error", None)          # svc.UserError | None
st.session_state.setdefault("failed_usage", ())          # usage billed by the last failed attempt
st.session_state.setdefault("session_usage", [])         # every live UsageRecord in this session
st.session_state.setdefault("pending", False)            # an analysis has been requested
st.session_state.setdefault("notice", None)              # one-off informational message
st.session_state.setdefault("resume_source", PASTE)      # "Paste text" | "Upload PDF"
st.session_state.setdefault("resume_doc", None)          # svc.DocumentInfo | None (metadata only)
st.session_state.setdefault("doc_error", None)           # svc.UserError | None from the last upload
st.session_state.setdefault("uploader_version", 0)       # bump to empty the file uploader
# Phase 7 - generation. `session_usage` above holds ANALYSIS usage only.
st.session_state.setdefault("generation_run", None)      # svc.GenerationRun | None
st.session_state.setdefault("gen_edits", {})             # {section key: edited text}
st.session_state.setdefault("gen_approved_hash", None)   # content hash the user approved
st.session_state.setdefault("gen_pending", False)        # a generation has been requested
st.session_state.setdefault("gen_error", None)           # svc.UserError | None
st.session_state.setdefault("gen_failed_usage", ())      # usage billed by the last failed generation
st.session_state.setdefault("generation_usage", [])      # every live generation UsageRecord
st.session_state.setdefault("gen_style", "ats")          # presentation only (free to change)
st.session_state.setdefault("gen_english", "british")    # sent with the next generation
# Phase 8: exports and cover letters
st.session_state.setdefault("resume_paper", "a4")         # A4 / US Letter (local, free)
st.session_state.setdefault("resume_pdf", None)           # svc.PreparedExport | None (bytes, this session only)
st.session_state.setdefault("resume_export_error", None)  # svc.UserError | None
st.session_state.setdefault("letter_run", None)           # svc.CoverLetterRun | None
st.session_state.setdefault("letter_edits", {})           # {part key: edited text}
st.session_state.setdefault("letter_approved_hash", None) # content hash the user approved
st.session_state.setdefault("letter_pending", False)      # a cover letter has been requested
st.session_state.setdefault("letter_error", None)         # svc.UserError | None
st.session_state.setdefault("letter_failed_usage", ())    # usage billed by the last failed letter
st.session_state.setdefault("letter_usage", [])           # every live cover letter UsageRecord
st.session_state.setdefault("letter_tone", "professional")
st.session_state.setdefault("letter_english", "british")
st.session_state.setdefault("letter_manager", "")         # the user's own words (optional)
st.session_state.setdefault("letter_context", "")         # the user's own words (optional)
st.session_state.setdefault("letter_paper", "a4")
st.session_state.setdefault("letter_pdf", None)           # svc.PreparedExport | None
st.session_state.setdefault("letter_export_error", None)
# Premium UI: workspace view and the assistant's activity (UI state only, never documents)
st.session_state.setdefault("view", "dashboard")
st.session_state.setdefault("assistant_log", [])          # [{"action": label, "reply": markdown}]
# Phase 11 step 3 (beta): {"viewer": marker, "version": notice version or None, "status": ...}
st.session_state.setdefault("beta_privacy_error", None)   # svc.UserError | None from a privacy action


# --- Callbacks (run before the rerun) ------------------------------------------
def _clear_messages() -> None:
    st.session_state.last_error = None
    st.session_state.failed_usage = ()
    st.session_state.notice = None


def _keep_widget_values() -> None:
    """Re-assign input values before a request makes every input disabled.

    Streamlit discards values the browser sends for widgets drawn disabled in the same
    run. A pending request disables all inputs on the next run, so text typed just before
    clicking would be lost. Re-assigning the values here (programmatically) keeps them.
    """
    for key in list(st.session_state.keys()):
        if key in KEPT_WIDGETS or str(key).startswith((GEN_EDIT_PREFIX, LETTER_EDIT_PREFIX)):
            st.session_state[key] = st.session_state[key]


def _session_spent() -> float:
    """Estimated cost of every API record in this session, failed-but-billed included."""
    return svc.usage_summary([
        *st.session_state.session_usage, *st.session_state.generation_usage,
        *st.session_state.letter_usage,
    ])["cost_usd"]


def _busy() -> bool:
    """True while any paid request (analysis, resume or cover letter) is pending."""
    return bool(st.session_state.pending or st.session_state.gen_pending or st.session_state.letter_pending)


def _reset_edit_widgets(prefix: str = GEN_EDIT_PREFIX) -> None:
    for key in [k for k in st.session_state.keys() if str(k).startswith(prefix)]:
        del st.session_state[key]


def _clear_resume_export() -> None:
    st.session_state.resume_pdf = None
    st.session_state.resume_export_error = None


def _clear_letter_export() -> None:
    st.session_state.letter_pdf = None
    st.session_state.letter_export_error = None


def _set_generation(run: svc.GenerationRun | None) -> None:
    """Show a new generated resume (or none): edits and approval start fresh."""
    st.session_state.generation_run = run
    st.session_state.gen_edits = {}
    st.session_state.gen_approved_hash = None
    st.session_state.gen_error = None
    st.session_state.gen_failed_usage = ()
    st.session_state.pop("gen_review_ack", None)
    st.session_state.pop("gen_confirm_regenerate", None)
    _reset_edit_widgets()
    _clear_resume_export()


def _set_letter(run: svc.CoverLetterRun | None) -> None:
    """Show a new cover letter (or none): edits, approval and exports start fresh."""
    st.session_state.letter_run = run
    st.session_state.letter_edits = {}
    st.session_state.letter_approved_hash = None
    st.session_state.letter_error = None
    st.session_state.letter_failed_usage = ()
    st.session_state.pop("letter_review_ack", None)
    st.session_state.pop("letter_confirm_regenerate", None)
    _reset_edit_widgets(LETTER_EDIT_PREFIX)
    _clear_letter_export()


def uploader_key() -> str:
    return f"resume_pdf_{st.session_state.uploader_version}"


def _forget_document() -> None:
    """Drop the uploaded document's metadata and error (its text is handled by callers)."""
    st.session_state.resume_doc = None
    st.session_state.doc_error = None


def _discard_upload() -> None:
    """Forget the document and empty the uploader by giving it a new key."""
    _forget_document()
    st.session_state.uploader_version += 1  # the old uploader widget disappears with its key


def handle_upload() -> None:
    """Runs only when the uploaded file changes: a new file, a replacement or a removal.

    Parsing is local and free. The previous document's text is always cleared first, so
    a replacement can never show the old document's text, even if the new file fails.
    """
    uploaded = st.session_state.get(uploader_key())
    _clear_messages()
    if uploaded is None:
        _forget_document()
        st.session_state.resume_text = ""
        st.session_state.notice = "PDF removed. Its extracted text was cleared."
        return
    data = uploaded.getvalue()
    current = st.session_state.resume_doc
    if current is not None and current.fingerprint == svc.document_fingerprint(data):
        st.session_state.notice = "This PDF is already loaded, so it was not read again. Your edits were kept."
        return
    _forget_document()
    st.session_state.resume_text = ""
    outcome = svc.extract_resume_pdf(data, uploaded.name, current_viewer())
    del data  # keep no copy of the bytes in this app
    if outcome.result is not None:
        st.session_state.resume_text = outcome.result.text
        st.session_state.resume_doc = outcome.result.info
    else:
        st.session_state.doc_error = outcome.error


def change_source() -> None:
    """Switching to pasting keeps the text editable but detaches it from the PDF."""
    if st.session_state.resume_source == PASTE:
        _discard_upload()


def load_samples() -> None:
    _discard_upload()
    st.session_state.resume_source = PASTE
    st.session_state.resume_text, st.session_state.job_text = svc.load_sample_documents()
    _clear_messages()


def clear_inputs() -> None:
    _discard_upload()
    st.session_state.resume_text = ""
    st.session_state.job_text = ""
    _clear_messages()


def show_demo() -> None:
    load_samples()
    st.session_state.analysis_run = svc.load_demo_run()
    _set_generation(svc.load_demo_generation())
    letter = svc.load_demo_cover_letter()
    _set_letter(letter)
    # Show the demo's fictional candidate notes, so it is visible what the letter used.
    st.session_state.letter_tone = letter.preferences.tone
    st.session_state.letter_english = letter.preferences.english
    st.session_state.letter_manager = letter.preferences.hiring_manager or ""
    st.session_state.letter_context = letter.preferences.user_context or ""


def _clear_session_content() -> None:
    """Clear documents, uploads, results, notes, edits, approvals, exports and assistant replies.

    Shared by New session, Sign out and Delete my data. Usage totals stay (already spent).
    """
    clear_inputs()
    st.session_state.resume_source = PASTE
    st.session_state.analysis_run = None
    st.session_state.pending = False
    st.session_state.gen_pending = False
    st.session_state.letter_pending = False
    _set_generation(None)
    _set_letter(None)
    st.session_state.letter_manager = ""
    st.session_state.letter_context = ""
    st.session_state.assistant_log = []


def reset_session() -> None:
    """Clear documents, uploads and results. Usage totals stay: that money was already spent."""
    _clear_session_content()
    st.session_state.view = "job-match"  # where the reset notice and the empty inputs are
    st.session_state.notice = (
        "Session reset: your documents, uploaded PDF, results, generated resume, cover letter, "
        "your notes, edits, approvals and prepared downloads were cleared. Usage totals are kept."
    )


def go(view: str) -> None:
    """Open one workspace view (navigation callback)."""
    st.session_state.view = view


def assist(action: str) -> None:
    """Answer one suggested action from session data and open the related view. No AI request."""
    label, _, view = ui_assistant.ACTIONS[action]
    log: list[dict[str, str]] = st.session_state.assistant_log
    log.append({"action": label, "reply": ui_assistant.reply(action, assistant_context())})
    del log[:-ACTIVITY_LIMIT]
    st.session_state.view = view


def clear_activity() -> None:
    st.session_state.assistant_log = []


def request_analysis() -> None:
    """Validate first (free), then mark one analysis as pending."""
    if _busy():  # a request is running
        return
    _clear_messages()
    resume, job = st.session_state.resume_text, st.session_state.job_text
    problem = svc.check_inputs(resume, job)
    if problem:
        st.session_state.last_error = problem
        return
    run = st.session_state.analysis_run
    if run and not run.is_demo and run.fingerprint == svc.fingerprint(resume, job):
        st.session_state.notice = "These documents were already analysed. Edit either document to run a new analysis."
        return
    _keep_widget_values()  # see its docstring: keeps text typed just before clicking
    st.session_state.pending = True


def execute_pending_analysis(settings: svc.Settings | None) -> None:
    """Run the one requested analysis, store its outcome, then redraw."""
    try:
        with st.spinner("Analysing with Claude Sonnet 5.5. This can take up to a minute.", show_time=True):
            outcome = svc.run_live_analysis(
                st.session_state.resume_text, st.session_state.job_text, settings,
                spent_usd=_session_spent(), viewer=current_viewer(),
            )
            # Store immediately (no Streamlit element calls in between), so a billed
            # response is recorded even if the page is interrupted afterwards.
            st.session_state.session_usage.extend(outcome.usage)
            if outcome.run is not None:
                st.session_state.analysis_run = outcome.run
            else:
                st.session_state.last_error = outcome.error
                _forget_consent_if_refused(outcome.error)
                st.session_state.failed_usage = outcome.usage
    finally:
        st.session_state.pending = False
    st.rerun()


def request_generation() -> None:
    """Check everything that is free to check, then mark ONE generation as pending."""
    if _busy():
        return
    st.session_state.gen_error = None
    st.session_state.gen_failed_usage = ()
    st.session_state.notice = None
    blocker = svc.generation_blocker(
        st.session_state.resume_text, st.session_state.job_text, st.session_state.analysis_run
    )
    if blocker:
        st.session_state.gen_error = svc.UserError("Cannot generate yet", blocker, "warning")
        return
    existing: svc.GenerationRun | None = st.session_state.generation_run
    if existing is not None and not existing.is_demo and not st.session_state.get("gen_confirm_regenerate"):
        st.session_state.gen_error = svc.UserError(
            "Confirm regeneration",
            "Regenerating is another paid request and replaces the current version and your "
            "edits. Tick the confirmation box first.",
            "warning",
        )
        return
    _keep_widget_values()
    st.session_state.gen_pending = True


def execute_pending_generation(settings: svc.Settings | None) -> None:
    """Run the one requested generation, store its outcome, then redraw."""
    try:
        with st.spinner("Generating your tailored resume with Claude Sonnet 5.5. This can take a minute or two.",
                        show_time=True):
            preferences = GenerationPreferences(
                style=st.session_state.gen_style, english=st.session_state.gen_english
            )
            outcome = svc.run_live_generation(
                st.session_state.resume_text, st.session_state.job_text,
                st.session_state.analysis_run, preferences, settings, spent_usd=_session_spent(),
                viewer=current_viewer(),
            )
            st.session_state.generation_usage.extend(outcome.usage)  # stored first: billed even on failure
            if outcome.run is not None:
                _set_generation(outcome.run)
            else:
                st.session_state.gen_error = outcome.error
                _forget_consent_if_refused(outcome.error)
                st.session_state.gen_failed_usage = outcome.usage
    finally:
        st.session_state.gen_pending = False
        st.session_state.pop("gen_confirm_regenerate", None)
    st.rerun()


def edit_section(key: str) -> None:
    """Store an edit in gen_edits (survives reruns). Any edit withdraws approval."""
    run: svc.GenerationRun | None = st.session_state.generation_run
    if run is None:
        return
    value = st.session_state[GEN_EDIT_PREFIX + key]
    if value.strip() == run.sections.get(key, "").strip():
        st.session_state.gen_edits.pop(key, None)
    else:
        st.session_state.gen_edits[key] = value
    st.session_state.gen_approved_hash = None
    _clear_resume_export()


def reset_edits() -> None:
    st.session_state.gen_edits = {}
    st.session_state.gen_approved_hash = None
    _reset_edit_widgets()
    _clear_resume_export()
    st.session_state.notice = "Your edits were discarded; the generated version is shown again."


def approve_resume() -> None:
    run: svc.GenerationRun | None = st.session_state.generation_run
    if run is None or not st.session_state.get("gen_review_ack"):
        return
    sections = svc.merged_sections(run, st.session_state.gen_edits)
    st.session_state.gen_approved_hash = svc.content_hash(sections)
    st.session_state.gen_review_ack = False


def withdraw_approval() -> None:
    st.session_state.gen_approved_hash = None
    _clear_resume_export()


def _current_resume_sections() -> dict[str, str] | None:
    run: svc.GenerationRun | None = st.session_state.generation_run
    return svc.merged_sections(run, st.session_state.gen_edits) if run else None


def prepare_resume_export() -> None:
    """Render the approved resume as PDF (local, free). Only on click, never per rerun."""
    _clear_resume_export()
    run: svc.GenerationRun | None = st.session_state.generation_run
    sections = _current_resume_sections()
    if run is None or sections is None:
        return
    stale = run.fingerprint != svc.fingerprint(st.session_state.resume_text, st.session_state.job_text)
    approved = st.session_state.gen_approved_hash == svc.content_hash(sections)
    blocker = svc.export_blocker(approved, stale)
    if blocker:
        st.session_state.resume_export_error = svc.UserError("Cannot export", blocker, "warning")
        return
    outcome = svc.prepare_resume_pdf(run, sections, st.session_state.gen_style, st.session_state.resume_paper)
    st.session_state.resume_pdf = outcome.export
    st.session_state.resume_export_error = outcome.error


# --- Cover letter callbacks (Phase 8) ---------------------------------------------------
def _letter_preferences() -> CoverLetterPreferences:
    """Raises ValidationError if the user's notes are too long or invalid."""
    return CoverLetterPreferences(
        tone=st.session_state.letter_tone, english=st.session_state.letter_english,
        hiring_manager=st.session_state.letter_manager.strip() or None,
        user_context=st.session_state.letter_context.strip() or None,
    )


def _letter_blocker() -> str | None:
    return svc.cover_letter_blocker(
        st.session_state.resume_text, st.session_state.job_text, st.session_state.analysis_run,
        st.session_state.generation_run, _current_resume_sections(), st.session_state.gen_approved_hash,
    )


def request_cover_letter() -> None:
    """Check everything that is free to check, then mark ONE cover letter as pending."""
    if _busy():
        return
    st.session_state.letter_error = None
    st.session_state.letter_failed_usage = ()
    st.session_state.notice = None
    blocker = _letter_blocker()
    if blocker:
        st.session_state.letter_error = svc.UserError("Cannot write a cover letter yet", blocker, "warning")
        return
    try:
        _letter_preferences()
    except ValidationError:
        st.session_state.letter_error = svc.UserError(
            "Check your notes", "The hiring manager's name (max 100 characters) or your notes "
            "(max 1,000 characters) are not valid.", "warning")
        return
    existing: svc.CoverLetterRun | None = st.session_state.letter_run
    if existing is not None and not existing.is_demo and not st.session_state.get("letter_confirm_regenerate"):
        st.session_state.letter_error = svc.UserError(
            "Confirm regeneration",
            "Regenerating is another paid request and replaces the current letter and your edits. "
            "Tick the confirmation box first.", "warning")
        return
    _keep_widget_values()
    st.session_state.letter_pending = True


def execute_pending_cover_letter(settings: svc.Settings | None) -> None:
    """Run the one requested cover letter, store its outcome, then redraw."""
    try:
        with st.spinner("Writing your cover letter with Claude Sonnet 5.5. This can take up to a minute.",
                        show_time=True):
            try:
                preferences = _letter_preferences()
            except ValidationError:
                preferences = None
            if preferences is None:
                st.session_state.letter_error = svc.UserError("Check your notes", "Your notes are not valid.", "warning")
            else:
                outcome = svc.run_live_cover_letter(
                    st.session_state.resume_text, st.session_state.job_text,
                    st.session_state.analysis_run, st.session_state.generation_run,
                    _current_resume_sections(), st.session_state.gen_approved_hash,
                    st.session_state.gen_style, preferences, settings, spent_usd=_session_spent(),
                    viewer=current_viewer(),
                )
                st.session_state.letter_usage.extend(outcome.usage)  # stored first: billed even on failure
                if outcome.run is not None:
                    _set_letter(outcome.run)
                else:
                    st.session_state.letter_error = outcome.error
                    _forget_consent_if_refused(outcome.error)
                    st.session_state.letter_failed_usage = outcome.usage
    finally:
        st.session_state.letter_pending = False
        st.session_state.pop("letter_confirm_regenerate", None)
    st.rerun()


def edit_letter_part(key: str) -> None:
    """Store an edit in letter_edits. Any edit withdraws approval and prepared downloads."""
    run: svc.CoverLetterRun | None = st.session_state.letter_run
    if run is None:
        return
    value = st.session_state[LETTER_EDIT_PREFIX + key]
    if value.strip() == run.parts.get(key, "").strip():
        st.session_state.letter_edits.pop(key, None)
    else:
        st.session_state.letter_edits[key] = value
    st.session_state.letter_approved_hash = None
    _clear_letter_export()


def reset_letter_edits() -> None:
    st.session_state.letter_edits = {}
    st.session_state.letter_approved_hash = None
    _reset_edit_widgets(LETTER_EDIT_PREFIX)
    _clear_letter_export()
    st.session_state.notice = "Your cover letter edits were discarded; the generated letter is shown again."


def approve_letter() -> None:
    run: svc.CoverLetterRun | None = st.session_state.letter_run
    if run is None or not st.session_state.get("letter_review_ack"):
        return
    if svc.letter_is_stale(run, svc.fingerprint(st.session_state.resume_text, st.session_state.job_text),
                           _current_resume_sections()):
        return
    st.session_state.letter_approved_hash = svc.content_hash(
        svc.merged_letter_parts(run, st.session_state.letter_edits))
    st.session_state.letter_review_ack = False


def withdraw_letter_approval() -> None:
    st.session_state.letter_approved_hash = None
    _clear_letter_export()


def prepare_letter_export() -> None:
    _clear_letter_export()
    run: svc.CoverLetterRun | None = st.session_state.letter_run
    if run is None:
        return
    parts = svc.merged_letter_parts(run, st.session_state.letter_edits)
    stale = svc.letter_is_stale(run, svc.fingerprint(st.session_state.resume_text, st.session_state.job_text),
                                _current_resume_sections())
    approved = st.session_state.letter_approved_hash == svc.content_hash(parts)
    blocker = svc.export_blocker(approved, stale)
    if blocker:
        st.session_state.letter_export_error = svc.UserError("Cannot export", blocker, "warning")
        return
    outcome = svc.prepare_letter_pdf(parts, st.session_state.letter_paper)
    st.session_state.letter_pdf = outcome.export
    st.session_state.letter_export_error = outcome.error


# --- Small render helpers --------------------------------------------------------
def char_count_caption(text: str, limit: int) -> None:
    count = len(text.strip())
    if count > limit:
        st.caption(
            f":material/warning: {count:,} / {limit:,} characters: {count - limit:,} over the "
            "analysis limit. Shorten the text before analysing."
        )
    else:
        st.caption(f"{count:,} / {limit:,} characters (minimum {MIN_DOCUMENT_CHARS})")


def render_document_status() -> None:
    """The uploaded PDF's metadata, extraction status and warnings (never its bytes)."""
    error: svc.UserError | None = st.session_state.doc_error
    if error is not None:
        alert = st.error if error.severity == "error" else st.warning
        alert(esc(error.message), title=error.title, icon=":material/error:")
    doc: svc.DocumentInfo | None = st.session_state.resume_doc
    if doc is None:
        return
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f":material/picture_as_pdf: **{esc(doc.filename)}**")
            if doc.is_partial:
                st.badge(doc.status, icon=":material/warning:", color="orange")
            else:
                st.badge(doc.status, icon=":material/check_circle:", color="green")
        st.caption(
            f"{svc.format_file_size(doc.size_bytes)} · {doc.page_count} page(s) · "
            f"{doc.char_count:,} characters extracted"
        )
        if doc.warnings:
            st.warning(
                "\n".join(f"- {esc(warning)}" for warning in doc.warnings),
                title="Check the extracted text",
                icon=":material/warning:",
            )
        st.caption(
            "Review the text below and fix anything missing or out of order. The text in "
            "the box, not the PDF, is what gets analysed."
        )


def format_cost(value: float) -> str:
    return f"${value:.4f}"


def render_bullets(items: list[str]) -> None:
    st.markdown("\n".join(f"- {esc(item)}" for item in items))


def view_heading(title: str, text: str) -> None:
    st.header(title, anchor=False)
    st.caption(text)


def label(text: str, key: str) -> None:
    """A small uppercase section label (static text only)."""
    with st.container(key=key):
        st.markdown(text)


# --- Session snapshots (read-only views of session state) ------------------------
@dataclass(frozen=True)
class ResumeState:
    """Everything the views need about the current tailored resume."""

    run: svc.GenerationRun
    sections: dict[str, str]
    plain: str
    preview: str
    checks: list[FactCheck]
    counts: dict[str, int]
    flagged: int
    approved: bool
    stale: bool


@dataclass(frozen=True)
class LetterState:
    """Everything the views need about the current cover letter."""

    run: svc.CoverLetterRun
    parts: dict[str, str]
    plain: str
    preview: str
    checks: list[FactCheck]
    counts: dict[str, int]
    flagged: int
    approved: bool
    stale: bool
    words: int


def current_fingerprint() -> str:
    return svc.fingerprint(st.session_state.resume_text, st.session_state.job_text)


def resume_state(current_fp: str) -> ResumeState | None:
    run: svc.GenerationRun | None = st.session_state.generation_run
    if run is None:
        return None
    edits: dict[str, str] = st.session_state.gen_edits
    stale = run.fingerprint != current_fp
    sections = svc.merged_sections(run, edits)
    plain, preview = svc.render_resume(run, sections, st.session_state.gen_style)
    checks = svc.current_fact_checks(run, edits, st.session_state.resume_text, st.session_state.job_text)
    counts = svc.count_levels(checks)
    return ResumeState(
        run=run, sections=sections, plain=plain, preview=preview, checks=checks, counts=counts,
        flagged=counts["unsupported"] + counts["needs_review"],
        approved=not stale and st.session_state.gen_approved_hash == svc.content_hash(sections), stale=stale,
    )


def letter_state(current_fp: str) -> LetterState | None:
    run: svc.CoverLetterRun | None = st.session_state.letter_run
    if run is None:
        return None
    edits: dict[str, str] = st.session_state.letter_edits
    stale = svc.letter_is_stale(run, current_fp, _current_resume_sections())
    parts = svc.merged_letter_parts(run, edits)
    plain, preview = svc.render_letter(parts)
    checks = svc.current_letter_checks(run, edits, st.session_state.resume_text, st.session_state.job_text)
    counts = svc.count_levels(checks)
    return LetterState(
        run=run, parts=parts, plain=plain, preview=preview, checks=checks, counts=counts,
        flagged=counts["unsupported"] + counts["needs_review"],
        approved=not stale and st.session_state.letter_approved_hash == svc.content_hash(parts), stale=stale,
        words=svc.letter_word_count(parts),
    )


def _doc_status(state: ResumeState | LetterState | None) -> ui_assistant.DocStatus:
    if state is None:
        return ui_assistant.DocStatus()
    order = {"unsupported": 0, "needs_review": 1}
    flagged = sorted((c for c in state.checks if c.level in order), key=lambda c: order[c.level])
    return ui_assistant.DocStatus(
        exists=True, is_demo=state.run.is_demo, stale=state.stale, approved=state.approved,
        counts=dict(state.counts), flagged=tuple(flagged),
    )


def assistant_context(
    states: tuple[ResumeState | None, LetterState | None] | None = None,
) -> ui_assistant.AssistantContext:
    """A snapshot of this session for the assistant and the dashboard (data only)."""
    current_fp = current_fingerprint()
    rstate, lstate = states if states is not None else (resume_state(current_fp), letter_state(current_fp))
    run: svc.AnalysisRun | None = st.session_state.analysis_run
    return ui_assistant.AssistantContext(
        live=MODE.mode == "live",
        configured=MODE.mode == "live" and not problems,
        has_documents=bool(st.session_state.resume_text.strip() and st.session_state.job_text.strip()),
        result=run.result if run else None,
        analysis_demo=bool(run and run.is_demo),
        analysis_stale=bool(run and run.fingerprint != current_fp),
        resume=_doc_status(rstate),
        letter=_doc_status(lstate),
        generation_blocker=svc.generation_blocker(
            st.session_state.resume_text, st.session_state.job_text, run),
        letter_blocker=_letter_blocker(),
        exported=st.session_state.resume_pdf is not None or st.session_state.letter_pdf is not None,
    )


def verified_locations(state: ResumeState | None) -> set[str] | None:
    """Fact-check locations whose text comes from the original resume (found or reworded).

    None means "everything": the user approved this exact resume, confirming every statement.
    """
    if state is None:
        return set()
    if state.approved:
        return None
    return {c.location for c in state.checks if c.level in ("supported", "paraphrase")}


def verified_name(state: ResumeState | None) -> str:
    """The candidate's name, only when it was found word for word in the original resume."""
    if state is None or state.stale:
        return ""
    name = state.run.resume.contact.full_name or ""
    ok = {c.location for c in state.checks if c.level == "supported"}
    return name if "contact.full_name" in ok else ""


def initials(name: str) -> str:
    """Up to two initials, letters only (safe to show as a label)."""
    return "".join(word[0] for word in name.split() if word[:1].isalpha())[:2].upper()


# --- Assistant panel (sidebar) -----------------------------------------------------------
def render_assistant(ctx: ui_assistant.AssistantContext, settings: svc.Settings | None,
                     problems: list[str], pending: bool) -> None:
    with st.sidebar:
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.subheader("Assistant", anchor=False)
            st.button(
                "New session", key="reset_session", icon=":material/add:", on_click=reset_session,
                disabled=pending, help="Clear your documents, results, edits and this activity. Usage totals are kept.",
            )
        with st.chat_message("assistant", avatar=":material/explore:"):
            st.markdown(ui_assistant.welcome(ctx))

        # Latest replies sit right under the welcome message so they are visible without scrolling.
        log: list[dict[str, str]] = st.session_state.assistant_log
        if log:
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                label("Activity", "rai-label-activity")
                st.button("Clear", key="clear_activity", type="tertiary", icon=":material/close:",
                          on_click=clear_activity, disabled=pending)
            with st.container(height=380 if len(log) > 1 else "content", autoscroll=True):
                for entry in log:
                    with st.chat_message("user", avatar=":material/person:"):
                        st.markdown(entry["action"])
                    with st.chat_message("assistant", avatar=":material/explore:"):
                        st.markdown(entry["reply"])

        steps = ui_assistant.workflow_steps(ctx)
        done = sum(1 for *_, is_done in steps if is_done)
        upcoming = ui_assistant.next_step(ctx)
        label("Workflow", "rai-label-workflow")
        st.progress(done / len(steps), text=f"{done} of {len(steps)} steps complete")
        with st.container(key="rai-steps", gap="xsmall"):
            for i, (step, view, is_done) in enumerate(steps):
                icon = (":material/check_circle:" if is_done else
                        ":material/radio_button_checked:" if upcoming and step == upcoming[0] else
                        ":material/radio_button_unchecked:")
                st.button(step, key=f"step_{i}", icon=icon, type="tertiary", on_click=go, args=(view,),
                          disabled=pending, help=f"{'Done' if is_done else 'Not done yet'}. Opens {VIEWS[view]}.")

        label("Suggested actions", "rai-label-actions")
        with st.container(key="rai-actions", gap="xsmall"):
            for key, (text, icon, view) in ui_assistant.ACTIONS.items():
                st.button(text, key=f"assist_{key}", icon=icon, on_click=assist, args=(key,),
                          disabled=pending, width="stretch", help=f"Explains this from your session data and opens {VIEWS[view]}.")

        st.caption("The assistant explains your session's own results. It never calls an AI service.")

        label("Session", "rai-label-session")
        if MODE.mode != "live":
            st.badge("Public demo", icon=":material/public:", color="blue")
            st.caption("Hand-written sample results only. No AI requests, no cost, no PDF uploads.")
            if MODE.problems:
                render_bullets(list(MODE.problems))
        elif CONSENT in CONSENT_BLOCKED:
            st.badge("Beta: privacy consent needed" if CONSENT == "needed" else "Beta: privacy checks unavailable",
                     icon=":material/shield:", color="orange")
            render_bullets(problems)
            st.caption("The offline demo still works without it.")
        elif problems:
            st.badge("Private live mode: not configured", icon=":material/warning:", color="orange")
            render_bullets(problems)
            st.caption("The offline demo still works without an API key.")
        else:
            st.badge("Private live mode", icon=":material/check_circle:", color="green")
            model = settings.anthropic_model if settings and settings.anthropic_model else "Not set"
            st.caption(f"Model: `{model}`. Session spending limit: "
                       f"{format_cost(MODE.session_budget_usd)} (estimated, client-side).")
        analysis = svc.usage_summary(st.session_state.session_usage)
        generation = svc.usage_summary(st.session_state.generation_usage)
        letters = svc.usage_summary(st.session_state.letter_usage)
        summary = svc.usage_summary([
            *st.session_state.session_usage, *st.session_state.generation_usage,
            *st.session_state.letter_usage,
        ])
        st.metric("Estimated cost", format_cost(summary["cost_usd"]))
        st.caption(
            f"Analysis {format_cost(analysis['cost_usd'])} ({analysis['requests']} request(s)) · "
            f"Generation {format_cost(generation['cost_usd'])} ({generation['requests']} request(s)) · "
            f"Cover letter {format_cost(letters['cost_usd'])} ({letters['requests']} request(s))"
        )
        st.caption(
            f"{summary['requests']} API request(s), {summary['input_tokens']:,} input and "
            f"{summary['output_tokens']:,} output tokens. This browser session only; "
            "demo views are free."
        )
        with st.expander("Privacy", icon=":material/shield:"):
            if MODE.mode != "live":
                st.caption("This public demo sends nothing to any AI service and stores nothing. Text "
                           "you type stays in this browser session's memory and is cleared when you "
                           "reset or close the tab. Do not paste personal data into a public demo.")
            else:
                st.caption(
                    "Uploaded PDFs are read by ResumeAI itself (in a separate, resource-limited process) "
                    "and are never sent to Anthropic. Only the reviewed text is sent, and only when you "
                    "click Analyse resume, Generate tailored resume or Generate cover letter. PDFs are "
                    "created on this server with no API request. Documents, generated content and "
                    "prepared downloads stay in this session's memory, are not saved to disk or logged, "
                    "and are cleared when you reset or close the tab."
                )
        st.caption(f"Built by {CREATOR}")


# --- Invite-only beta: sign-in (Phase 11) -------------------------------------------------
SIGN_IN_PROVIDER = "google"   # [auth.google] in .streamlit/secrets.toml (never committed)


def current_viewer() -> app_mode.Viewer:
    """The signed-in visitor from Streamlit's OIDC sign-in, or anonymous.

    st.user comes from a cookie signed with the server's cookie secret, so a browser cannot
    forge it. Only `email` and `email_verified` are used; nothing is stored or logged.
    """
    try:
        user = st.user.to_dict()
    except Exception:  # noqa: BLE001 - sign-in not configured: treat as anonymous (fail safe)
        return app_mode.ANONYMOUS
    email = user.get("email")
    # Exact checks: signed in through OUR provider (not a header or another provider) with a real email.
    if (user.get("is_logged_in") is not True or user.get("provider") != SIGN_IN_PROVIDER
            or not isinstance(email, str) or not email.strip()):
        return app_mode.ANONYMOUS
    return app_mode.Viewer(email=email.strip(), email_verified=user.get("email_verified") is True)


def sign_in_configured() -> bool:
    """True when the [auth] secrets for the sign-in provider exist (names checked, not values)."""
    try:
        auth = st.secrets.get("auth")
        return bool(auth) and SIGN_IN_PROVIDER in auth
    except Exception:  # noqa: BLE001 - no secrets file at all
        return False


def _sign_in() -> None:
    st.login(SIGN_IN_PROVIDER)


def sign_out() -> None:
    """Clear this session's documents and results, then sign out (Streamlit starts a new session)."""
    _clear_session_content()
    st.session_state.pop("beta_consent", None)
    st.logout()


# --- Invite-only beta: privacy notice, consent and data deletion (Phase 11 step 3) -----------
CONSENT_BLOCKED = ("needed", "unavailable")
CONSENT_CHECKBOX_LABEL = (
    "I have read the privacy notice and agree that the text I submit is processed as described, "
    "including by Anthropic in the USA")


def _consent_marker(viewer: app_mode.Viewer) -> str:
    """Ties the cached consent to this viewer and notice version (a hash; session memory only)."""
    return svc.fingerprint((viewer.email or "").casefold(), privacy_notice.NOTICE_VERSION)


def _cache_consent(viewer: app_mode.Viewer, status: str) -> None:
    st.session_state.beta_consent = {
        "viewer": _consent_marker(viewer), "status": status,
        "version": privacy_notice.NOTICE_VERSION if status == "granted" else None,
    }


def consent_status() -> str:
    """"not_needed" | "granted" | "needed" | "unavailable" for this session.

    Only an invited, fully configured beta viewer is checked, and only once per session (cached in
    `beta_consent`), so a rerun never queries the database. The service layer re-checks before
    every paid request regardless.
    """
    if not (MODE.invited and settings is not None and not problems):
        return "not_needed"
    cached = st.session_state.get("beta_consent")
    if isinstance(cached, dict) and cached.get("viewer") == _consent_marker(VIEWER):
        return str(cached["status"])
    blocked = svc.consent_blocker(VIEWER)
    status = ("granted" if blocked is None else
              "needed" if blocked.title == svc.CONSENT_NEEDED_TITLE else "unavailable")
    _cache_consent(VIEWER, status)
    return status


def _forget_consent_if_refused(error: object) -> None:
    """A run refused for missing consent (e.g. withdrawn in another tab): drop the cached "granted"
    status so the consent panel is shown again on the next run."""
    if getattr(error, "title", None) == svc.CONSENT_NEEDED_TITLE:
        st.session_state.pop("beta_consent", None)


def agree_consent() -> None:
    if _busy() or not st.session_state.get("beta_consent_check"):
        return
    viewer = current_viewer()
    error = svc.record_consent(viewer)
    st.session_state.beta_privacy_error = error
    if error is None:
        _cache_consent(viewer, "granted")
        st.session_state.pop("beta_consent_check", None)
        st.session_state.notice = "Thank you: your consent was recorded. Live AI and PDF upload are on."


def retry_consent_check() -> None:
    st.session_state.pop("beta_consent", None)
    st.session_state.beta_privacy_error = None


def withdraw_consent() -> None:
    if _busy():
        return
    viewer = current_viewer()
    error = svc.withdraw_consent(viewer)
    st.session_state.beta_privacy_error = error
    if error is None:
        _cache_consent(viewer, "needed")
        st.session_state.notice = ("Consent withdrawn: live AI and PDF upload are off until you agree "
                                   "again. Use Delete my data to remove your records as well.")


def delete_my_data() -> None:
    """Delete the stored records, then clear this session and sign out. On failure change nothing."""
    if _busy() or not st.session_state.get("beta_delete_confirm"):
        return
    error = svc.delete_my_data(current_viewer())
    if error is not None:
        st.session_state.beta_privacy_error = error
        return
    _clear_session_content()
    for key in ("beta_consent", "beta_consent_check", "beta_delete_confirm"):
        st.session_state.pop(key, None)
    st.session_state.beta_privacy_error = None
    st.logout()


def privacy_markdown() -> str:
    return svc.privacy_notice_markdown(MODE)


def render_privacy_error() -> None:
    error: svc.UserError | None = st.session_state.beta_privacy_error
    if error is not None:
        st.error(esc(error.message), title=error.title, icon=":material/error:")


def render_consent_panel(pending: bool) -> None:
    """Above the workspace, for an invited viewer without a consent to the current notice."""
    if CONSENT not in CONSENT_BLOCKED:
        return
    with st.container(border=True, key="rai-consent"):
        st.subheader("Privacy notice and consent", anchor=False)
        if CONSENT == "unavailable":
            st.error("Your privacy consent could not be checked right now, so live AI and PDF upload "
                     "stay off. Nothing was sent to Anthropic.", title=svc.PRIVACY_DOWN_TITLE,
                     icon=":material/error:")
            st.button("Try again", key="beta_consent_retry", icon=":material/refresh:",
                      on_click=retry_consent_check, disabled=pending)
            return
        st.markdown(esc(privacy_notice.summary_sentence()))
        with st.expander("Read the privacy notice", icon=":material/shield:"):
            st.markdown(privacy_markdown())
        render_privacy_error()
        st.checkbox(CONSENT_CHECKBOX_LABEL, key="beta_consent_check", disabled=pending)
        st.button("Agree and continue", key="beta_consent_agree", type="primary",
                  icon=":material/check:", on_click=agree_consent,
                  disabled=pending or not st.session_state.get("beta_consent_check"))
        st.caption("You can withdraw your consent or delete your data at any time from the Account menu.")


def render_privacy_account(pending: bool) -> None:
    """Account menu (invited): read the notice, withdraw consent, delete my data."""
    st.markdown("**Privacy**")
    with st.expander("Privacy notice", icon=":material/shield:"):
        st.markdown(privacy_markdown())
    render_privacy_error()
    st.button("Withdraw consent", key="beta_withdraw_consent", icon=":material/block:",
              on_click=withdraw_consent, disabled=pending or CONSENT != "granted",
              help="Live AI and PDF upload stop until you agree again.")
    st.checkbox("I understand: delete my consent record, unlink my spending records, clear this "
                "session and sign me out", key="beta_delete_confirm", disabled=pending)
    st.button("Delete my data", key="beta_delete_data", icon=":material/delete:", on_click=delete_my_data,
              disabled=pending or not st.session_state.get("beta_delete_confirm"))


def render_beta_account() -> None:
    """Sign-in / sign-out controls for the invite-only beta (header bar)."""
    if not VIEWER.signed_in:
        st.button("Sign in", key="beta_sign_in", icon=":material/login:", on_click=_sign_in,
                  disabled=not sign_in_configured(),
                  help=("Invited beta users: sign in with Google to use live AI." if sign_in_configured()
                        else "Sign-in is not configured on this server."))
        return
    with st.popover("Account", icon=":material/account_circle:", key="beta_account"):
        st.caption(f"Signed in as {svc.escape_markdown(VIEWER.email or '')}")
        if MODE.invited:
            st.caption("You are on the beta invite list: live AI is on for you.")
            st.caption(f"Beta spending limits: \\${MODE.user_daily_limit_usd:.2f} per user per day and "
                       f"\\${MODE.global_monthly_limit_usd:.2f} per month for all beta users together "
                       "(UTC). Requests that could go over a limit are not sent.")
            render_privacy_account(_busy())
        elif not VIEWER.email_verified:
            st.caption("Your sign-in provider has not verified this email address, so live AI stays off.")
        else:
            st.caption("This account is not on the beta invite list, so you get the free demo. "
                       "Ask the ResumeAI owner for an invitation.")
        st.button("Sign out", key="beta_sign_out", icon=":material/logout:", on_click=sign_out,
                  help="Clears this session's documents and results, then signs you out.")


# --- Header bar and workspace navigation ---------------------------------------------------
def render_topbar(settings: svc.Settings | None, problems: list[str], pending: bool) -> None:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute",
                      key="rai-topbar"):
        with st.container(horizontal=True, vertical_alignment="center", width="content", key="rai-brand"):
            st.title("ResumeAI", anchor=False)
        with st.container(horizontal=True, vertical_alignment="center", width="content", gap="small"):
            if MODE.is_beta:
                render_beta_account()
            if MODE.mode != "live":
                st.badge("Public demo", icon=":material/public:", color="green")
            elif MODE.is_beta and not problems:
                st.badge("Beta", icon=":material/lock:", color="green")
            elif problems:
                st.badge("Private workspace · not configured", icon=":material/warning:", color="orange")
            else:
                st.badge("Private workspace", icon=":material/lock:", color="green")
            with st.popover("Settings", icon=":material/settings:", disabled=pending):
                render_settings(settings, problems)


def render_settings(settings: svc.Settings | None, problems: list[str]) -> None:
    st.markdown("**Mode**")
    if MODE.mode != "live" and MODE.is_beta:
        st.caption("Public demo: fictional sample documents and hand-written results. "
                   + app_mode.BETA_DEMO_REASON)
    elif MODE.mode != "live":
        st.caption("Public demo: fictional sample documents and hand-written results. Live AI and PDF "
                   "upload are available only when you run ResumeAI privately with your own API key.")
    elif problems:
        st.caption("Private live mode, but the API is not configured. See Session in the assistant panel.")
    else:
        model = settings.anthropic_model if settings and settings.anthropic_model else "Not set"
        st.caption(f"Private live mode with `{model}`. Spending limit for this browser session: "
                   f"{format_cost(MODE.session_budget_usd)}, of which {format_cost(_session_spent())} is used "
                   "(estimates; the Anthropic Console shows billing).")
    st.markdown("**Appearance**")
    st.caption("Switch between light, dark and your system setting from the app menu (⋮, top right).")
    st.markdown("**Your data**")
    st.caption("Everything stays in this browser tab's session and is cleared by New session or by "
               "closing the tab. Nothing is saved to disk.")
    if MODE.source_url:
        st.markdown(f"[Source code]({MODE.source_url}) · {app_mode.LICENCE_NAME}")


def render_navrow(state: ResumeState | None, pending: bool) -> None:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute",
                      key="rai-navrow"):
        st.segmented_control(
            "Workspace section", list(VIEWS), format_func=VIEWS.get, key="view", required=True,
            disabled=pending, label_visibility="collapsed",
        )
        name = verified_name(state)
        with st.container(key="rai-avatar", width="content"):
            with st.popover(initials(name) or "", icon=None if name else ":material/person:",
                            disabled=pending, help="Profile"):
                if name:
                    st.markdown(f"**{esc(name)}**")
                    st.caption("Name found word for word in your resume.")
                else:
                    st.caption("No verified name yet. It appears after a tailored resume is generated "
                               "and the name is found word for word in your resume.")
                st.button("Open profile", key="avatar_profile", icon=":material/badge:", on_click=go,
                          args=("profile",), disabled=pending)


def render_pending_banner() -> None:
    if st.session_state.pending:
        text = "Analysing your documents (one request). This can take up to a minute."
    elif st.session_state.gen_pending:
        text = "Writing your tailored resume (two requests, one after the other). Usually 15-40 seconds."
    elif st.session_state.letter_pending:
        text = "Writing your cover letter (one request). Usually 10-20 seconds."
    else:
        return
    st.caption(f":material/progress_activity: {text} Every control is paused until it finishes.")


# --- Charts --------------------------------------------------------------------------------
def render_score_ring(score: int, *, key: str, height: int = 180) -> None:
    """The overall job-fit estimate as a ring (0-100).

    ECharts `media` rules shrink the number and drop the "out of 100" label when the chart is
    narrow, so the text never overlaps the ring (the alt text still gives the full value).
    """
    st.echarts_chart(
        {
            "baseOption": {"series": [{
                "type": "gauge", "startAngle": 90, "endAngle": -270, "min": 0, "max": 100, "radius": "90%",
                "pointer": {"show": False},
                "progress": {"show": True, "roundCap": True, "width": 12, "itemStyle": {"color": "#36785B"}},
                "axisLine": {"lineStyle": {"width": 12, "color": [[1, "rgba(124, 133, 143, 0.2)"]]}},
                "splitLine": {"show": False}, "axisTick": {"show": False}, "axisLabel": {"show": False},
                "title": {"show": True, "offsetCenter": [0, "30%"], "fontSize": 12},
                "detail": {"offsetCenter": [0, "-4%"], "fontSize": 32, "fontWeight": 600, "formatter": "{value}"},
                "data": [{"value": score, "name": "out of 100"}],
            }]},
            "media": [
                {"query": {"maxWidth": 170}, "option": {"series": [{
                    "progress": {"width": 8}, "axisLine": {"lineStyle": {"width": 8}},
                    "title": {"show": False}, "detail": {"offsetCenter": [0, 0], "fontSize": 22},
                }]}},
            ],
        },
        height=height, key=key, alt=f"Job-fit estimate: {score} out of 100",
    )


def render_score_chart(result: MatchResult) -> None:
    """Category scores as horizontal bars, with the overall estimate as a reference line."""
    breakdown = result.analysis.score_breakdown
    weights = effective_weights(breakdown.applicable_categories())
    rows = [
        {"Category": f"{CATEGORY_LABELS[name]} · {weights[name]:.0%}", "Score": getattr(breakdown, name).score}
        for name in reversed(list(SCORE_WEIGHTS)) if getattr(breakdown, name).applicable
    ]
    excluded = [CATEGORY_LABELS[n] for n in SCORE_WEIGHTS if not getattr(breakdown, n).applicable]
    st.echarts_chart(
        {
            "grid": {"left": 8, "right": 32, "top": 30, "bottom": 8, "containLabel": True},
            "tooltip": {"trigger": "axis", "valueFormatter": "%d / 100"},
            "dataset": {"source": pd.DataFrame(rows)},
            "xAxis": {"type": "value", "min": 0, "max": 100, "interval": 25},
            "yAxis": {"type": "category"},
            "series": [{
                "type": "bar", "name": "Score", "barMaxWidth": 20,
                "itemStyle": {"color": "#36785B", "borderRadius": [0, 4, 4, 0]},
                "encode": {"x": "Score", "y": "Category"},
                "label": {"show": True, "position": "right", "formatter": "{@Score}"},
                "markLine": {"symbol": "none", "data": [{"xAxis": result.final_score}],
                             "lineStyle": {"color": "#C08A2E", "type": "dashed"},
                             "label": {"formatter": f"Overall {result.final_score}", "position": "end"}},
            }],
        },
        height=82 + 44 * len(rows), key="score_chart",
        alt=(f"Category scores behind the job-fit estimate of {result.final_score}: "
             + ", ".join(f"{r['Category'].split(' · ')[0]} {r['Score']}" for r in reversed(rows))),
    )
    caption = "Bar labels show each category's effective weight in the estimate."
    if excluded:
        caption += f" Not applicable, so excluded: {', '.join(excluded)}."
    st.caption(caption)


# --- Dashboard ---------------------------------------------------------------------------------
def session_events(rstate: ResumeState | None, lstate: LetterState | None) -> list[tuple[str, str]]:
    """(icon, text) for what happened in this session, taken from session state only."""
    events: list[tuple[str, str]] = []
    run: svc.AnalysisRun | None = st.session_state.analysis_run
    if run is not None:
        if run.is_demo:
            events.append((":material/visibility:", f"Example analysis loaded · estimate {run.result.final_score}"))
        else:
            when = f" at {run.usage[-1].timestamp:%H:%M} UTC" if run.usage else ""
            events.append((":material/query_stats:", f"Analysis completed{when} · estimate {run.result.final_score}"))
    for state, name in ((rstate, "Tailored resume"), (lstate, "Cover letter")):
        if state is None:
            continue
        made = "example loaded" if state.run.is_demo else f"generated ({len(state.run.usage)} request(s))"
        events.append((":material/description:", f"{name} {made}"))
        if state.approved:
            events.append((":material/verified:", f"{name} approved by you"))
    if st.session_state.resume_pdf is not None:
        events.append((":material/picture_as_pdf:", "Resume PDF prepared"))
    if st.session_state.letter_pdf is not None:
        events.append((":material/picture_as_pdf:", "Cover letter PDF prepared"))
    return events


def status_card(key: str, title: str, status: str, detail: str, view: str, pending: bool) -> None:
    with st.container(border=True, key=key, height="stretch"):
        st.caption(title)
        st.markdown(f"**{status}**")
        st.caption(detail)
        st.button(f"Open {VIEWS[view]}", key=f"open-{key}", type="tertiary", icon=":material/arrow_forward:",
                  on_click=go, args=(view,), disabled=pending)


def render_dashboard(ctx: ui_assistant.AssistantContext, rstate: ResumeState | None,
                     lstate: LetterState | None, pending: bool) -> None:
    result = ctx.result
    name = verified_name(rstate)
    with st.container(horizontal=True, vertical_alignment="bottom", horizontal_alignment="distribute"):
        with st.container(width="content"):
            st.header(f"Hello, {esc(name.split()[0])}" if name else "Your career workspace", anchor=False)
            if lstate is not None and lstate.run.letter.target_role:
                letter = lstate.run.letter
                role = f"Target role: **{esc(letter.target_role)}**"
                if letter.employer_name:
                    role += f" at {esc(letter.employer_name)}"
                st.markdown(role + " (from the job description)")
            elif result is not None:
                st.caption("Matched against the job description in Job Match.")
            else:
                st.caption("Start in Job Match with a resume and a job description.")
        upcoming = ui_assistant.next_step(ctx)
        if upcoming:
            st.button(f"Next: {upcoming[0]}", key="dash_next", type="primary", icon=":material/arrow_forward:",
                      on_click=go, args=(upcoming[1],), disabled=pending)


    # A wrapping row (not st.columns): the score card and the status cards stack when the
    # workspace is narrow, e.g. on a tablet with the assistant panel open (ui_style.py).
    with st.container(horizontal=True, gap="medium", key="rai-dash-row"):
        with st.container(key="rai-dash-score", height="stretch"):
            with st.container(border=True, key="rai-card-mint", height="stretch"):
                st.caption("Latest job match")
                if result is None:
                    st.markdown("**Not analysed yet**")
                    st.caption("Your job-fit estimate appears here after an analysis. Nothing is estimated before that.")
                    st.button("Open Job Match", key="dash_match_empty", icon=":material/arrow_forward:",
                              on_click=go, args=("job-match",), disabled=pending)
                else:
                    render_score_ring(result.final_score, key="ring_dashboard", height=190)
                    analysis = result.analysis
                    st.caption(f"{len(analysis.matched_skills)} matched · {len(analysis.missing_skills)} not "
                               "evidenced · custom estimate, not an ATS score"
                               + (" · out of date" if ctx.analysis_stale else ""))
                    st.button("Explain this score", key="dash_explain", icon=":material/donut_large:",
                              on_click=assist, args=("score",), disabled=pending)
        with st.container(key="rai-dash-cards"):
            steps = ui_assistant.workflow_steps(ctx)
            done = sum(1 for *_, is_done in steps if is_done)
            with st.grid(2, gap="medium"):
                status_card("rai-card-lavender", "Tailored resume", ctx.resume.label,
                            (f"{ctx.resume.flagged_count} flagged item(s) · {svc.STYLE_LABELS[st.session_state.gen_style]}"
                             if ctx.resume.exists else "Written from your resume after an analysis."),
                            "resume", pending)
                status_card("rai-card-yellow", "Cover letter", ctx.letter.label,
                            (f"{lstate.words} words · {ctx.letter.flagged_count} flagged item(s)" if lstate
                             else "Needs an approved tailored resume first."), "letter", pending)
                with st.container(border=True, key="rai-card-blue", height="stretch"):
                    st.caption("Workflow")
                    st.markdown(f"**{done} of {len(steps)} steps complete**")
                    st.markdown(" ".join(":material/check_circle:" if is_done else ":gray[:material/radio_button_unchecked:]"
                                         for *_, is_done in steps))
                    st.caption(f"Next: {upcoming[0].lower()}." if upcoming else "All steps are complete.")
                evidence_errors = len(result.evidence_errors) if result else 0
                status_card(
                    "rai-panel-evidence", "Evidence checks",
                    ("Not run yet" if result is None else
                     f"{evidence_errors} quote(s) not found" if evidence_errors else "All quotes found"),
                    ("Every cited quote is compared with your documents." if result is None else
                     "Quotes exist in your documents; that does not prove a claim is accurate."),
                    "review", pending,
                )

    skills_col, activity_col = st.columns([7, 5], gap="medium")
    with skills_col:
        with st.container(border=True, key="rai-panel-skills", height="stretch"):
            st.subheader("Skills overview", anchor=False)
            if result is None:
                st.caption("Matched and missing qualifications appear here after an analysis.")
            else:
                matched = list(dict.fromkeys(m.skill for m in result.analysis.matched_skills))
                st.caption(f"Evidenced in your resume ({len(matched)})")
                st.markdown(" ".join(f":green-badge[{esc(s)}]" for s in matched) or "None")
                missing = result.analysis.missing_skills
                st.caption(f"Not evidenced ({len(missing)})")
                st.markdown(" ".join(
                    f":orange-badge[{esc(m.skill)} · {m.importance}]" for m in missing) or "None")
                st.caption("Not evidenced means the resume does not show it, not that you lack the skill.")
    with activity_col:
        with st.container(border=True, key="rai-panel-activity", height="stretch"):
            st.subheader("Session activity", anchor=False)
            events = session_events(rstate, lstate)
            if not events:
                st.caption("Nothing has happened in this session yet.")
            for icon, text in events:
                st.markdown(f"{icon} {text}")


# --- Profile ----------------------------------------------------------------------------------
def render_profile(ctx: ui_assistant.AssistantContext, rstate: ResumeState | None, pending: bool) -> None:
    usable = rstate if rstate is not None and not rstate.stale else None
    ok = verified_locations(usable)

    def shown(location: str) -> bool:
        return ok is None or location in ok

    name = verified_name(usable)
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        with st.container(key="rai-avatar-lg", width="content"):
            st.markdown(initials(name) or ":material/person:")
        with st.container():
            st.header(esc(name) if name else "Candidate profile", anchor=False)
            if usable is None:
                st.caption("Built only from facts in your resume. It fills in after a tailored resume is generated.")
            else:
                resume = usable.run.resume
                if resume.headline and ok is None:
                    st.markdown(esc(resume.headline))
                contact = resume.contact
                details = [v for loc, v in (("contact.location", contact.location), ("contact.email", contact.email),
                                            ("contact.phone", contact.phone)) if v and shown(loc)]
                details += [link for i, link in enumerate(contact.links) if shown(f"contact.links[{i}]")]
                if details:
                    st.caption(" · ".join(esc(d) for d in details))

    if usable is None:
        with st.container(border=True):
            st.markdown("**No profile details yet**")
            st.caption("ResumeAI reads your name, roles and education only through the checked tailored-resume "
                       "step and never fills in missing details. Generate a tailored resume, or in the public "
                       "demo choose View offline demo in Job Match.")
            st.button("Open Resume Builder", key="profile_open_builder", icon=":material/arrow_forward:",
                      on_click=go, args=("resume",), disabled=pending)
    main_col, side_col = st.columns([7, 5], gap="medium")
    with main_col:
        if usable is not None:
            render_profile_sections(usable, shown, pending)
    with side_col:
        if usable is not None:
            render_profile_skill_groups(usable, shown)
        if ctx.result is not None:
            render_profile_skills(ctx.result, pending)
    if usable is not None:
        st.caption(
            "Shown: facts found word for word in your resume and sentences reworded from it. Anything "
            "unverified stays hidden until you approve the tailored resume. "
            + ("You approved this resume, so all of it is shown." if ok is None else ""))


def render_profile_sections(state: ResumeState, shown, pending: bool) -> None:
    resume = state.run.resume
    if resume.summary and resume.summary.text and shown("summary"):
        with st.expander("Professional summary", expanded=True, icon=":material/notes:", key="profile_exp_summary"):
            st.markdown(esc(resume.summary.text))
    roles = [(i, e) for i, e in enumerate(resume.experience)
             if shown(f"experience[{i}].job_title") and shown(f"experience[{i}].employer")]
    if roles:
        with st.expander(f"Work experience ({len(roles)})", expanded=True, icon=":material/work_history:",
                         key="profile_exp_work"):
            for i, entry in roles:
                with st.container(key=f"rai-tl-{i}"):
                    st.markdown(f"**{esc(entry.job_title)}** · {esc(entry.employer)}")
                    meta = [d for loc, d in ((f"experience[{i}].start_date", entry.start_date),
                                             (f"experience[{i}].end_date", entry.end_date)) if d and shown(loc)]
                    if meta:
                        st.caption(" – ".join(esc(d) for d in meta))
                    bullets = [b.text for j, b in enumerate(entry.bullets) if shown(f"experience[{i}].bullets[{j}]")]
                    if bullets:
                        render_bullets(bullets)
    projects = [(i, p) for i, p in enumerate(resume.projects) if shown(f"projects[{i}].name")]
    if projects:
        with st.expander(f"Projects ({len(projects)})", icon=":material/folder_open:", key="profile_exp_projects"):
            for i, project in projects:
                context = f" · {esc(project.context)}" if project.context and shown(f"projects[{i}].context") else ""
                st.markdown(f"**{esc(project.name)}**{context}")
                render_bullets([b.text for j, b in enumerate(project.bullets) if shown(f"projects[{i}].bullets[{j}]")])
    schools = [(i, e) for i, e in enumerate(resume.education)
               if shown(f"education[{i}].qualification") and shown(f"education[{i}].institution")]
    if schools:
        with st.expander(f"Education ({len(schools)})", expanded=True, icon=":material/school:", key="profile_exp_edu"):
            for i, entry in schools:
                dates = f"  \n:gray[{esc(entry.dates)}]" if entry.dates and shown(f"education[{i}].dates") else ""
                st.markdown(f"**{esc(entry.qualification)}** · {esc(entry.institution)}{dates}")
    certifications = [(i, c) for i, c in enumerate(resume.certifications) if shown(f"certifications[{i}].name")]
    with st.expander(f"Certifications ({len(certifications)})", icon=":material/workspace_premium:",
                     key="profile_exp_certs"):
        if certifications:
            render_bullets([c.name + (f", {c.issuer}" if c.issuer else "") for _, c in certifications])
        else:
            st.caption("No certifications in your resume.")
    st.button("Edit in Resume Builder", key="profile_edit", icon=":material/edit:", on_click=go,
              args=("resume",), disabled=pending,
              help="Profile details come from the tailored resume; edit them there.")


def render_profile_skill_groups(state: ResumeState, shown) -> None:
    groups = []
    for g, group in enumerate(state.run.resume.skill_groups):
        skills = [s for k, s in enumerate(group.skills) if shown(f"skill_groups[{g}].skills[{k}]")]
        if skills:
            groups.append((group.category, skills))
    if not groups:
        return
    with st.container(border=True, key="rai-panel-tech"):
        st.subheader("Technical skills", anchor=False)
        for category, skills in groups:
            st.caption(esc(category))
            st.markdown(" ".join(f":gray-badge[{esc(s)}]" for s in skills))


def render_profile_skills(result: MatchResult, busy: bool) -> None:
    """Evidenced qualifications; selecting one shows its resume quote and the requirement."""
    with st.container(border=True, key="rai-panel-evidenced"):
        st.subheader("Evidenced for this job", anchor=False)
        matched = result.analysis.matched_skills
        names = list(dict.fromkeys(m.skill for m in matched))
        if not names:
            st.caption("No job qualifications were evidenced in the resume.")
            return
        choice = st.pills(
            "Select a qualification to see its evidence", names, key="profile_skill", format_func=esc,
            disabled=busy, wrap=True,
        )
        item = next((m for m in matched if m.skill == choice), None)
        if item is None:
            st.caption("The quote from your resume and the job requirement appear here.")
            return
        st.caption("Resume evidence")
        st.markdown(f"“{esc(item.resume_evidence)}”")
        st.caption(f"Job requirement: {esc(item.job_requirement)}")


# --- Job Match: results ---------------------------------------------------------------------
def render_category(name: str, category: CategoryScore, weights: dict[str, float]) -> None:
    with st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{CATEGORY_LABELS[name]}**")
            if category.applicable:
                band = svc.score_band(category.score)
                st.badge(band, color=BAND_COLORS[band])
            else:
                st.badge("Not applicable", icon=":material/block:", color="gray")
        if category.applicable:
            st.progress(category.score / 100, text=f"{category.score} / 100")
            st.caption(
                f"Weight {SCORE_WEIGHTS[name]:.0%} · effective weight {weights[name]:.1%}"
            )
        else:
            st.progress(0.0, text="Excluded from the final score")
            st.caption(
                f"Weight {SCORE_WEIGHTS[name]:.0%} · redistributed: the job description "
                "states nothing to assess here"
            )
        st.markdown(esc(category.explanation))
        if category.evidence:
            with st.expander(f"Supporting evidence ({len(category.evidence)})"):
                render_bullets(category.evidence)
        elif category.applicable:
            st.caption("No supporting evidence quoted from the resume.")


def render_overview(result: MatchResult) -> None:
    breakdown = result.analysis.score_breakdown
    weights = effective_weights(breakdown.applicable_categories())
    render_score_chart(result)
    st.caption(
        "The final estimate is the weighted average of the applicable categories. "
        "A category the job description does not cover is excluded and its weight is "
        "shared among the others, so it never counts as a failure."
    )
    names = list(SCORE_WEIGHTS)
    for row in (names[:2], names[2:]):
        for column, name in zip(st.columns(2), row):
            with column:
                render_category(name, getattr(breakdown, name), weights)


def render_missing(items: list, empty_text: str, prefix: str) -> None:
    if not items:
        st.caption(empty_text)
        return
    for i, item in enumerate(items):
        with st.container(border=True, key=f"rai-missing-{prefix}-{i}"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{esc(item.skill)}**")
                st.badge("Required" if item.importance == "required" else "Preferred",
                         color="orange" if item.importance == "required" else "gray")
            st.caption(f"Job requirement: {esc(item.job_requirement)}")
            st.markdown(esc(item.explanation))
            st.markdown(f":material/lightbulb: {esc(item.recommendation)}")


def render_skills(result: MatchResult) -> None:
    analysis = result.analysis
    st.subheader(f"Matched qualifications ({len(analysis.matched_skills)})", anchor=False)
    if analysis.matched_skills:
        st.caption("Open one to see the quote from your resume and the job requirement it meets.")
        for i, match in enumerate(analysis.matched_skills):
            with st.expander(esc(match.skill), icon=":material/check_circle:", key=f"match_exp_{i}"):
                st.caption("Resume evidence")
                st.markdown(f"“{esc(match.resume_evidence)}”")
                st.caption("Job requirement")
                st.markdown(esc(match.job_requirement))
    else:
        st.caption("No job qualifications were evidenced in the resume.")

    st.caption(
        "Missing means not evidenced in this resume. It does not mean you lack the skill: "
        "if you have it, consider showing it honestly."
    )
    required = [m for m in analysis.missing_skills if m.importance == "required"]
    preferred = [m for m in analysis.missing_skills if m.importance == "preferred"]
    st.subheader(f"Missing required qualifications ({len(required)})", anchor=False)
    render_missing(required, "None: every required qualification is evidenced.", "required")
    st.subheader(f"Missing preferred qualifications ({len(preferred)})", anchor=False)
    render_missing(preferred, "None: every preferred qualification is evidenced.", "preferred")


def render_rewrites(result: MatchResult) -> None:
    st.warning(
        "Use a rewrite only if every detail in it is true. Suggestions are generated by AI "
        "and may overstate or misread your experience.",
        title="Verify before you accept",
        icon=":material/fact_check:",
    )
    rewrites = result.analysis.suggested_rewrites
    if not rewrites:
        st.caption("No rewrites were suggested.")
    for i, rewrite in enumerate(rewrites):
        with st.container(border=True):
            original_col, improved_col = st.columns(2)
            with original_col:
                st.caption("Original")
                st.markdown(esc(rewrite.original))
            with improved_col:
                st.caption("Suggested")
                st.markdown(esc(rewrite.improved))
            st.caption(f"Why: {esc(rewrite.explanation)}")
            for issue in result.evidence_issues:
                if issue.location.startswith(f"suggested_rewrites[{i}]"):
                    st.warning(esc(issue.message), icon=":material/warning:")


def render_recommendations(result: MatchResult) -> None:
    recommendations = result.analysis.recommendations
    if not recommendations:
        st.caption("No recommendations were returned.")
        return
    st.markdown("\n".join(f"{i}. {esc(text)}" for i, text in enumerate(recommendations, 1)))


def render_evidence(result: MatchResult) -> None:
    errors, warnings = result.evidence_errors, result.evidence_warnings
    if errors:
        st.error(
            "These quotes were not found in your documents, so the related claims are "
            "unsupported. Do not rely on them without checking.\n\n"
            + "\n".join(f"- `{issue.location}`: {esc(issue.message)}" for issue in errors),
            title=f"{len(errors)} unverified claim(s)",
            icon=":material/error:",
        )
    if warnings:
        st.warning(
            "\n".join(f"- `{issue.location}`: {esc(issue.message)}" for issue in warnings),
            title=f"{len(warnings)} warning(s) to review",
            icon=":material/warning:",
        )
    if not errors and not warnings:
        st.success(
            "Every quote cited in the analysis was found in your documents.",
            title="All quotes found",
            icon=":material/check_circle:",
        )
    st.caption(
        "Quote checks confirm that cited text exists in your documents. They do not prove "
        "that a claim is accurate or relevant, and they cannot check whether the resume "
        "itself is truthful."
    )


def render_usage(run: svc.AnalysisRun, settings: svc.Settings | None) -> None:
    if run.is_demo:
        st.info(
            "This is the offline demo: no API request was made, so this analysis has no "
            "token usage and no cost. Your session totals are unchanged.",
            title="No API usage",
            icon=":material/money_off:",
        )
    else:
        st.markdown("**This analysis**")
        with st.container(horizontal=True):
            st.metric("Model", run.model or "Unknown", border=True)
            st.metric("API requests", len(run.usage), border=True)
            st.metric("Input tokens", f"{run.input_tokens:,}", border=True)
            st.metric("Output tokens", f"{run.output_tokens:,}", border=True)
            st.metric("Estimated cost", format_cost(run.cost_usd), border=True)
        st.dataframe(
            [
                {"Time (UTC)": r.timestamp.strftime("%H:%M:%S"), "Input tokens": r.input_tokens,
                 "Output tokens": r.output_tokens, "Estimated cost ($)": round(r.estimated_cost_usd, 6),
                 "Stop reason": r.stop_reason}
                for r in run.usage
            ],
            hide_index=True,
            alt="Token usage and estimated cost of each API request in this analysis",
        )

    session = svc.usage_summary(st.session_state.session_usage)
    generation = svc.usage_summary(st.session_state.generation_usage)
    letters = svc.usage_summary(st.session_state.letter_usage)
    st.markdown("**This browser session**")
    st.caption(
        f"Analysis: {session['requests']} request(s) · {session['input_tokens']:,} input and "
        f"{session['output_tokens']:,} output tokens · estimated {format_cost(session['cost_usd'])}. "
        f"Generation: {generation['requests']} request(s) · estimated "
        f"{format_cost(generation['cost_usd'])}. Cover letter: {letters['requests']} request(s) · "
        f"estimated {format_cost(letters['cost_usd'])}. Total: "
        f"{format_cost(session['cost_usd'] + generation['cost_usd'] + letters['cost_usd'])}. "
        "Includes failed attempts that were still billed."
    )
    if settings:
        st.caption(
            f"Estimates use ${settings.pricing.input_per_mtok:g} / ${settings.pricing.output_per_mtok:g} "
            "per million input / output tokens. The Anthropic Console shows actual billing."
        )


def render_results(run: svc.AnalysisRun, current_fingerprint: str, settings: svc.Settings | None) -> None:
    result = run.result
    analysis = result.analysis
    st.subheader("Match results", anchor=False)

    if run.is_demo:
        st.info(
            "You are viewing a hand-written example analysis of the fictional sample documents. "
            "It is not a live result from Claude, and no API request was made.",
            title="Offline demo",
            icon=":material/visibility:",
        )
    if run.fingerprint != current_fingerprint:
        st.warning(
            "The documents have changed since this analysis. Click Analyse resume to analyse "
            "the current version.",
            title="Results are out of date",
            icon=":material/history:",
        )
    if result.evidence_errors:
        st.error(
            f"{len(result.evidence_errors)} quoted claim(s) could not be found in your documents. "
            "Review the Evidence tab before relying on this analysis.",
            title="Analysis not fully verified",
            icon=":material/error:",
        )

    required_missing = sum(1 for m in analysis.missing_skills if m.importance == "required")
    ring_col, summary_col = st.columns([4, 8], gap="medium")
    with ring_col:
        with st.container(border=True, key="rai-card-mint-match", height="stretch"):
            render_score_ring(result.final_score, key="ring_match", height=180)
    with summary_col:
        with st.grid(4):
            st.metric("Job-fit estimate", f"{result.final_score} / 100", help=SCORE_DISCLAIMER,
                      border=True, height="stretch")
            st.metric("Matched qualifications", len(analysis.matched_skills), border=True, height="stretch")
            st.metric("Missing qualifications", len(analysis.missing_skills), border=True, height="stretch",
                      help=f"{required_missing} required, "
                           f"{len(analysis.missing_skills) - required_missing} preferred")
            st.metric("Suggested rewrites", len(analysis.suggested_rewrites), border=True, height="stretch")
        st.caption(SCORE_DISCLAIMER)
        st.markdown(esc(analysis.summary))

    issue_count = len(result.evidence_issues)
    overview, skills, rewrites, recommendations, evidence, usage = st.tabs([
        ":material/bar_chart: Score breakdown",
        ":material/checklist: Skills",
        ":material/edit_note: Resume improvements",
        ":material/lightbulb: Recommendations",
        f":material/fact_check: Evidence ({issue_count})",
        ":material/payments: API usage",
    ])
    with overview:
        render_overview(result)
    with skills:
        render_skills(result)
    with rewrites:
        render_rewrites(result)
    with recommendations:
        render_recommendations(result)
    with evidence:
        render_evidence(result)
    with usage:
        render_usage(run, settings)


def render_job_match(settings: svc.Settings | None, problems: list[str], pending: bool, current_fp: str) -> None:
    view_heading("Job Match", "Compare your resume with a job description. Every finding is tied to a "
                              "quoted line from your resume, and the score is calculated in Python.")
    if MODE.mode != "live":
        st.info(
            "This public demo makes **no AI requests**. Click **View offline demo** to "
            "explore a complete, hand-written example (analysis, tailored resume and cover letter) for a "
            "fictional candidate: edit it, see the fact checks update, approve it and download PDF or TXT "
            "files. The sample results are illustrative examples, not live Claude output. "
            + ("Live AI and PDF upload are for invited beta users: sign in with the Google account you "
               "were invited with. " if MODE.is_beta else
               "PDF upload and live AI are available only when you run ResumeAI privately with your own "
               "API key (see the README). ")
            + "The resume and job description are fixed fictional samples; please do not type "
            "personal information.",
            title="Public demo mode", icon=":material/public:",
        )
    if MODE.mode == "live":
        st.caption(
            ":material/lock: Uploaded PDFs are read locally by ResumeAI (on your computer when you run "
            "it yourself) and the file is never sent anywhere. When you click **Analyse resume**, the "
            "reviewed resume text and the job description are sent to Anthropic and processed by "
            "Claude Sonnet 5.5. Do not include information you are not comfortable sharing. "
            "**View offline demo** sends nothing."
        )
    resume_col, job_col = st.columns(2, gap="medium")
    with resume_col:
        if MODE.mode == "live":
            st.segmented_control(
                "Resume input", [PASTE, UPLOAD], key="resume_source", required=True,
                on_change=change_source, disabled=pending or CONSENT in CONSENT_BLOCKED,
            )
        else:
            st.session_state.resume_source = PASTE
            st.caption(":material/lock: In the public demo the documents are fixed fictional samples "
                       "(read-only). PDF upload and your own documents are available only when you run "
                       "ResumeAI privately.")
        if MODE.mode == "live" and st.session_state.resume_source == UPLOAD:
            st.file_uploader(
                "Resume PDF", type="pdf", key=uploader_key(), on_change=handle_upload,
                max_upload_size=svc.MAX_PDF_MB, disabled=pending or CONSENT in CONSENT_BLOCKED,
                help=(
                    f"A text-based PDF, up to {svc.MAX_PDF_MB} MB and {svc.PDF_LIMITS.max_pages} pages. "
                    "Scanned PDFs are not supported yet. Uploading replaces the text below."
                ),
            )
            render_document_status()
        st.text_area(
            "Resume", key="resume_text", height=300, max_chars=svc.RESUME_EDITOR_MAX_CHARS,
            disabled=pending or DEMO_READ_ONLY,
            placeholder=("Click Load sample documents or View offline demo." if DEMO_READ_ONLY else
                         "Paste your resume as plain text, or upload a PDF to fill this in."),
        )
        char_count_caption(st.session_state.resume_text, MAX_RESUME_CHARS)
    with job_col:
        if MODE.mode == "live":
            st.space("small")
        st.text_area(
            "Job description", key="job_text", height=300, max_chars=MAX_JOB_CHARS,
            disabled=pending or DEMO_READ_ONLY,
            placeholder=("Click Load sample documents or View offline demo." if DEMO_READ_ONLY else
                         "Paste the job description as plain text."),
        )
        char_count_caption(st.session_state.job_text, MAX_JOB_CHARS)

    existing: svc.AnalysisRun | None = st.session_state.analysis_run
    already_analysed = bool(existing and not existing.is_demo and existing.fingerprint == current_fp)
    with st.container(horizontal=True):
        st.button("Analyse resume", key="analyze", type="primary", icon=":material/query_stats:",
                  on_click=request_analysis, disabled=pending or bool(problems) or already_analysed)
        st.button("View offline demo", key="show_demo", icon=":material/visibility:",
                  on_click=show_demo, disabled=pending, type="secondary" if MODE.mode == "live" else "primary")
        st.button("Load sample documents", key="load_samples", icon=":material/article:",
                  on_click=load_samples, disabled=pending)
        st.button("Clear inputs", key="clear_inputs", icon=":material/backspace:",
                  on_click=clear_inputs, disabled=pending, type="tertiary")

    if MODE.mode != "live":
        st.caption("Live analysis is switched off in this public demo. View offline demo shows a "
                   "complete hand-written example instead.")
    elif CONSENT in CONSENT_BLOCKED:
        st.caption(CONSENT_CAPTION.format(what="analysis and PDF upload are"))
    elif problems:
        st.caption("Live analysis is unavailable until the API is configured (see the sidebar). "
                   "The offline demo works without it.")
    elif already_analysed:
        st.caption("These documents have already been analysed. Edit either document to run a new analysis.")
    elif not svc.check_inputs(st.session_state.resume_text, st.session_state.job_text):
        est = svc.estimate_analysis(st.session_state.resume_text, st.session_state.job_text, settings)
        st.caption(
            f":material/payments: Analysing is one paid request: about {format_cost(est.typical_usd)} "
            f"typical, at most {format_cost(est.worst_usd)} (output cap reached plus one retry). This "
            f"session has used about {format_cost(_session_spent())} of its "
            f"{format_cost(MODE.session_budget_usd)} limit. Estimates only; the Anthropic Console shows billing."
        )

    error: svc.UserError | None = st.session_state.last_error
    if error:
        body = esc(error.message)
        if st.session_state.failed_usage:
            failed = svc.usage_summary(st.session_state.failed_usage)
            body += (
                f"\n\nThis attempt still used {failed['input_tokens']:,} input and "
                f"{failed['output_tokens']:,} output tokens (about {format_cost(failed['cost_usd'])}), "
                "which are included in your session usage."
            )
        alert = st.error if error.severity == "error" else st.warning
        alert(body, title=error.title, icon=":material/error:")
    if st.session_state.notice:
        st.info(st.session_state.notice, icon=":material/info:")

    if existing is not None:
        render_results(existing, current_fp, settings)
    elif not error:
        with st.container(border=True):
            st.markdown("**No analysis yet**")
            st.caption(
                ("Paste a resume and a job description, then click Analyse resume. To explore a "
                 "complete example without an API key, click View offline demo.") if MODE.mode == "live" else
                ("Click View offline demo to load the fictional sample documents and a complete "
                 "hand-written example. Nothing is sent anywhere.")
            )


# --- Resume Builder ------------------------------------------------------------------------------
LEVEL_TITLES = {
    "unsupported": "Unsupported",
    "needs_review": "Needs your review",
    "paraphrase": "Reworded from your resume",
    "supported": "Found in your resume",
}


def _check_lines(checks: list[FactCheck]) -> str:
    return "\n".join(
        f"- `{check.location}`: **{esc(check.claim)}**. {esc(check.message)}" for check in checks
    )


def render_fact_checks(checks: list[FactCheck]) -> None:
    counts = svc.count_levels(checks)
    with st.container(horizontal=True):
        for level in ("unsupported", "needs_review", "paraphrase", "supported"):
            st.metric(LEVEL_TITLES[level], counts[level], border=True)
    unsupported = [c for c in checks if c.level == "unsupported"]
    review = [c for c in checks if c.level == "needs_review"]
    if unsupported:
        st.error(
            "These items are not supported by your original resume. Remove or correct them "
            "unless you are certain they are true.\n\n" + _check_lines(unsupported),
            title=f"{len(unsupported)} unsupported item(s)", icon=":material/error:",
        )
    if review:
        st.warning(_check_lines(review), title=f"{len(review)} item(s) need your review",
                   icon=":material/warning:")
    paraphrases = [c for c in checks if c.level == "paraphrase"]
    if paraphrases:
        with st.expander(f"Reworded items ({len(paraphrases)}): read these too"):
            st.markdown(_check_lines(paraphrases))
    if not unsupported and not review:
        st.success("No unsupported or unverifiable items were detected.",
                   title="No automatic flags", icon=":material/check_circle:")
    st.caption(
        "These checks compare names, dates, numbers, skills and quotes with your original "
        "resume. They cannot prove a statement is accurate: reworded sentences can still "
        "overstate what you did, and true facts can be flagged. You are the final check."
    )


def render_edit_sections(state: ResumeState, style: str, busy: bool) -> None:
    run = state.run
    edits: dict[str, str] = st.session_state.gen_edits
    st.caption(
        "Edit any section. Edits are kept while you use the app, never change your original "
        "resume, and withdraw any approval. Use '- ' at the start of a line for a bullet."
    )
    st.button("Discard my edits", key="reset_edits", icon=":material/undo:", on_click=reset_edits,
              disabled=busy or not edits)
    flags = Counter(svc.section_for_location(c.location) for c in state.checks
                    if c.level in ("unsupported", "needs_review"))
    headings = svc.section_headings(run.resume, style)  # type: ignore[arg-type]
    generated = run.sections
    for key in svc.ordered_keys(generated, style):  # type: ignore[arg-type]
        if not generated[key]:
            continue
        widget_key = GEN_EDIT_PREFIX + key
        if widget_key not in st.session_state:
            st.session_state[widget_key] = edits.get(key, generated[key])
        label_text = headings.get(key) or "Name, headline and contact details"
        notes = ([f"{flags[key]} to check"] if flags[key] else []) + (["edited"] if key in edits else [])
        with st.expander(label_text + (f" · {', '.join(notes)}" if notes else ""), key=f"gen_exp_{key}",
                         expanded=bool(flags[key]) or key in ("header", "summary"),
                         icon=":material/warning:" if flags[key] else
                         ":material/edit:" if key in edits else ":material/check_circle:"):
            st.text_area(
                label_text + (" (edited)" if key in edits else ""), key=widget_key, on_change=edit_section,
                args=(key,), disabled=busy, label_visibility="collapsed",
                height=max(90, min(320, 26 * (state.sections[key].count("\n") + 2))),
            )


def render_suggestions() -> None:
    run: svc.AnalysisRun | None = st.session_state.analysis_run
    if run is None:
        st.caption("Suggestions come from the analysis in Job Match.")
        return
    rewrites = run.result.analysis.suggested_rewrites
    st.caption("Rewrites suggested by the analysis. Copy one into Edit sections only if every detail is true.")
    if not rewrites:
        st.caption("No rewrites were suggested.")
    for rewrite in rewrites:
        with st.container(border=True):
            st.caption("Original")
            st.markdown(esc(rewrite.original))
            st.caption("Suggested")
            st.markdown(esc(rewrite.improved))
            st.caption(f"Why: {esc(rewrite.explanation)}")
    recommendations = run.result.analysis.recommendations
    if recommendations:
        st.markdown("**Recommendations**")
        st.markdown("\n".join(f"{i}. {esc(text)}" for i, text in enumerate(recommendations, 1)))


def approval_badge(stale: bool, approved: bool) -> None:
    if stale:
        st.badge("Out of date", icon=":material/history:", color="red")
    elif approved:
        st.badge("Approved", icon=":material/verified:", color="green")
    else:
        st.badge("Not yet approved", icon=":material/pending:", color="orange")


def render_generated(state: ResumeState, busy: bool) -> None:
    run = state.run
    resume_text = st.session_state.resume_text
    style = st.session_state.gen_style
    edits: dict[str, str] = st.session_state.gen_edits
    stale, counts = state.stale, state.counts

    if run.is_demo:
        st.info(
            "This is a hand-written, illustrative tailored resume for the fictional samples. It "
            "is not actual Claude output, and no API request was made. You can still try "
            "editing, styles and approval.",
            title="Offline demo", icon=":material/visibility:",
        )
    if stale:
        st.warning(
            "The documents have changed since this resume was generated. It is kept for "
            "reference only.", title="Generated resume is out of date", icon=":material/history:",
        )
    if counts["unsupported"]:
        st.error(
            f"{counts['unsupported']} item(s) are not supported by your original resume. See the "
            "Checks tab before using this resume.",
            title="Contains unsupported content", icon=":material/error:",
        )

    with st.container(horizontal=True, vertical_alignment="center"):
        approval_badge(stale, state.approved)
        if edits:
            st.badge(f"{len(edits)} section(s) edited", icon=":material/edit:", color="blue")
        st.badge(svc.STYLE_LABELS[style], icon=":material/style:", color="gray")
    if run.is_demo:
        st.caption("No API usage: the demo is free.")
    else:
        st.caption(
            f"This generation: {len(run.usage)} API request(s) · "
            f"{sum(r.input_tokens for r in run.usage):,} input and "
            f"{sum(r.output_tokens for r in run.usage):,} output tokens · estimated "
            f"{format_cost(run.cost_usd)}. Generated in {svc.ENGLISH_LABELS[run.preferences.english]}."
        )

    edit_col, preview_col = st.columns([6, 5], gap="large")
    with edit_col:
        edit_tab, suggest_tab, check_tab, changes_tab, compare_tab = st.tabs([
            "Edit", "Suggestions", f"Checks ({state.flagged})", "Changes", "Compare",
        ])
        with edit_tab:
            render_edit_sections(state, style, busy)
        with suggest_tab:
            render_suggestions()
        with check_tab:
            render_fact_checks(state.checks)
        with changes_tab:
            if run.resume.changes:
                st.markdown("\n".join(
                    f"- **{esc(c.section)}**: {esc(c.change)} *Why:* {esc(c.reason)}" for c in run.resume.changes
                ))
            else:
                st.caption("No change explanations were returned.")
            if run.resume.warnings:
                st.warning("\n".join(f"- {esc(w)}" for w in run.resume.warnings),
                           title="Notes from the generator", icon=":material/info:")
        with compare_tab:
            st.markdown("**Original resume (unchanged)**")
            st.code(resume_text, language=None, wrap_lines=True)
            st.markdown("**Tailored resume (out of date, for reference only)**" if stale else "**Tailored resume**")
            st.code(state.plain, language=None, wrap_lines=True)
    with preview_col:
        st.caption(f"Live preview · {svc.STYLE_LABELS[style]} · updates as you edit")
        with st.container(key="rai-paper"):
            st.markdown(state.preview)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("Approved: ready to export." if state.approved else
                       "Out of date." if stale else f"Not approved yet · {state.flagged} flagged item(s).")
            st.button("Review & export", key="builder_to_review", icon=":material/arrow_forward:",
                      on_click=go, args=("review",), disabled=busy)


def render_generation_section(settings: svc.Settings | None, problems: list[str], busy: bool,
                              state: ResumeState | None) -> None:
    view_heading("Resume Builder", "A complete resume tailored to this job, written only from your own "
                                   "resume. ResumeAI fact-checks it; you edit and approve it.")
    run: svc.GenerationRun | None = st.session_state.generation_run
    if st.session_state.analysis_run is None and run is None:
        with st.container(border=True):
            st.markdown("**No tailored resume yet**")
            st.caption("A tailored resume needs an analysis first.")
            st.button("Open Job Match", key="builder_open_match", icon=":material/arrow_forward:",
                      on_click=go, args=("job-match",), disabled=busy)
        return
    blocker = svc.generation_blocker(
        st.session_state.resume_text, st.session_state.job_text, st.session_state.analysis_run
    )
    live_exists = run is not None and not run.is_demo

    with st.container(border=True):
        style_col, english_col = st.columns(2)
        with style_col:
            st.segmented_control(
                "Template", list(svc.STYLE_LABELS), format_func=svc.STYLE_LABELS.get,
                key="gen_style", required=True, disabled=busy,
                help="Changes section order and headings only. Switching is instant and free.",
            )
        with english_col:
            st.segmented_control(
                "English", list(svc.ENGLISH_LABELS), format_func=svc.ENGLISH_LABELS.get,
                key="gen_english", required=True, disabled=busy,
                help="Used for the next generation. Changing it later needs a new (paid) generation.",
            )
        st.caption(
            ":material/payments: Generating is a separate paid request to Claude Sonnet 5.5, "
            "usually about $0.04-0.08 for a one- or two-page resume (shown exactly afterwards). "
            "It never runs automatically, and it sends your reviewed resume, the job description "
            "and the analysis to Anthropic."
        )
        if live_exists:
            st.checkbox(
                "I understand that regenerating is another paid request and replaces the current "
                "version and my edits.",
                key="gen_confirm_regenerate", disabled=busy,
            )
        confirmed = not live_exists or bool(st.session_state.get("gen_confirm_regenerate"))
        st.button(
            "Regenerate tailored resume" if live_exists else "Generate tailored resume",
            key="generate", type="primary", icon=":material/auto_awesome:", on_click=request_generation,
            disabled=busy or bool(problems) or bool(blocker) or not confirmed,
        )
        if MODE.mode != "live":
            st.caption("Live generation is switched off in this public demo. The example below "
                       "is hand-written; you can still edit, approve and download it.")
        elif CONSENT in CONSENT_BLOCKED:
            st.caption(CONSENT_CAPTION.format(what="generation is"))
        elif problems:
            st.caption("Live generation is unavailable until the API is configured (see the sidebar).")
        elif blocker:
            st.caption(f":material/info: {esc(blocker)}")
        else:
            est = svc.estimate_generation(st.session_state.resume_text, st.session_state.job_text,
                                          st.session_state.analysis_run, settings)
            st.caption(f"Estimate for this generation (2 requests): about {format_cost(est.typical_usd)}, "
                       f"at most {format_cost(est.worst_usd)}. Session: {format_cost(_session_spent())} of "
                       f"{format_cost(MODE.session_budget_usd)} used.")

    error: svc.UserError | None = st.session_state.gen_error
    if error:
        body = esc(error.message)
        if st.session_state.gen_failed_usage:
            failed = svc.usage_summary(st.session_state.gen_failed_usage)
            body += (
                f"\n\nThis attempt still used {failed['input_tokens']:,} input and "
                f"{failed['output_tokens']:,} output tokens (about {format_cost(failed['cost_usd'])}), "
                "which are included in your session usage."
            )
        alert = st.error if error.severity == "error" else st.warning
        alert(body, title=error.title, icon=":material/error:")

    if run is None or state is None:
        st.caption("No tailored resume yet.")
        return
    if run.preferences.english != st.session_state.gen_english and not run.is_demo:
        st.caption(
            f"This resume was generated in {svc.ENGLISH_LABELS[run.preferences.english]}. "
            "The new language applies only to the next generation."
        )
    render_generated(state, busy)


# --- Cover Letter ---------------------------------------------------------------------------------
def render_letter_edits(run: svc.CoverLetterRun, busy: bool) -> None:
    edits: dict[str, str] = st.session_state.letter_edits
    st.caption("Edit any part. Edits are kept while you use the app and withdraw any approval.")
    st.button("Discard my edits", key="reset_letter_edits", icon=":material/undo:",
              on_click=reset_letter_edits, disabled=busy or not edits)
    generated = run.parts
    for key in svc.LETTER_PART_KEYS:
        widget_key = LETTER_EDIT_PREFIX + key
        if widget_key not in st.session_state:
            st.session_state[widget_key] = edits.get(key, generated[key])
        text = st.session_state[widget_key]
        st.text_area(
            svc.LETTER_PART_LABELS[key] + (" (edited)" if key in edits else ""), key=widget_key,
            on_change=edit_letter_part, args=(key,), disabled=busy,
            height=420 if key == "body" else max(68, min(160, 26 * (text.count("\n") + 2))),
        )


def render_your_input(preferences: CoverLetterPreferences) -> None:
    with st.container(border=True):
        st.markdown("**Facts you supplied** (used as statements about you, not checked against your resume)")
        st.markdown(
            f"- Hiring manager: {esc(preferences.hiring_manager) if preferences.hiring_manager else '*not provided*'}\n"
            f"- Your notes: {esc(preferences.user_context) if preferences.user_context else '*none*'}"
        )


def render_letter(state: LetterState, busy: bool) -> None:
    run = state.run
    edits: dict[str, str] = st.session_state.letter_edits
    stale, counts = state.stale, state.counts

    if run.is_demo:
        st.info(
            "This is a hand-written, illustrative cover letter for the fictional samples, using the "
            "fictional candidate notes shown above. It is not actual Claude output, and no API request "
            "was made. Editing, approval and downloads all work.",
            title="Offline demo", icon=":material/visibility:",
        )
    if stale:
        st.warning(
            "Your documents or the approved tailored resume changed after this letter was written. "
            "It is kept for reference only and cannot be approved or downloaded.",
            title="Cover letter is out of date", icon=":material/history:",
        )
    if counts["unsupported"]:
        st.error(f"{counts['unsupported']} item(s) are not supported by your resume, the job description "
                 "or your notes. See the Checks tab.",
                 title="Contains unsupported content", icon=":material/error:")
    with st.container(horizontal=True, vertical_alignment="center"):
        approval_badge(stale, state.approved)
        if edits:
            st.badge(f"{len(edits)} part(s) edited", icon=":material/edit:", color="blue")
        st.badge(svc.TONE_LABELS[run.preferences.tone], icon=":material/record_voice_over:", color="gray")
    usage = "No API usage: the demo is free." if run.is_demo else (
        f"This letter: {len(run.usage)} API request(s) · {sum(r.input_tokens for r in run.usage):,} input "
        f"and {sum(r.output_tokens for r in run.usage):,} output tokens · estimated {format_cost(run.cost_usd)}."
    )
    st.caption(f"{usage} {state.words} words in the letter body (usual range 250-400; accuracy comes first).")

    edit_col, preview_col = st.columns(2, gap="large")
    with edit_col:
        edit_tab, check_tab, input_tab, notes_tab = st.tabs([
            ":material/edit: Edit",
            f":material/fact_check: Checks ({state.flagged})",
            ":material/person: Your details",
            ":material/info: Notes",
        ])
        with edit_tab:
            render_letter_edits(run, busy)
        with check_tab:
            render_fact_checks(state.checks)
            st.caption("A letter without flags is still not verified: these checks cannot judge tone, "
                       "emphasis or whether a reworded sentence is fair.")
        with input_tab:
            render_your_input(run.preferences)
        with notes_tab:
            if run.letter.warnings:
                st.warning("\n".join(f"- {esc(w)}" for w in run.letter.warnings),
                           title="Notes from the generator", icon=":material/info:")
            else:
                st.caption("The generator returned no notes.")
    with preview_col:
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.caption("Live preview · updates as you edit")
            st.caption(f"{state.words} words · target 250-400")
        with st.container(key="rai-letter-paper"):
            st.markdown(state.preview)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("Approved: ready to export." if state.approved else
                       "Out of date." if stale else f"Not approved yet · {state.flagged} flagged item(s).")
            st.button("Review & export", key="letter_to_review", icon=":material/arrow_forward:",
                      on_click=go, args=("review",), disabled=busy)


def render_cover_letter_section(problems: list[str], busy: bool, state: LetterState | None) -> None:
    view_heading("Cover Letter", "A letter for this job from your resume and your own notes. It needs a "
                                 "current analysis and an approved tailored resume.")
    run: svc.CoverLetterRun | None = st.session_state.letter_run
    if st.session_state.generation_run is None and run is None:
        with st.container(border=True):
            st.markdown("**No cover letter yet**")
            st.caption("A cover letter is written after the tailored resume is approved.")
            st.button("Open Resume Builder", key="letter_open_builder", icon=":material/arrow_forward:",
                      on_click=go, args=("resume",), disabled=busy)
        return
    live_exists = run is not None and not run.is_demo
    blocker = _letter_blocker()

    if run is not None:
        letter = run.letter
        with st.container(horizontal=True, vertical_alignment="center", gap="large"):
            st.markdown(f":material/apartment: **{esc(letter.employer_name) if letter.employer_name else 'Employer not named'}**")
            st.markdown(f":material/work: {esc(letter.target_role) if letter.target_role else 'Role not named'}")
            st.caption("Read from the job description.")

    with st.container(border=True):
        tone_col, english_col = st.columns(2)
        with tone_col:
            st.segmented_control("Tone", list(svc.TONE_LABELS), format_func=svc.TONE_LABELS.get,
                                 key="letter_tone", required=True, disabled=busy, persist_state="session")
        with english_col:
            st.segmented_control("English", list(svc.ENGLISH_LABELS), format_func=svc.ENGLISH_LABELS.get,
                                 key="letter_english", required=True, disabled=busy, persist_state="session")
        manager_col, context_col = st.columns([4, 8])
        with manager_col:
            st.text_input(
                "Hiring manager's name (optional)", key="letter_manager", max_chars=100,
                disabled=busy or DEMO_READ_ONLY,
                persist_state="session", placeholder="Leave blank for 'Dear Hiring Manager,'",
                help="Only if you know it. ResumeAI never guesses names.",
            )
        with context_col:
            st.text_area(
                "Your motivation or extra context (optional)", key="letter_context", max_chars=1000,
                height=100, disabled=busy or DEMO_READ_ONLY, persist_state="session",
                placeholder="In your own words, e.g. why this role interests you.",
                help="Treated as facts about you. Without notes, the letter will not invent motivations.",
            )
        st.caption(
            ":material/payments: Generating is a separate paid request to Claude Sonnet 5.5, usually "
            "about $0.02-0.04 (shown exactly afterwards). Changing these options never sends anything. "
            "It sends your reviewed resume, the approved tailored resume, the job description, the "
            "analysis and your notes to Anthropic."
        )
        if live_exists:
            st.checkbox("I understand that regenerating is another paid request and replaces the "
                        "current letter and my edits.", key="letter_confirm_regenerate", disabled=busy)
        confirmed = not live_exists or bool(st.session_state.get("letter_confirm_regenerate"))
        st.button(
            "Regenerate cover letter" if live_exists else "Generate cover letter",
            key="generate_letter", type="primary", icon=":material/mail:", on_click=request_cover_letter,
            disabled=busy or bool(problems) or bool(blocker) or not confirmed,
        )
        if MODE.mode != "live":
            st.caption("Live cover letters are switched off in this public demo. The example below "
                       "is hand-written; you can still edit, approve and download it.")
        elif CONSENT in CONSENT_BLOCKED:
            st.caption(CONSENT_CAPTION.format(what="generation is"))
        elif problems:
            st.caption("Live generation is unavailable until the API is configured (see the sidebar).")
        elif blocker:
            st.caption(f":material/info: {esc(blocker)}")
        else:
            est = svc.estimate_cover_letter(
                st.session_state.resume_text, st.session_state.job_text, st.session_state.analysis_run,
                None, st.session_state.letter_context or None, settings)
            st.caption(f"Estimate for this request: about {format_cost(est.typical_usd)}, at most "
                       f"{format_cost(est.worst_usd)}. Session: {format_cost(_session_spent())} of "
                       f"{format_cost(MODE.session_budget_usd)} used.")

    error: svc.UserError | None = st.session_state.letter_error
    if error:
        body = esc(error.message)
        if st.session_state.letter_failed_usage:
            failed = svc.usage_summary(st.session_state.letter_failed_usage)
            body += (
                f"\n\nThis attempt still used {failed['input_tokens']:,} input and "
                f"{failed['output_tokens']:,} output tokens (about {format_cost(failed['cost_usd'])}), "
                "which are included in your session usage."
            )
        (st.error if error.severity == "error" else st.warning)(body, title=error.title, icon=":material/error:")
    if run is None or state is None:
        st.caption("No cover letter yet.")
        return
    render_letter(state, busy)


# --- Review & Export ----------------------------------------------------------------------------
EXPORT_NOTE = (
    "Created locally with no API request. Single column with selectable text; no format "
    "can guarantee how every applicant tracking system reads a file."
)


def render_downloads(
    kind: str, slug: str, *, prepared_key: str, paper_key: str, current_key: str, txt: str, txt_name: str,
    prepare: object, clear: object, error_key: str, approved: bool, stale: bool, busy: bool,
) -> None:
    """Paper size, 'Prepare PDF', and the PDF / TXT downloads for one approved document."""
    st.markdown("**Download**")
    blocker = svc.export_blocker(approved, stale)
    if blocker:
        st.caption(f":material/lock: {blocker}")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.segmented_control(
            "Paper size", list(svc.PAPER_LABELS), format_func=svc.PAPER_LABELS.get, key=paper_key,
            required=True, on_change=clear, disabled=busy, persist_state="session",
        )
        st.button("Prepare PDF", key=f"prepare_{slug}_pdf", icon=":material/picture_as_pdf:",
                  on_click=prepare, disabled=busy)
    error: svc.UserError | None = st.session_state[error_key]
    if error:
        (st.error if error.severity == "error" else st.warning)(esc(error.message), title=error.title,
                                                              icon=":material/error:")
    prepared: svc.PreparedExport | None = st.session_state[prepared_key]
    if prepared is not None and prepared.key != current_key:
        st.session_state[prepared_key] = None  # content, layout or paper changed: discard old bytes
        prepared = None
        st.caption("The content or layout changed, so prepare the PDF again.")
    with st.container(horizontal=True):
        if prepared is not None:
            st.download_button(
                f"Download {kind} PDF", data=prepared.data, file_name=prepared.filename,
                mime="application/pdf", key=f"download_{slug}_pdf", icon=":material/download:",
                on_click="ignore", type="primary", disabled=busy,
            )
        st.download_button(
            f"Download {kind} TXT", data=txt, file_name=txt_name, mime="text/plain",
            key=f"download_{slug}_txt", icon=":material/text_snippet:", on_click="ignore", disabled=busy,
        )
    if prepared is not None:
        note = f"{prepared.page_count} page(s), {svc.PAPER_LABELS[st.session_state[paper_key]]}. {EXPORT_NOTE}"
        if prepared.notes:
            note += " Characters the PDF font lacks were shown as: " + esc("; ".join(prepared.notes)) + "."
        st.caption(note)
    else:
        st.caption("Click Prepare PDF to create the PDF of this approved version.")


def render_check_summary(counts: dict[str, int], checks: list[FactCheck]) -> None:
    st.markdown(
        f":red-badge[{counts['unsupported']} unsupported] :orange-badge[{counts['needs_review']} to review] "
        f":gray-badge[{counts['paraphrase']} reworded] :green-badge[{counts['supported']} found in resume]"
    )
    flagged = [c for c in checks if c.level in ("unsupported", "needs_review")]
    if flagged:
        st.markdown("**Warnings requiring attention**")
        st.markdown(_check_lines(flagged))


def render_review(state: ResumeState, busy: bool) -> None:
    approved, stale = state.approved, state.stale
    if stale:
        st.warning(
            "This resume was generated from different documents, so it cannot be approved or "
            "copied as current. Analyse the current documents and generate again, or restore "
            "the documents it was generated from.",
            title="Out of date", icon=":material/history:",
        )
        return
    if approved:
        st.success("You reviewed and approved this exact version. Any edit withdraws approval.",
                   title="Approved by you", icon=":material/verified:")
        st.button("Withdraw approval", key="withdraw_approval", on_click=withdraw_approval, disabled=busy)
    else:
        st.checkbox(
            f"I have read the whole resume, checked the {state.flagged} flagged item(s), and confirm "
            "that every statement is true.",
            key="gen_review_ack", disabled=busy,
        )
        st.button("Approve this version", key="approve_resume", icon=":material/task_alt:",
                  on_click=approve_resume, disabled=busy or not st.session_state.get("gen_review_ack"))
    style = st.session_state.gen_style
    render_downloads(
        "resume", "resume", prepared_key="resume_pdf", paper_key="resume_paper",
        current_key=svc.resume_export_key(state.sections, style, st.session_state.resume_paper),
        txt=state.plain, txt_name=svc.resume_filename(state.sections, style, "txt"),
        prepare=prepare_resume_export, clear=_clear_resume_export, error_key="resume_export_error",
        approved=approved, stale=stale, busy=busy,
    )
    with st.expander("Plain-text resume", icon=":material/text_snippet:"):
        st.caption("Approved by you." if approved else "Draft: not yet approved. Review it before using it anywhere.")
        st.code(state.plain, language=None, wrap_lines=True)


def render_letter_review(state: LetterState, busy: bool) -> None:
    if state.stale:
        st.warning("This letter is out of date, so it cannot be approved or downloaded. Generate a "
                   "new letter from your approved resume.", title="Out of date", icon=":material/history:")
        return
    if state.approved:
        st.success("You reviewed and approved this exact letter. Any edit withdraws approval.",
                   title="Approved by you", icon=":material/verified:")
        st.button("Withdraw approval", key="withdraw_letter_approval",
                  on_click=withdraw_letter_approval, disabled=busy)
    else:
        st.checkbox(
            f"I have read the whole letter, checked the {state.flagged} flagged item(s), and confirm that "
            "every statement about me and the employer is true.",
            key="letter_review_ack", disabled=busy,
        )
        st.button("Approve this letter", key="approve_letter", icon=":material/task_alt:",
                  on_click=approve_letter, disabled=busy or not st.session_state.get("letter_review_ack"))
    render_downloads(
        "cover letter", "letter", prepared_key="letter_pdf", paper_key="letter_paper",
        current_key=svc.letter_export_key(state.parts, st.session_state.letter_paper),
        txt=state.plain, txt_name=svc.letter_filename(state.parts, "txt"),
        prepare=prepare_letter_export, clear=_clear_letter_export, error_key="letter_export_error",
        approved=state.approved, stale=state.stale, busy=busy,
    )
    with st.expander("Plain-text letter", icon=":material/text_snippet:"):
        st.code(state.plain, language=None, wrap_lines=True)


def render_review_view(ctx: ui_assistant.AssistantContext, rstate: ResumeState | None,
                       lstate: LetterState | None, busy: bool) -> None:
    view_heading("Review & Export", "Approve each document after reading it, then download it. Downloads "
                                    "unlock only for the exact version you approved.")
    result = ctx.result
    with st.grid(3, gap="medium"):
        for key, title, doc in (("rai-card-lavender-review", "Tailored resume", ctx.resume),
                                ("rai-card-yellow-review", "Cover letter", ctx.letter)):
            with st.container(border=True, key=key, height="stretch"):
                st.caption(title)
                st.markdown(f"**{doc.label}**")
                st.caption(f"{doc.flagged_count} flagged item(s)" if doc.exists else "Not created yet.")
        with st.container(border=True, key="rai-card-mint-review", height="stretch"):
            st.caption("Analysis evidence")
            if result is None:
                st.markdown("**Not run yet**")
                st.caption("Quotes are checked after an analysis.")
            else:
                errors = len(result.evidence_errors)
                st.markdown(f"**{errors} quote(s) not found**" if errors else "**All quotes found**")
                st.caption(f"{len(result.evidence_warnings)} warning(s) · see Evidence in Job Match.")

    resume_col, letter_col = st.columns(2, gap="medium")
    with resume_col:
        with st.container(border=True, key="rai-panel-review-resume", height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                st.subheader("Tailored resume", anchor=False)
                if rstate is not None:
                    approval_badge(rstate.stale, rstate.approved)
            if rstate is None:
                st.caption("No tailored resume yet. Generate one in Resume Builder.")
            else:
                render_check_summary(rstate.counts, rstate.checks)
                render_review(rstate, busy)
    with letter_col:
        with st.container(border=True, key="rai-panel-review-letter", height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                st.subheader("Cover letter", anchor=False)
                if lstate is not None:
                    approval_badge(lstate.stale, lstate.approved)
            if lstate is None:
                st.caption("No cover letter yet. Write one in Cover Letter after approving the resume.")
            else:
                render_check_summary(lstate.counts, lstate.checks)
                render_letter_review(lstate, busy)
    st.caption("Approval is yours alone: automatic checks never approve anything and cannot prove a statement is true.")


# --- Page ---------------------------------------------------------------------------
VIEWER = current_viewer()  # beta only: the signed-in visitor (from the signed sign-in cookie)
MODE = svc.mode_config(VIEWER)   # from the server environment (+ invite list); see app_mode.py
# Public demo: visitors cannot type their own documents or notes (fictional samples only).
DEMO_READ_ONLY = MODE.mode != "live"
settings, problems = svc.config_status(VIEWER)
CONFIG_PROBLEMS = list(problems)   # the header badge reflects configuration only
# Beta (Phase 11 step 3): without a stored consent the paid controls are disabled like any problem.
CONSENT = consent_status()
CONSENT_CAPTION = ("Live {what} unavailable until you agree to the privacy notice at the top of the page "
                   "(nothing is sent before that).")
if CONSENT == "needed":
    problems = [*problems, "Agree to the privacy notice (top of the page) to use live AI and PDF upload."]
elif CONSENT == "unavailable":
    problems = [*problems, "Privacy checks are unavailable right now, so live AI stays off."]
# Any request in progress (analysis or generation) disables every control.
pending: bool = _busy()

ui_style.inject_styles(st.session_state.view)
render_topbar(settings, CONFIG_PROBLEMS, pending)
render_consent_panel(pending)

with st.container(border=True, key="rai-workspace"):
    current_fp = current_fingerprint()
    render_navrow(resume_state(current_fp), pending)
    render_pending_banner()
    # Run a requested paid operation here, at the top of the workspace, so its progress is
    # visible whichever view is open. Each ends with st.rerun().
    if st.session_state.pending:
        execute_pending_analysis(settings)
    elif st.session_state.gen_pending:
        execute_pending_generation(settings)
    elif st.session_state.letter_pending:
        execute_pending_cover_letter(settings)

    rstate, lstate = resume_state(current_fp), letter_state(current_fp)
    ctx = assistant_context((rstate, lstate))
    with st.container(key="view-dashboard"):
        render_dashboard(ctx, rstate, lstate, pending)
    with st.container(key="view-profile"):
        render_profile(ctx, rstate, pending)
    with st.container(key="view-job-match"):
        render_job_match(settings, problems, pending, current_fp)
    # Job Match may change the documents only through callbacks, so the snapshots stay current.
    with st.container(key="view-resume"):
        render_generation_section(settings, problems, pending, rstate)
    with st.container(key="view-letter"):
        render_cover_letter_section(problems, pending, lstate)
    with st.container(key="view-review"):
        render_review_view(ctx, rstate, lstate, pending)

render_assistant(ctx, settings, problems, pending)

# --- Licence and source code (AGPL-3.0 section 13) ----------------------------------
with st.container(key="rai-footer"):
    if MODE.source_url:
        source = f"[Source code]({MODE.source_url})"
    else:
        source = "Source code link not configured (set RESUMEAI_SOURCE_URL)"
    st.caption(
        f":material/code: ResumeAI is free software, licensed under the GNU Affero General Public "
        f"License v3.0 or later ({app_mode.LICENCE_NAME}), WITHOUT ANY WARRANTY. "
        f"{app_mode.COPYRIGHT_NOTICE}. {source}. Uses PyMuPDF (AGPL-3.0) and other open-source "
        "packages; see THIRD_PARTY_NOTICES.md in the repository."
    )
    if MODE.is_beta:   # everyone, signed in or not
        with st.expander("Privacy notice", key="beta_privacy", icon=":material/shield:"):
            st.markdown(privacy_markdown())
    st.caption(f"Built by {CREATOR}")
