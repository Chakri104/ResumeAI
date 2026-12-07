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

All business logic lives in the backend (matcher, scoring, evidence, document_parser,
resume_generator, resume_validator, resume_formatter) and in ui_service.py. This file only
draws the UI and manages session state.
"""

from __future__ import annotations

import streamlit as st

import app_mode
import ui_service as svc
from matcher import MAX_JOB_CHARS, MAX_RESUME_CHARS, MIN_DOCUMENT_CHARS
from pydantic import ValidationError

from schemas import CategoryScore, CoverLetterPreferences, FactCheck, GenerationPreferences, MatchResult
from scoring import SCORE_WEIGHTS, effective_weights

CATEGORY_LABELS: dict[str, str] = {
    "required_skills": "Required skills",
    "experience_level": "Experience level",
    "domain_knowledge": "Domain knowledge",
    "tools_and_technologies": "Tools and technologies",
}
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
KEPT_WIDGETS = ("resume_text", "job_text", "gen_style", "gen_english", "resume_paper",
                "letter_tone", "letter_english", "letter_manager", "letter_context", "letter_paper")
esc = svc.escape_markdown  # every piece of untrusted text is escaped before st.markdown

st.set_page_config(
    page_title="ResumeAI - AI resume and job matcher",
    page_icon=":material/work:",
    layout="wide",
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
    outcome = svc.extract_resume_pdf(data, uploaded.name)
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


def reset_session() -> None:
    """Clear documents, uploads and results. Usage totals stay: that money was already spent."""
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
    st.session_state.notice = (
        "Session reset: your documents, uploaded PDF, results, generated resume, cover letter, "
        "your notes, edits, approvals and prepared downloads were cleared. Usage totals are kept."
    )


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
                spent_usd=_session_spent(),
            )
            # Store immediately (no Streamlit element calls in between), so a billed
            # response is recorded even if the page is interrupted afterwards.
            st.session_state.session_usage.extend(outcome.usage)
            if outcome.run is not None:
                st.session_state.analysis_run = outcome.run
            else:
                st.session_state.last_error = outcome.error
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
            )
            st.session_state.generation_usage.extend(outcome.usage)  # stored first: billed even on failure
            if outcome.run is not None:
                _set_generation(outcome.run)
            else:
                st.session_state.gen_error = outcome.error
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
                )
                st.session_state.letter_usage.extend(outcome.usage)  # stored first: billed even on failure
                if outcome.run is not None:
                    _set_letter(outcome.run)
                else:
                    st.session_state.letter_error = outcome.error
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


# --- Sidebar ---------------------------------------------------------------------------
def render_sidebar(settings: svc.Settings | None, problems: list[str], pending: bool) -> None:
    with st.sidebar:
        st.header("ResumeAI", icon=":material/work:")
        st.caption("AI resume analysis with evidence checking.")

        st.subheader("Mode")
        if MODE.mode != "live":
            st.badge("Public demo", icon=":material/public:", color="blue")
            st.caption("Hand-written sample results only. No AI requests, no cost, no PDF uploads.")
            if MODE.problems:
                render_bullets(list(MODE.problems))
        elif problems:
            st.badge("Private live mode: not configured", icon=":material/warning:", color="orange")
            render_bullets(problems)
            st.caption("The offline demo still works without an API key.")
        else:
            st.badge("Private live mode", icon=":material/check_circle:", color="green")
            model = settings.anthropic_model if settings and settings.anthropic_model else "Not set"
            st.caption(f"Model: `{model}`. Session spending limit: "
                       f"{format_cost(MODE.session_budget_usd)} (estimated, client-side).")

        st.subheader("Session usage")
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

        st.subheader("Privacy")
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
        st.button(
            "Reset session", key="reset_session", icon=":material/restart_alt:",
            on_click=reset_session, disabled=pending, width="stretch",
            help="Clear your documents and results. Usage totals are kept.",
        )


# --- Results dashboard ---------------------------------------------------------------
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


def render_missing(items: list, empty_text: str) -> None:
    if not items:
        st.caption(empty_text)
        return
    for item in items:
        with st.container(border=True):
            st.markdown(f"**{esc(item.skill)}**")
            st.caption(f"Job requirement: {esc(item.job_requirement)}")
            st.markdown(esc(item.explanation))
            st.markdown(f":material/lightbulb: {esc(item.recommendation)}")


def render_skills(result: MatchResult) -> None:
    analysis = result.analysis
    st.subheader("Matched qualifications")
    if analysis.matched_skills:
        st.dataframe(
            [
                {"Qualification": m.skill, "Resume evidence": m.resume_evidence,
                 "Job requirement": m.job_requirement}
                for m in analysis.matched_skills
            ],
            hide_index=True,
            alt="Job qualifications evidenced in the resume, with the supporting quote for each",
        )
    else:
        st.caption("No job qualifications were evidenced in the resume.")

    st.caption(
        "Missing means not evidenced in this resume. It does not mean you lack the skill: "
        "if you have it, consider showing it honestly."
    )
    required = [m for m in analysis.missing_skills if m.importance == "required"]
    preferred = [m for m in analysis.missing_skills if m.importance == "preferred"]
    st.subheader(f"Missing required qualifications ({len(required)})")
    render_missing(required, "None: every required qualification is evidenced.")
    st.subheader(f"Missing preferred qualifications ({len(preferred)})")
    render_missing(preferred, "None: every preferred qualification is evidenced.")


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
    st.header("Results", icon=":material/insights:")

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
    with st.grid(4):
        st.metric("Job-fit estimate", f"{result.final_score} / 100", help=SCORE_DISCLAIMER,
                  border=True, height="stretch")
        st.metric("Matched qualifications", len(analysis.matched_skills), border=True, height="stretch")
        st.metric("Missing qualifications", len(analysis.missing_skills), border=True, height="stretch",
                  help=f"{required_missing} required, "
                       f"{len(analysis.missing_skills) - required_missing} preferred")
        st.metric("Suggested rewrites", len(analysis.suggested_rewrites), border=True, height="stretch")
    st.caption(SCORE_DISCLAIMER)

    with st.container(border=True):
        st.markdown("**Summary**")
        st.markdown(esc(analysis.summary))

    issue_count = len(result.evidence_issues)
    overview, skills, rewrites, recommendations, evidence, usage = st.tabs([
        ":material/dashboard: Overview",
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


# --- Tailored resume (Phase 7) -----------------------------------------------------------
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


def render_edit_sections(run: svc.GenerationRun, sections: dict[str, str], style: str, busy: bool) -> None:
    edits: dict[str, str] = st.session_state.gen_edits
    st.caption(
        "Edit any section. Edits are kept while you use the app, never change your original "
        "resume, and withdraw any approval. Use '- ' at the start of a line for a bullet."
    )
    st.button("Discard my edits", key="reset_edits", icon=":material/undo:", on_click=reset_edits,
              disabled=busy or not edits)
    headings = svc.section_headings(run.resume, style)  # type: ignore[arg-type]
    generated = run.sections
    for key in svc.ordered_keys(generated, style):  # type: ignore[arg-type]
        if not generated[key]:
            continue
        widget_key = GEN_EDIT_PREFIX + key
        if widget_key not in st.session_state:
            st.session_state[widget_key] = edits.get(key, generated[key])
        label = headings.get(key) or "Name, headline and contact details"
        st.text_area(
            label + (" (edited)" if key in edits else ""), key=widget_key, on_change=edit_section,
            args=(key,), disabled=busy, height=max(90, min(320, 26 * (sections[key].count("\n") + 2))),
        )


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


def render_review(run: svc.GenerationRun, plain: str, flagged: int, approved: bool, stale: bool, busy: bool) -> None:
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
            f"I have read the whole resume, checked the {flagged} flagged item(s), and confirm "
            "that every statement is true.",
            key="gen_review_ack", disabled=busy,
        )
        st.button("Approve this version", key="approve_resume", icon=":material/task_alt:",
                  on_click=approve_resume, disabled=busy or not st.session_state.get("gen_review_ack"))
    sections = svc.merged_sections(run, st.session_state.gen_edits)
    style = st.session_state.gen_style
    render_downloads(
        "resume", "resume", prepared_key="resume_pdf", paper_key="resume_paper",
        current_key=svc.resume_export_key(sections, style, st.session_state.resume_paper),
        txt=plain, txt_name=svc.resume_filename(sections, style, "txt"),
        prepare=prepare_resume_export, clear=_clear_resume_export, error_key="resume_export_error",
        approved=approved, stale=stale, busy=busy,
    )
    st.markdown("**Plain-text resume**")
    st.caption(
        "Approved by you." if approved else
        "Draft: not yet approved. Review it before using it anywhere."
    )
    st.code(plain, language=None, wrap_lines=True)


def render_generated(run: svc.GenerationRun, current_fp: str, busy: bool) -> None:
    resume_text, job_text = st.session_state.resume_text, st.session_state.job_text
    style = st.session_state.gen_style
    edits: dict[str, str] = st.session_state.gen_edits
    stale = run.fingerprint != current_fp
    sections = svc.merged_sections(run, edits)
    plain, preview = svc.render_resume(run, sections, style)
    checks = svc.current_fact_checks(run, edits, resume_text, job_text)
    counts = svc.count_levels(checks)
    flagged = counts["unsupported"] + counts["needs_review"]
    approved = not stale and st.session_state.gen_approved_hash == svc.content_hash(sections)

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
            "Fact check tab before using this resume.",
            title="Contains unsupported content", icon=":material/error:",
        )

    with st.container(horizontal=True, vertical_alignment="center"):
        if stale:
            st.badge("Out of date", icon=":material/history:", color="red")
        elif approved:
            st.badge("Approved", icon=":material/verified:", color="green")
        else:
            st.badge("Not yet approved", icon=":material/pending:", color="orange")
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

    preview_tab, edit_tab, compare_tab, check_tab, review_tab = st.tabs([
        ":material/description: Preview",
        ":material/edit: Edit sections",
        ":material/compare: Compare and changes",
        f":material/fact_check: Fact check ({flagged})",
        ":material/task_alt: Review and download",
    ])
    with preview_tab:
        with st.container(border=True):
            st.markdown(preview)
    with edit_tab:
        render_edit_sections(run, sections, style, busy)
    with compare_tab:
        original_col, tailored_col = st.columns(2)
        with original_col:
            st.markdown("**Original resume (unchanged)**")
            st.code(resume_text, language=None, wrap_lines=True)
        with tailored_col:
            st.markdown("**Tailored resume (out of date, for reference only)**" if stale else "**Tailored resume**")
            st.code(plain, language=None, wrap_lines=True)
        st.subheader("What changed")
        if run.resume.changes:
            st.markdown("\n".join(
                f"- **{esc(c.section)}**: {esc(c.change)} *Why:* {esc(c.reason)}" for c in run.resume.changes
            ))
        else:
            st.caption("No change explanations were returned.")
        if run.resume.warnings:
            st.warning("\n".join(f"- {esc(w)}" for w in run.resume.warnings),
                       title="Notes from the generator", icon=":material/info:")
    with check_tab:
        render_fact_checks(checks)
    with review_tab:
        render_review(run, plain, flagged, approved, stale, busy)


def render_generation_section(settings: svc.Settings | None, problems: list[str], busy: bool, current_fp: str) -> None:
    st.header("Tailored resume", icon=":material/auto_awesome:")
    st.caption(
        "Generate a complete resume tailored to this job, written only from your own resume. "
        "ResumeAI fact-checks the result; you edit and approve it."
    )
    run: svc.GenerationRun | None = st.session_state.generation_run
    blocker = svc.generation_blocker(
        st.session_state.resume_text, st.session_state.job_text, st.session_state.analysis_run
    )
    live_exists = run is not None and not run.is_demo

    with st.container(border=True):
        style_col, english_col = st.columns(2)
        with style_col:
            st.segmented_control(
                "Presentation style", list(svc.STYLE_LABELS), format_func=svc.STYLE_LABELS.get,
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

    if run is None:
        st.caption("No tailored resume yet.")
        return
    if run.preferences.english != st.session_state.gen_english and not run.is_demo:
        st.caption(
            f"This resume was generated in {svc.ENGLISH_LABELS[run.preferences.english]}. "
            "The new language applies only to the next generation."
        )
    render_generated(run, current_fp, busy)


# --- Cover letter (Phase 8) -------------------------------------------------------------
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


def render_letter(run: svc.CoverLetterRun, current_fp: str, resume_sections: dict[str, str] | None, busy: bool) -> None:
    edits: dict[str, str] = st.session_state.letter_edits
    stale = svc.letter_is_stale(run, current_fp, resume_sections)
    parts = svc.merged_letter_parts(run, edits)
    plain, preview = svc.render_letter(parts)
    checks = svc.current_letter_checks(run, edits, st.session_state.resume_text, st.session_state.job_text)
    counts = svc.count_levels(checks)
    flagged = counts["unsupported"] + counts["needs_review"]
    approved = not stale and st.session_state.letter_approved_hash == svc.content_hash(parts)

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
                 "or your notes. See the Fact check tab.",
                 title="Contains unsupported content", icon=":material/error:")
    with st.container(horizontal=True, vertical_alignment="center"):
        if stale:
            st.badge("Out of date", icon=":material/history:", color="red")
        elif approved:
            st.badge("Approved", icon=":material/verified:", color="green")
        else:
            st.badge("Not yet approved", icon=":material/pending:", color="orange")
        if edits:
            st.badge(f"{len(edits)} part(s) edited", icon=":material/edit:", color="blue")
        st.badge(svc.TONE_LABELS[run.preferences.tone], icon=":material/record_voice_over:", color="gray")
    words = svc.letter_word_count(parts)
    usage = "No API usage: the demo is free." if run.is_demo else (
        f"This letter: {len(run.usage)} API request(s) · {sum(r.input_tokens for r in run.usage):,} input "
        f"and {sum(r.output_tokens for r in run.usage):,} output tokens · estimated {format_cost(run.cost_usd)}."
    )
    st.caption(f"{usage} {words} words in the letter body (usual range 250-400; accuracy comes first).")

    preview_tab, edit_tab, check_tab, review_tab = st.tabs([
        ":material/description: Preview",
        ":material/edit: Edit letter",
        f":material/fact_check: Fact check ({flagged})",
        ":material/task_alt: Review and download",
    ])
    with preview_tab:
        with st.container(border=True):
            st.markdown(preview)
        if run.letter.warnings:
            st.warning("\n".join(f"- {esc(w)}" for w in run.letter.warnings),
                       title="Notes from the generator", icon=":material/info:")
    with edit_tab:
        render_letter_edits(run, busy)
    with check_tab:
        render_your_input(run.preferences)
        render_fact_checks(checks)
        st.caption("A letter without flags is still not verified: these checks cannot judge tone, "
                   "emphasis or whether a reworded sentence is fair.")
    with review_tab:
        if stale:
            st.warning("This letter is out of date, so it cannot be approved or downloaded. Generate a "
                       "new letter from your approved resume.", title="Out of date", icon=":material/history:")
            return
        if approved:
            st.success("You reviewed and approved this exact letter. Any edit withdraws approval.",
                       title="Approved by you", icon=":material/verified:")
            st.button("Withdraw approval", key="withdraw_letter_approval",
                      on_click=withdraw_letter_approval, disabled=busy)
        else:
            st.checkbox(
                f"I have read the whole letter, checked the {flagged} flagged item(s), and confirm that "
                "every statement about me and the employer is true.",
                key="letter_review_ack", disabled=busy,
            )
            st.button("Approve this letter", key="approve_letter", icon=":material/task_alt:",
                      on_click=approve_letter, disabled=busy or not st.session_state.get("letter_review_ack"))
        render_downloads(
            "cover letter", "letter", prepared_key="letter_pdf", paper_key="letter_paper",
            current_key=svc.letter_export_key(parts, st.session_state.letter_paper),
            txt=plain, txt_name=svc.letter_filename(parts, "txt"),
            prepare=prepare_letter_export, clear=_clear_letter_export, error_key="letter_export_error",
            approved=approved, stale=stale, busy=busy,
        )
        st.markdown("**Plain-text letter**")
        st.code(plain, language=None, wrap_lines=True)


def render_cover_letter_section(problems: list[str], busy: bool, current_fp: str) -> None:
    st.header("Cover letter", icon=":material/mail:")
    st.caption(
        "Write a cover letter for this job from your resume and your own notes. It needs a current "
        "analysis and an approved tailored resume. ResumeAI fact-checks it; you edit and approve it."
    )
    run: svc.CoverLetterRun | None = st.session_state.letter_run
    live_exists = run is not None and not run.is_demo
    blocker = _letter_blocker()

    with st.container(border=True):
        tone_col, english_col = st.columns(2)
        with tone_col:
            st.segmented_control("Tone", list(svc.TONE_LABELS), format_func=svc.TONE_LABELS.get,
                                 key="letter_tone", required=True, disabled=busy, persist_state="session")
        with english_col:
            st.segmented_control("English", list(svc.ENGLISH_LABELS), format_func=svc.ENGLISH_LABELS.get,
                                 key="letter_english", required=True, disabled=busy, persist_state="session")
        st.text_input(
            "Hiring manager's name (optional)", key="letter_manager", max_chars=100,
            disabled=busy or DEMO_READ_ONLY,
            persist_state="session", placeholder="Leave blank for 'Dear Hiring Manager,'",
            help="Only if you know it. ResumeAI never guesses names.",
        )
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
    if run is None:
        st.caption("No cover letter yet.")
        return
    render_letter(run, current_fp, _current_resume_sections(), busy)


# --- Page ---------------------------------------------------------------------------
MODE = svc.mode_config()   # from the server environment only; see app_mode.py
# Public demo: visitors cannot type their own documents or notes (fictional samples only).
DEMO_READ_ONLY = MODE.mode != "live"
settings, problems = svc.config_status()
# Any request in progress (analysis or generation) disables every control.
pending: bool = _busy()
render_sidebar(settings, problems, pending)

st.title("ResumeAI")
st.markdown(
    "Compare a resume with a job description to get a transparent job-fit estimate, "
    "evidence-backed skill gaps and honest rewrite suggestions, then a tailored resume and "
    "cover letter that you review, edit and approve. ResumeAI is instructed never to invent "
    "experience and flags claims it cannot trace to your resume."
)
if MODE.mode != "live":
    st.info(
        "This public demo makes **no AI requests**. Click **View offline demo** to explore a "
        "complete, hand-written example (analysis, tailored resume and cover letter) for a "
        "fictional candidate: edit it, see the fact checks update, approve it and download PDF or "
        "TXT files. The sample results are illustrative examples, not live Claude output. "
        "PDF upload and live AI are available only when you run ResumeAI privately with your "
        "own API key (see the README).\n\nThe resume and job description are fixed fictional "
        "samples here. You can edit the sample tailored resume and cover letter to try the review "
        "workflow; edits stay in this browser tab. Please do not type personal information.",
        title="Public demo mode", icon=":material/public:",
    )
else:
    st.caption(
        ":material/lock: Uploaded PDFs are read locally by ResumeAI (on your computer when you run "
        "it yourself) and the file is never sent anywhere. When you click **Analyse resume**, the "
        "reviewed resume text and the job description are sent to Anthropic and processed by "
        "Claude Sonnet 5.5. Do not include information you are not comfortable sharing. "
        "**View offline demo** sends nothing."
    )

st.header("Your documents", icon=":material/description:")
resume_col, job_col = st.columns(2)
with resume_col:
    if MODE.mode == "live":
        st.segmented_control(
            "Resume input", [PASTE, UPLOAD], key="resume_source", required=True,
            on_change=change_source, disabled=pending,
        )
    else:
        st.session_state.resume_source = PASTE
        st.caption(":material/lock: In the public demo the documents are fixed fictional samples "
                   "(read-only). PDF upload and your own documents are available only when you run "
                   "ResumeAI privately.")
    if MODE.mode == "live" and st.session_state.resume_source == UPLOAD:
        st.file_uploader(
            "Resume PDF", type="pdf", key=uploader_key(), on_change=handle_upload,
            max_upload_size=svc.MAX_PDF_MB, disabled=pending,
            help=(
                f"A text-based PDF, up to {svc.MAX_PDF_MB} MB and {svc.PDF_LIMITS.max_pages} pages. "
                "Scanned PDFs are not supported yet. Uploading replaces the text below."
            ),
        )
        render_document_status()
    st.text_area(
        "Resume", key="resume_text", height=320, max_chars=svc.RESUME_EDITOR_MAX_CHARS,
        disabled=pending or DEMO_READ_ONLY,
        placeholder=("Click Load sample documents or View offline demo." if DEMO_READ_ONLY else
                     "Paste your resume as plain text, or upload a PDF to fill this in."),
    )
    char_count_caption(st.session_state.resume_text, MAX_RESUME_CHARS)
with job_col:
    st.text_area(
        "Job description", key="job_text", height=320, max_chars=MAX_JOB_CHARS,
        disabled=pending or DEMO_READ_ONLY,
        placeholder=("Click Load sample documents or View offline demo." if DEMO_READ_ONLY else
                     "Paste the job description as plain text."),
    )
    char_count_caption(st.session_state.job_text, MAX_JOB_CHARS)

current_fp = svc.fingerprint(st.session_state.resume_text, st.session_state.job_text)
existing: svc.AnalysisRun | None = st.session_state.analysis_run
already_analysed = bool(existing and not existing.is_demo and existing.fingerprint == current_fp)
analyse_disabled = pending or bool(problems) or already_analysed

with st.container(horizontal=True):
    st.button("Analyse resume", key="analyze", type="primary", icon=":material/query_stats:",
              on_click=request_analysis, disabled=analyse_disabled)
    st.button("Load sample documents", key="load_samples", icon=":material/article:",
              on_click=load_samples, disabled=pending)
    st.button("View offline demo", key="show_demo", icon=":material/visibility:",
              on_click=show_demo, disabled=pending, type="secondary" if MODE.mode == "live" else "primary")
    st.button("Clear inputs", key="clear_inputs", icon=":material/backspace:",
              on_click=clear_inputs, disabled=pending)

if MODE.mode != "live":
    st.caption("Live analysis is switched off in this public demo. View offline demo shows a "
               "complete hand-written example instead.")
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

if st.session_state.pending:
    execute_pending_analysis(settings)
elif st.session_state.gen_pending:
    execute_pending_generation(settings)
elif st.session_state.letter_pending:
    execute_pending_cover_letter(settings)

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
if existing is not None or st.session_state.generation_run is not None:
    render_generation_section(settings, problems, pending, current_fp)
if st.session_state.generation_run is not None or st.session_state.letter_run is not None:
    render_cover_letter_section(problems, pending, current_fp)
elif not error:
    with st.container(border=True):
        st.markdown("**No analysis yet**")
        st.caption(
            ("Paste a resume and a job description, then click Analyse resume. To explore a "
             "complete example without an API key, click View offline demo.") if MODE.mode == "live" else
            ("Click View offline demo to load the fictional sample documents and a complete "
             "hand-written example. Nothing is sent anywhere.")
        )

# --- Licence and source code (AGPL-3.0 section 13) ----------------------------------
st.divider()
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
