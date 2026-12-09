# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Frontend service layer: everything app.py needs that is not drawing the UI (Phase 5).

This module never imports Streamlit, so it can be unit-tested with plain pytest.
It reuses the backend instead of duplicating it:

* analyze_match()   (matcher.py)   - validation, prompt, Claude request, evidence checks
* MatchResult       (schemas.py)   - final_score computed in Python
* effective_weights (scoring.py)   - the weights shown in the dashboard
* UsageTracker      (helper.py)    - token and cost records
* extract_pdf_text  (document_parser.py) - local PDF text extraction (Phase 6)
* generate_resume   (resume_generator.py) - tailored resume generation (Phase 7)
* resume_formatter / resume_validator     - local presentation and fact checks (Phase 7)
* generate_cover_letter (cover_letter_generator.py) - cover letters (Phase 8)
* pdf_exporter                            - local PDF rendering of APPROVED content (Phase 8)

Modes (Phase 10)
----------------
app_mode.load_mode_config() decides between the PUBLIC DEMO (default: no AI requests, no
PDF uploads) and PRIVATE LIVE mode (RESUMEAI_MODE=live). The check is repeated here in the
service layer - every run_live_* function and extract_resume_pdf refuse in demo mode - so
a UI bug cannot start a paid request. In an invite-only beta (RESUMEAI_MODE=beta, Phase 11)
each of them also takes the signed-in `viewer` and refuses unless that viewer is invited;
the default viewer is anonymous, so forgetting to pass it fails safe. Live requests also check the per-session spending
limit against a conservative pre-request estimate (cost_estimates.py).

Persistent beta limits (Phase 11 step 2): in a beta deployment, each paid operation also
reserves its worst case in the Postgres ledger (usage_limits.py, per user per UTC day and for
all users per UTC month) before anything is sent, and settles the actual cost afterwards. If
the ledger cannot be reached the operation is refused (fail closed). Private live mode and the
public demo never touch the ledger.

Beta privacy consent (Phase 11 step 3): an invited viewer must have a stored, non-withdrawn
consent to the current privacy notice (privacy_notice.NOTICE_VERSION). consent_blocker() is
checked in every run_live_* after live_blocker and BEFORE the spend reservation, and in
extract_resume_pdf before parsing; a missing consent or an unreachable store refuses (nothing
sent, nothing reserved, no usage). record_consent / withdraw_consent / delete_my_data change it.

Privacy and isolation
---------------------
Nothing here keeps module-level state. Each analysis gets its own UsageTracker, so the
records returned belong to exactly one analysis and one browser session; app.py stores
them in st.session_state. The process-wide helper.usage_tracker is never used by the app.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from dataclasses import asdict

import app_mode
import privacy_notice
import usage_limits
from cost_estimates import Estimate, estimate, estimate_input_tokens, estimate_part_input_tokens, part_worst_usd
from pdf_worker import extract_pdf_isolated
from document_parser import (
    DocumentError,
    DocumentInfo,
    ExtractionResult,
    ParserLimits,
    document_fingerprint,
    extract_pdf_text,
)
from evidence import check_evidence, detect_prompt_injection
from helper import (
    EXAMPLES_DIR,
    ConfigurationError,
    LLMAPIError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMError,
    LLMInvalidOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMTimeoutError,
    LLMTruncatedError,
    Pricing,
    Settings,
    UsageRecord,
    UsageTracker,
    load_example,
    load_settings,
    validate_settings,
)
from matcher import (
    MAX_JOB_CHARS,
    MAX_RESUME_CHARS,
    EvidenceValidationError,
    InputValidationError,
    analyze_match,
    validate_document,
)
from cover_letter_generator import generate_cover_letter
from pdf_exporter import PAPER_LABELS, PdfExportError, render_cover_letter_pdf, render_resume_pdf, safe_filename
from resume_formatter import (
    LETTER_PART_KEYS,
    LETTER_PART_LABELS,
    STYLE_LABELS,
    build_sections,
    cover_letter_parts,
    letter_markdown,
    letter_part_for_location,
    letter_plain_text,
    letter_word_count,
    ordered_keys,
    section_for_location,
    section_headings,
    to_markdown,
    to_plain_text,
)
from resume_generator import GENERATION_MAX_TOKENS, ResumeMergeError, analysis_context, generate_resume
from resume_validator import (
    check_cover_letter,
    check_edited_letter_text,
    check_edited_text,
    check_generated_resume,
    count_levels,
)
from schemas import (
    CoverLetterPreferences,
    CoverLetterResult,
    FactCheck,
    GeneratedCoverLetter,
    GeneratedResume,
    GenerationPreferences,
    MatchResult,
    ResumeAnalysis,
    ResumeGenerationResult,
)

logger = logging.getLogger(__name__)

DEMO_ANALYSIS_FILE = "sample_analysis.json"
DEMO_GENERATION_FILE = "sample_generated_resume.json"
DEMO_COVER_LETTER_FILE = "sample_cover_letter.json"
TONE_LABELS = {"professional": "Professional", "concise": "Concise", "enthusiastic": "Enthusiastic"}
ENGLISH_LABELS = {"british": "British English", "american": "American English"}
SAMPLE_RESUME_FILE = "sample_resume.txt"
SAMPLE_JOB_FILE = "sample_job.txt"

# PDF limits. The parser warns (never truncates) when text exceeds the analysis limit.
PDF_LIMITS = ParserLimits(analysis_char_limit=MAX_RESUME_CHARS)
MAX_PDF_MB = PDF_LIMITS.max_file_bytes // (1024 * 1024)
# The resume editor accepts up to the parser's hard cap, so over-long extracted or
# pasted text is shown and explained (the backend rejects > MAX_RESUME_CHARS) rather
# than silently refused or cut by the text box.
RESUME_EDITOR_MAX_CHARS = PDF_LIMITS.max_text_chars

_DOCUMENT_ERROR_TITLES: dict[str, str] = {
    "empty_file": "Empty file",
    "too_large": "File too large",
    "not_pdf": "Not a PDF",
    "corrupted": "PDF could not be opened",
    "encrypted": "Password-protected PDF",
    "too_many_pages": "Too many pages",
    "no_text": "No text found",
    "too_much_text": "Too much text",
    "unexpected": "PDF could not be processed",
    "disabled": "PDF upload not available",
}


# ---------------------------------------------------------------------------
# Data passed from the service to the UI
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UserError:
    """A safe, human-readable error. Never contains secrets, prompts or document text."""

    title: str
    message: str
    severity: str = "error"  # "error" | "warning"


@dataclass(frozen=True)
class AnalysisRun:
    """One completed analysis shown in the dashboard.

    `usage` holds only this analysis's API records (empty for demo runs). `fingerprint`
    identifies the exact documents analysed, so the UI can tell when results are stale.
    """

    result: MatchResult
    fingerprint: str
    is_demo: bool
    usage: tuple[UsageRecord, ...]
    model: str | None
    completed_at: datetime

    @property
    def cost_usd(self) -> float:
        return sum(r.estimated_cost_usd for r in self.usage)

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.usage)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.usage)


@dataclass(frozen=True)
class DocumentOutcome:
    """Result of reading an uploaded PDF: extracted text OR a safe error. Never billed."""

    result: ExtractionResult | None
    error: UserError | None


@dataclass(frozen=True)
class AnalysisOutcome:
    """What a live analysis attempt produced: a run OR an error, plus any billed usage.

    `usage` is filled even when the attempt failed after the API had already returned
    tokens (e.g. truncated or invalid output), so the session cost stays accurate.
    """

    run: AnalysisRun | None
    error: UserError | None
    usage: tuple[UsageRecord, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fingerprint(resume_text: str, job_text: str) -> str:
    """A short hash of the two documents (surrounding whitespace ignored).

    Stored instead of comparing full texts; used to detect stale results and to
    avoid re-analysing identical documents.
    """
    digest = hashlib.sha256()
    for part in (resume_text.strip(), job_text.strip()):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def escape_markdown(text: str) -> str:
    """Escape Markdown so untrusted text (resume, job, model output) displays literally.

    Prevents injected links, images, HTML-like tags, LaTeX, colour/icon directives
    (":red[...]", ":material/...:") and headings from being rendered.
    """
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def mode_config(viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> app_mode.ModeConfig:
    """This session's mode: the server environment, plus (beta only) the signed-in viewer.

    Nothing the browser sends can change it: the viewer comes from the signed sign-in cookie.
    """
    return app_mode.effective_config(app_mode.load_mode_config(), viewer)


def demo_reason(mode: app_mode.ModeConfig) -> str:
    """Why live AI is off for this session (different wording in an invite-only beta)."""
    return app_mode.BETA_DEMO_REASON if mode.is_beta else app_mode.DEMO_REASON


def config_status(viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> tuple[Settings | None, list[str]]:
    """Return (settings, problems). Problems name variables only, never their values.

    In demo mode no settings are loaded at all: the API key is never read, so it cannot
    be used even if it happens to be present in the environment.
    """
    mode = mode_config(viewer)
    if mode.mode != "live":
        return None, [*mode.problems, demo_reason(mode)]
    if mode.problems:
        return None, list(mode.problems)
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        return None, [str(exc)]
    return settings, validate_settings(settings)


def load_sample_documents() -> tuple[str, str]:
    """The fictional sample resume and job description."""
    return load_example(SAMPLE_RESUME_FILE), load_example(SAMPLE_JOB_FILE)


def check_inputs(resume_text: str, job_text: str) -> UserError | None:
    """Run the backend input validation without any API request."""
    try:
        validate_document(resume_text, "resume", MAX_RESUME_CHARS)
        validate_document(job_text, "job description", MAX_JOB_CHARS)
    except InputValidationError as exc:
        return UserError("Check your input", str(exc), severity="warning")
    return None


def extract_resume_pdf(data: bytes, filename: str | None,
                       viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> DocumentOutcome:
    """Extract resume text from PDF bytes locally. No API request; never raises.

    The caller should drop its reference to `data` afterwards: only the extracted text
    and metadata (DocumentInfo) need to be kept.
    """
    mode = mode_config(viewer)
    if mode.mode == "live" and mode.problems:
        return DocumentOutcome(result=None, error=UserError(
            "Live mode is misconfigured", " ".join(mode.problems), "warning"))
    if mode.mode != "live":
        return DocumentOutcome(result=None, error=UserError(
            _DOCUMENT_ERROR_TITLES["disabled"],
            "PDF upload is switched off in the public demo, because parsing untrusted files on a "
            "shared server is a security risk. Paste text instead.", "warning"))
    refused = consent_blocker(viewer)   # beta only: no parsing without a stored consent
    if refused:
        return DocumentOutcome(result=None, error=refused)
    try:
        return DocumentOutcome(result=_parse_pdf(data, filename, mode.pdf_isolation), error=None)
    except DocumentError as exc:
        severity = "warning" if exc.kind == "no_text" else "error"
        return DocumentOutcome(
            result=None,
            error=UserError(_DOCUMENT_ERROR_TITLES.get(exc.kind, "PDF problem"), exc.message, severity),
        )


def _parse_pdf(data: bytes, filename: str | None, isolated: bool) -> ExtractionResult:
    """The one place that parses PDF bytes: in a separate, resource-limited process
    (pdf_worker.py) unless RESUMEAI_PDF_ISOLATION=off."""
    if isolated:
        return extract_pdf_isolated(data, filename, asdict(PDF_LIMITS))
    return extract_pdf_text(data, filename, PDF_LIMITS)


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def friendly_error(exc: BaseException) -> UserError:
    """Translate any exception into a safe message for the UI (no tracebacks)."""
    if isinstance(exc, InputValidationError):
        return UserError("Check your input", str(exc), severity="warning")
    if isinstance(exc, ConfigurationError):
        return UserError(
            "API not configured",
            f"{exc} Add the values to your .env file and restart the app. "
            "You can still explore the offline demo analysis.",
        )
    if isinstance(exc, LLMAuthenticationError):
        return UserError("Authentication failed", f"{exc} The key itself is never displayed.")
    if isinstance(exc, LLMRateLimitError):
        return UserError("Rate limit reached", str(exc), severity="warning")
    if isinstance(exc, (LLMTimeoutError, LLMConnectionError)):
        return UserError("Network problem", f"{exc} Your documents were not lost; try again.")
    if isinstance(exc, LLMRefusalError):
        return UserError(
            "Claude declined this request",
            "The documents may contain content that triggered a safety check"
            + (f" (category: {exc.category})." if exc.category else ".")
            + " Review the text and try again.",
        )
    if isinstance(exc, LLMTruncatedError):
        return UserError("Analysis was cut off", f"{exc} Try shortening the documents.")
    if isinstance(exc, (LLMInvalidOutputError, LLMEmptyResponseError)):
        return UserError(
            "Invalid analysis returned",
            f"{exc} Nothing was shown because the response failed validation. Try again.",
        )
    if isinstance(exc, LLMAPIError):
        return UserError("Anthropic API error", str(exc))
    if isinstance(exc, EvidenceValidationError):
        return UserError("Evidence could not be verified", str(exc))
    if isinstance(exc, LLMError):
        return UserError("Analysis failed", str(exc))
    # Unknown error: log the type only (its message could contain document text).
    logger.error("Unexpected analysis error: %s", type(exc).__name__)
    return UserError("Unexpected error", "Something went wrong while analysing. Please try again.")


# ---------------------------------------------------------------------------
# Live-mode and spending guards (Phase 10)
# ---------------------------------------------------------------------------
def estimate_analysis(resume_text: str, job_text: str, settings: Settings | None) -> Estimate:
    pricing = settings.pricing if settings else Pricing()
    return estimate("analysis", estimate_input_tokens("analysis", resume_text, job_text), pricing)


def estimate_generation(resume_text: str, job_text: str, analysis_run: AnalysisRun | None,
                        settings: Settings | None) -> Estimate:
    pricing = settings.pricing if settings else Pricing()
    context = analysis_context(analysis_run.result.analysis) if analysis_run else None
    return estimate("resume", estimate_input_tokens("resume", resume_text, job_text, context=context), pricing)


def estimate_cover_letter(resume_text: str, job_text: str, analysis_run: AnalysisRun | None,
                          tailored: str | None, notes: str | None, settings: Settings | None) -> Estimate:
    pricing = settings.pricing if settings else Pricing()
    context = analysis_context(analysis_run.result.analysis) if analysis_run else None
    return estimate("cover_letter", estimate_input_tokens(
        "cover_letter", resume_text, job_text, context=context, tailored=tailored, notes=notes), pricing)


def live_blocker(worst_usd: float, spent_usd: float,
                 viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> UserError | None:
    """Why a paid request must not be sent now, or None. Checked BEFORE every request."""
    mode = mode_config(viewer)
    if mode.mode != "live":
        return UserError("Live AI is switched off", demo_reason(mode), "warning")
    if mode.problems:
        return UserError("Live mode is misconfigured", " ".join(mode.problems), "warning")
    budget = mode.session_budget_usd
    if spent_usd + worst_usd > budget:
        return UserError(
            "Session spending limit reached",
            f"This request could cost up to ${worst_usd:.2f} (worst case), and this browser session "
            f"has already used about ${spent_usd:.2f} of its ${budget:.2f} limit "
            f"({app_mode.BUDGET_VARIABLE}). Nothing was sent. The limit is a client-side estimate, "
            "not a billing cap: also set a spend limit in the Anthropic Console.", "warning")
    return None


# ---------------------------------------------------------------------------
# Persistent beta spending limits (Phase 11 step 2)
# ---------------------------------------------------------------------------
def limit_store() -> usage_limits.PostgresLimitStore:
    """The beta usage ledger, built from the environment at use time (tests replace this)."""
    return usage_limits.PostgresLimitStore(app_mode.database_url())


class _LimitStore(Protocol):
    """What the beta needs from a spending-limit store (PostgresLimitStore or a test fake)."""
    def reserve(self, user_hash: str, worst_usd: float, limits: usage_limits.Limits) -> usage_limits.Reservation: ...
    def settle(self, reservation: usage_limits.Reservation, actual_usd: float) -> None: ...


@dataclass(frozen=True)
class _BetaHold:
    """A reservation that must be settled after the paid operation."""
    store: _LimitStore
    reservation: usage_limits.Reservation


_STORE_DOWN = UserError(
    "Spending checks unavailable",
    "The beta's spending limits could not be checked right now, so nothing was sent to Anthropic "
    "and nothing was charged. Please try again later.")


def _limit_error(exc: usage_limits.LimitExceeded) -> UserError:
    if exc.scope == "user_daily":
        return UserError(
            "Daily limit reached",
            f"Your beta allowance for today is used up: about ${exc.used_usd:.2f} of ${exc.limit_usd:.2f} "
            "is used or reserved, and this request could cost more than what is left. Nothing was sent. "
            "The allowance resets at midnight UTC.", "warning")
    # No amounts here: the monthly pool is shared, so its total is other people's usage.
    return UserError(
        "Beta monthly limit reached",
        "The beta's shared monthly allowance is used up, so this request could not be covered. "
        "Nothing was sent. The allowance resets on the 1st of next month (UTC).", "warning")


def _reserve_beta_spend(worst_usd: float, viewer: app_mode.Viewer) -> tuple[_BetaHold | None, UserError | None]:
    """Reserve `worst_usd` in the persistent ledger (beta only). Returns (hold, None) or (None, error).

    Not beta -> (None, None): private live mode and the demo never touch the store.
    """
    mode = mode_config(viewer)
    if not mode.is_beta:
        return None, None
    if not mode.invited or viewer.email is None:   # live_blocker already refused; defence in depth
        return None, UserError("Live AI is switched off", demo_reason(mode), "warning")
    limits = usage_limits.Limits(mode.user_daily_limit_usd, mode.global_monthly_limit_usd)
    try:
        user = usage_limits.pseudonymise(viewer.email, app_mode.user_hash_key())
        store = limit_store()
        reservation = store.reserve(user, worst_usd, limits)
    except usage_limits.LimitExceeded as exc:
        logger.info("Beta spending limit reached (%s)", exc.scope)
        return None, _limit_error(exc)
    except Exception as exc:  # noqa: BLE001 - fail closed on anything unexpected
        logger.warning("Spending-limit reservation failed (%s); nothing was sent.", type(exc).__name__)
        return None, _STORE_DOWN
    return _BetaHold(store, reservation), None


# ---------------------------------------------------------------------------
# Beta privacy consent and data deletion (Phase 11 step 3)
# ---------------------------------------------------------------------------
def consent_store() -> usage_limits.PostgresLimitStore:
    """The beta consent log (same database as the ledger), built at use time (tests replace this)."""
    return usage_limits.PostgresLimitStore(app_mode.database_url())


class _ConsentStore(Protocol):
    """What the beta needs from a consent store (PostgresLimitStore or a test fake)."""
    def has_consent(self, user_hash: str, version: str) -> bool: ...
    def record_consent(self, user_hash: str, version: str) -> None: ...
    def withdraw_consent(self, user_hash: str) -> None: ...
    def delete_user_data(self, user_hash: str) -> None: ...


CONSENT_NEEDED_TITLE = "Consent needed"
PRIVACY_DOWN_TITLE = "Privacy checks unavailable"
_CONSENT_NEEDED = UserError(
    CONSENT_NEEDED_TITLE,
    "Please read the privacy notice and agree to it before using live AI or PDF upload. "
    "Nothing was sent to Anthropic.", "warning")
_PRIVACY_DOWN = UserError(
    PRIVACY_DOWN_TITLE,
    "Your privacy consent could not be checked or changed right now, so nothing was sent to Anthropic "
    "and nothing was changed. Please try again later.")
_NOT_INVITED = UserError(
    "Not available", "Privacy settings are only for signed-in, invited beta users.", "warning")


def _invited_beta_hash(viewer: app_mode.Viewer) -> tuple[bool, str | None]:
    """(is an invited beta viewer, pseudonym). The pseudonym is None if it cannot be computed."""
    mode = mode_config(viewer)
    if not mode.is_beta or not mode.invited or viewer.email is None:
        return False, None
    try:
        return True, usage_limits.pseudonymise(viewer.email, app_mode.user_hash_key())
    except Exception as exc:  # noqa: BLE001 - e.g. no key: fail closed
        logger.warning("Pseudonym unavailable (%s).", type(exc).__name__)
        return True, None


def consent_blocker(viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> UserError | None:
    """Why an invited beta viewer may not use live features yet, or None.

    Only invited beta viewers are checked (everyone else: None; they are refused elsewhere).
    No stored consent for the current notice -> "Consent needed"; any store error ->
    "Privacy checks unavailable" (fail closed).
    """
    invited, user = _invited_beta_hash(viewer)
    if not invited:
        return None
    if user is None:
        return _PRIVACY_DOWN
    try:
        granted = consent_store().has_consent(user, privacy_notice.NOTICE_VERSION)
    except Exception as exc:  # noqa: BLE001 - fail closed on anything unexpected
        logger.warning("Consent check failed (%s); nothing was sent.", type(exc).__name__)
        return _PRIVACY_DOWN
    return None if granted is True else _CONSENT_NEEDED


def _change_consent(viewer: app_mode.Viewer, action: str) -> UserError | None:
    invited, user = _invited_beta_hash(viewer)
    if not invited:
        return _NOT_INVITED
    if user is None:
        return _PRIVACY_DOWN
    try:
        store = consent_store()
        if action == "record":
            store.record_consent(user, privacy_notice.NOTICE_VERSION)
        elif action == "withdraw":
            store.withdraw_consent(user)
        else:
            store.delete_user_data(user)
    except Exception as exc:  # noqa: BLE001 - fail closed, log the type only
        logger.warning("Privacy action '%s' failed (%s).", action, type(exc).__name__)
        return _PRIVACY_DOWN
    logger.info("Privacy action '%s' completed.", action)
    return None


def record_consent(viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> UserError | None:
    """Store this invited viewer's consent to the current notice. None on success."""
    return _change_consent(viewer, "record")


def withdraw_consent(viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> UserError | None:
    """Withdraw this invited viewer's consent: live features stop until they agree again."""
    return _change_consent(viewer, "withdraw")


def delete_my_data(viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> UserError | None:
    """Delete the consent rows and unlink the ledger rows of this invited viewer (one transaction).

    The caller clears the session's content and signs the viewer out afterwards.
    """
    return _change_consent(viewer, "delete")


def privacy_notice_markdown(mode: app_mode.ModeConfig) -> str:
    """The beta privacy notice with this deployment's contact, region and limits."""
    return privacy_notice.notice_markdown(
        mode.privacy_contact, mode.data_region,
        daily_limit_usd=mode.user_daily_limit_usd, monthly_limit_usd=mode.global_monthly_limit_usd)


def _no_response_failure(exc: BaseException | None) -> bool:
    """True if a request failed WITHOUT a response (timeout / connection error after the SDK's
    retries). Such a request may still have been billed, but no usage record exists for it."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        details = getattr(exc, "details", None)
        if isinstance(exc, LLMError) and details is not None and details.status is None:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _settle_beta_spend(hold: _BetaHold | None, tracker: UsageTracker,
                       failure: BaseException | None = None) -> None:
    """Replace the reserved worst case with the estimated actual cost. Never raises.

    After a no-response failure the reservation is left unsettled, so it keeps counting at its
    worst case: the actual cost is unknown and may be more than the usage records show.
    """
    if hold is None:
        return
    if _no_response_failure(failure):
        logger.info("Request failed without a response; the reservation keeps its worst case.")
        return
    actual = sum(record.estimated_cost_usd for record in tracker.records)
    try:
        hold.store.settle(hold.reservation, actual)
    except Exception as exc:  # noqa: BLE001 - the result must not be lost
        logger.warning("Spending-limit settlement failed (%s); the reservation keeps counting at its "
                       "worst case.", type(exc).__name__)


# ---------------------------------------------------------------------------
# Running analyses
# ---------------------------------------------------------------------------
def run_live_analysis(resume_text: str, job_text: str, settings: Settings | None, *,
                      spent_usd: float = 0.0,
                      viewer: app_mode.Viewer = app_mode.ANONYMOUS) -> AnalysisOutcome:
    """Run ONE live analysis with a private UsageTracker and never raise.

    Every exception becomes an AnalysisOutcome.error. Usage records are returned in
    both the success and the failure case, including validation retries. Refuses (no
    request) in demo mode or when the session spending limit could be exceeded;
    `spent_usd` is everything this session has already used, failed attempts included.
    """
    worst = estimate_analysis(resume_text, job_text, settings).worst_usd
    blocked = live_blocker(worst, spent_usd, viewer) or consent_blocker(viewer)
    if blocked:
        return AnalysisOutcome(run=None, error=blocked)
    hold, refused = _reserve_beta_spend(worst, viewer)   # beta only; nothing sent if refused
    if refused:
        return AnalysisOutcome(run=None, error=refused)
    tracker = UsageTracker()  # private to this analysis - never the process-wide tracker
    failure: BaseException | None = None
    try:
        if settings is None:
            raise ConfigurationError("Configuration could not be loaded.")
        result = analyze_match(resume_text, job_text, settings=settings, tracker=tracker)
    except Exception as exc:  # noqa: BLE001 - every failure must reach the UI safely
        failure = exc
        return AnalysisOutcome(run=None, error=friendly_error(exc), usage=tuple(tracker.records))
    finally:
        _settle_beta_spend(hold, tracker, failure)

    usage = tuple(tracker.records)
    run = AnalysisRun(
        result=result,
        fingerprint=fingerprint(resume_text, job_text),
        is_demo=False,
        usage=usage,
        model=usage[-1].model if usage else settings.anthropic_model,
        completed_at=datetime.now(timezone.utc),
    )
    return AnalysisOutcome(run=run, error=None, usage=usage)


def load_demo_run() -> AnalysisRun:
    """Build the offline demo from the fictional samples. Zero API requests, zero cost.

    The analysis is the hand-written examples/sample_analysis.json, checked with the
    same evidence checker as a live result. It is marked is_demo and carries no usage.
    """
    resume, job = load_sample_documents()
    analysis = ResumeAnalysis.model_validate_json(
        (EXAMPLES_DIR / DEMO_ANALYSIS_FILE).read_text(encoding="utf-8")
    )
    issues = detect_prompt_injection([("resume", resume), ("job_description", job)])
    result = MatchResult(analysis=analysis, evidence_issues=issues + check_evidence(analysis, resume, job))
    return AnalysisRun(
        result=result,
        fingerprint=fingerprint(resume, job),
        is_demo=True,
        usage=(),
        model=None,
        completed_at=datetime.now(timezone.utc),
    )


def usage_summary(records: list[UsageRecord] | tuple[UsageRecord, ...]) -> dict[str, float | int]:
    """Totals for a list of usage records (one analysis or a whole session)."""
    return {
        "requests": len(records),
        "input_tokens": sum(r.input_tokens for r in records),
        "output_tokens": sum(r.output_tokens for r in records),
        "cost_usd": sum(r.estimated_cost_usd for r in records),
    }


def score_band(score: int) -> str:
    """The rubric band label for a 0-100 category score (prompts.SCORING_RUBRIC)."""
    if score >= 90:
        return "Strong"
    if score >= 70:
        return "Good"
    if score >= 40:
        return "Partial"
    if score >= 1:
        return "Weak"
    return "None"


# ---------------------------------------------------------------------------
# Resume generation (Phase 7)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GenerationRun:
    """One generated resume shown in the dashboard.

    `fingerprint` identifies the documents it was generated from (stale detection);
    `usage` holds only this generation's API records (empty for the demo).
    """

    result: ResumeGenerationResult
    fingerprint: str
    preferences: GenerationPreferences
    is_demo: bool
    usage: tuple[UsageRecord, ...]
    model: str | None
    completed_at: datetime

    @property
    def resume(self) -> GeneratedResume:
        return self.result.resume

    @property
    def sections(self) -> dict[str, str]:
        """Generated plain-text section bodies (before any user edits)."""
        return build_sections(self.result.resume)

    @property
    def cost_usd(self) -> float:
        return sum(r.estimated_cost_usd for r in self.usage)


@dataclass(frozen=True)
class GenerationOutcome:
    run: GenerationRun | None
    error: UserError | None
    usage: tuple[UsageRecord, ...] = field(default_factory=tuple)


def generation_blocker(resume_text: str, job_text: str, analysis_run: AnalysisRun | None) -> str | None:
    """Why a live generation is not allowed right now, or None if it is.

    Generation needs a current LIVE analysis of exactly these documents: never the demo
    analysis and never a stale one.
    """
    if analysis_run is None:
        return "Analyse your resume first: generation uses the analysis as context."
    if analysis_run.is_demo:
        return ("The offline demo analysis cannot be used for a live generation. Run a live "
                "analysis of your documents first.")
    if analysis_run.fingerprint != fingerprint(resume_text, job_text):
        return ("Your documents changed after the analysis. Analyse them again before generating, "
                "so the resume is based on current results.")
    problem = check_inputs(resume_text, job_text)
    return problem.message if problem else None


def run_live_generation(
    resume_text: str,
    job_text: str,
    analysis_run: AnalysisRun | None,
    preferences: GenerationPreferences,
    settings: Settings | None,
    *,
    spent_usd: float = 0.0,
    viewer: app_mode.Viewer = app_mode.ANONYMOUS,
) -> GenerationOutcome:
    """Run ONE live generation (two sequential requests) with a private UsageTracker; never raise.

    The session limit is checked before the generation (worst case of both requests) and
    again before EACH request (already used + that request's worst case). A failure in
    either request returns no resume; usage of everything sent is returned either way.
    """
    blocker = generation_blocker(resume_text, job_text, analysis_run)
    if blocker or analysis_run is None:
        return GenerationOutcome(run=None, error=UserError("Cannot generate yet", blocker or "", "warning"))
    worst_total = estimate_generation(resume_text, job_text, analysis_run, settings).worst_usd
    blocked = live_blocker(worst_total, spent_usd, viewer) or consent_blocker(viewer)
    if blocked:
        return GenerationOutcome(run=None, error=blocked)
    hold, refused = _reserve_beta_spend(worst_total, viewer)   # once, for both requests
    if refused:
        return GenerationOutcome(run=None, error=refused)
    tracker = UsageTracker()  # private to this generation
    pricing = settings.pricing if settings else Pricing()
    context = analysis_context(analysis_run.result.analysis)

    def before_part(part, used_usd: float) -> None:  # type: ignore[no-untyped-def]
        worst = part_worst_usd(part.name, estimate_part_input_tokens(
            part.name, resume_text, job_text, context=context), pricing)
        refused = live_blocker(worst, spent_usd + used_usd, viewer)
        if refused:
            raise GenerationBudgetStop(refused)

    failure: BaseException | None = None
    try:
        if settings is None:
            raise ConfigurationError("Configuration could not be loaded.")
        result = generate_resume(
            resume_text, job_text, analysis_run.result.analysis, preferences,
            settings=settings, tracker=tracker, before_request=before_part,
        )
    except Exception as exc:  # noqa: BLE001 - every failure must reach the UI safely
        failure = exc
        return GenerationOutcome(run=None, error=_generation_error(exc), usage=tuple(tracker.records))
    finally:
        _settle_beta_spend(hold, tracker, failure)
    usage = tuple(tracker.records)
    run = GenerationRun(
        result=result,
        fingerprint=fingerprint(resume_text, job_text),
        preferences=preferences,
        is_demo=False,
        usage=usage,
        model=usage[-1].model if usage else settings.anthropic_model,
        completed_at=datetime.now(timezone.utc),
    )
    return GenerationOutcome(run=run, error=None, usage=usage)


class GenerationBudgetStop(Exception):
    """The session limit refused the next generation request; nothing more was sent."""

    def __init__(self, error: UserError) -> None:
        super().__init__(error.title)
        self.error = error


def _generation_error(exc: BaseException) -> UserError:
    """friendly_error(), reworded where the analysis wording would be wrong.

    When the first of the two requests already succeeded, say so: no partial resume is
    shown, its usage is still counted, and nothing is retried automatically.
    """
    error = _base_generation_error(exc)
    if getattr(exc, "generation_parts_completed", 0):
        error = UserError(error.title, error.message + (
            " The first of the two generation requests had completed, but no resume is shown "
            "because it would be incomplete. Its usage is included in your session total."),
            error.severity)
    return error


def _base_generation_error(exc: BaseException) -> UserError:
    if isinstance(exc, GenerationBudgetStop):
        return exc.error
    if isinstance(exc, ResumeMergeError):
        return UserError(
            "Invalid resume returned",
            "The two parts of the generated resume could not be combined into a valid resume, "
            "so nothing was shown. Try again.",
        )
    if isinstance(exc, (LLMInvalidOutputError, LLMEmptyResponseError)):
        return UserError(
            "Invalid resume returned",
            "Claude's reply did not match the resume format, so nothing was shown. Try again.",
        )
    if isinstance(exc, LLMTruncatedError):
        return UserError(
            "Generation was cut off",
            "The resume was longer than the output limit. Shorten the original resume and try again.",
        )
    return friendly_error(exc)


def load_demo_generation() -> GenerationRun:
    """The illustrative generated resume for the fictional samples. Zero API requests.

    Fact-checked with the same validator as live output; marked is_demo, no usage.
    """
    resume_text, job_text = load_sample_documents()
    data = json.loads((EXAMPLES_DIR / DEMO_GENERATION_FILE).read_text(encoding="utf-8"))
    generated = GeneratedResume.model_validate_json(json.dumps(data["resume"]))
    result = ResumeGenerationResult(
        resume=generated, fact_checks=check_generated_resume(generated, resume_text, job_text)
    )
    return GenerationRun(
        result=result,
        fingerprint=fingerprint(resume_text, job_text),
        preferences=GenerationPreferences(),
        is_demo=True,
        usage=(),
        model=None,
        completed_at=datetime.now(timezone.utc),
    )


def merged_sections(run: GenerationRun, edits: Mapping[str, str]) -> dict[str, str]:
    """Generated sections with the user's edits applied (edits win)."""
    sections = run.sections
    sections.update({key: text for key, text in edits.items() if key in sections})
    return sections


def edited_keys(run: GenerationRun, edits: Mapping[str, str]) -> set[str]:
    generated = run.sections
    return {k for k, v in edits.items() if k in generated and v.strip() != generated[k].strip()}


def current_fact_checks(
    run: GenerationRun, edits: Mapping[str, str], resume_text: str, job_text: str
) -> list[FactCheck]:
    """Fact checks for what the user sees now.

    Checks of generated sections the user has edited no longer apply, so they are replaced
    by text checks of the edited section (new numbers or job-only terms need review).
    """
    changed = edited_keys(run, edits)
    checks = [c for c in run.result.fact_checks if section_for_location(c.location) not in changed]
    for key in sorted(changed):
        checks += check_edited_text(f"{key} (edited)", edits[key], resume_text, job_text)
    return checks


def content_hash(sections: Mapping[str, str]) -> str:
    """Identifies the resume CONTENT (not its order), so approval survives a style change
    but not an edit."""
    digest = hashlib.sha256()
    for key in sorted(sections):
        digest.update(f"{key}\x00{sections[key].strip()}\x00".encode("utf-8"))
    return digest.hexdigest()[:16]


def render_resume(run: GenerationRun, sections: Mapping[str, str], style: str) -> tuple[str, str]:
    """(plain text, escaped preview Markdown) for the given sections and style. Local, free."""
    headings = section_headings(run.resume, style)  # type: ignore[arg-type]
    return (
        to_plain_text(sections, headings, style),  # type: ignore[arg-type]
        to_markdown(sections, headings, style, escape_markdown),  # type: ignore[arg-type]
    )



# ---------------------------------------------------------------------------
# Exports (Phase 8): PDF and TXT of APPROVED content, rendered locally
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreparedExport:
    """PDF bytes prepared for one exact (content, layout, paper) combination.

    `key` identifies what was rendered; the app only offers the download while the key
    still matches the current approved content and settings.
    """

    key: str
    data: bytes
    filename: str
    page_count: int
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ExportOutcome:
    export: PreparedExport | None
    error: UserError | None


def export_blocker(approved: bool, stale: bool) -> str | None:
    if stale:
        return "This document is out of date, so it cannot be exported."
    if not approved:
        return "Review and approve this exact version to enable downloads."
    return None


def _candidate_name(header: str) -> str:
    lines = [line.strip() for line in header.splitlines() if line.strip()]
    return lines[0] if lines else ""


def resume_export_key(sections: Mapping[str, str], style: str, paper: str) -> str:
    return f"resume:{content_hash(sections)}:{style}:{paper}"


def resume_filename(sections: Mapping[str, str], style: str, extension: str) -> str:
    label = {"ats": "ATS", "modern": "Modern", "graduate": "Graduate"}.get(style, "")
    name = _candidate_name(sections.get("header", ""))
    return safe_filename(name, "Resume", label, extension=extension)  # type: ignore[arg-type]


def _export_error(exc: BaseException) -> UserError:
    if isinstance(exc, PdfExportError):
        return UserError("Cannot create the PDF", exc.message, "warning")
    logger.error("PDF export failed (%s)", type(exc).__name__)  # never the document text
    return UserError("PDF export failed", "The PDF could not be created. The TXT download still works.")


def prepare_resume_pdf(run: GenerationRun, sections: Mapping[str, str], style: str, paper: str) -> ExportOutcome:
    """Render exactly `sections` (the approved, possibly edited text) as a PDF. No API calls."""
    try:
        headings = section_headings(run.resume, style)  # type: ignore[arg-type]
        result = render_resume_pdf(sections, headings, style, paper)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 - every failure must reach the UI safely
        return ExportOutcome(None, _export_error(exc))
    return ExportOutcome(PreparedExport(
        key=resume_export_key(sections, style, paper), data=result.data,
        filename=resume_filename(sections, style, "pdf"), page_count=result.page_count, notes=result.notes,
    ), None)


def letter_export_key(parts: Mapping[str, str], paper: str) -> str:
    return f"letter:{content_hash(parts)}:{paper}"


def letter_filename(parts: Mapping[str, str], extension: str) -> str:
    return safe_filename(_candidate_name(parts.get("header", "")), "Cover_letter", extension=extension)  # type: ignore[arg-type]


def prepare_letter_pdf(parts: Mapping[str, str], paper: str) -> ExportOutcome:
    try:
        result = render_cover_letter_pdf(parts, paper)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        return ExportOutcome(None, _export_error(exc))
    return ExportOutcome(PreparedExport(
        key=letter_export_key(parts, paper), data=result.data, filename=letter_filename(parts, "pdf"),
        page_count=result.page_count, notes=result.notes,
    ), None)


# ---------------------------------------------------------------------------
# Cover letters (Phase 8)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoverLetterRun:
    """One generated cover letter.

    `fingerprint` = the documents; `resume_hash` = content hash of the approved tailored
    resume it was written from. If either changes, the letter is stale.
    """

    result: CoverLetterResult
    fingerprint: str
    resume_hash: str
    preferences: CoverLetterPreferences
    is_demo: bool
    usage: tuple[UsageRecord, ...]
    model: str | None
    completed_at: datetime

    @property
    def letter(self) -> GeneratedCoverLetter:
        return self.result.letter

    @property
    def parts(self) -> dict[str, str]:
        return cover_letter_parts(self.result.letter)

    @property
    def cost_usd(self) -> float:
        return sum(r.estimated_cost_usd for r in self.usage)


@dataclass(frozen=True)
class CoverLetterOutcome:
    run: CoverLetterRun | None
    error: UserError | None
    usage: tuple[UsageRecord, ...] = field(default_factory=tuple)


def cover_letter_blocker(
    resume_text: str,
    job_text: str,
    analysis_run: AnalysisRun | None,
    generation_run: GenerationRun | None,
    resume_sections: Mapping[str, str] | None,
    approved_hash: str | None,
) -> str | None:
    """Why a live cover letter is not allowed now, or None.

    Needs a current live analysis AND an approved, non-stale tailored resume.
    """
    blocker = generation_blocker(resume_text, job_text, analysis_run)
    if blocker:
        return blocker
    if generation_run is None or resume_sections is None:
        return "Generate and approve a tailored resume first: the letter is based on it."
    if generation_run.fingerprint != fingerprint(resume_text, job_text):
        return "The tailored resume is out of date. Generate and approve a new one first."
    if approved_hash is None or approved_hash != content_hash(resume_sections):
        return "Approve the current version of your tailored resume first (Review and download tab)."
    return None


def tailored_resume_text(run: GenerationRun, sections: Mapping[str, str], style: str) -> str:
    return to_plain_text(sections, section_headings(run.resume, style), style)  # type: ignore[arg-type]


def run_live_cover_letter(
    resume_text: str,
    job_text: str,
    analysis_run: AnalysisRun | None,
    generation_run: GenerationRun | None,
    resume_sections: Mapping[str, str] | None,
    approved_hash: str | None,
    style: str,
    preferences: CoverLetterPreferences,
    settings: Settings | None,
    *,
    spent_usd: float = 0.0,
    viewer: app_mode.Viewer = app_mode.ANONYMOUS,
) -> CoverLetterOutcome:
    """Run ONE live cover letter generation with a private UsageTracker and never raise."""
    blocker = cover_letter_blocker(resume_text, job_text, analysis_run, generation_run,
                                   resume_sections, approved_hash)
    if blocker or analysis_run is None or generation_run is None or resume_sections is None:
        return CoverLetterOutcome(None, UserError("Cannot write a cover letter yet", blocker or "", "warning"))
    tailored = tailored_resume_text(generation_run, resume_sections, style)
    worst = estimate_cover_letter(resume_text, job_text, analysis_run, tailored, preferences.user_context,
                                  settings).worst_usd
    blocked = live_blocker(worst, spent_usd, viewer) or consent_blocker(viewer)
    if blocked:
        return CoverLetterOutcome(None, blocked)
    hold, refused = _reserve_beta_spend(worst, viewer)
    if refused:
        return CoverLetterOutcome(None, refused)
    tracker = UsageTracker()
    failure: BaseException | None = None
    try:
        if settings is None:
            raise ConfigurationError("Configuration could not be loaded.")
        result = generate_cover_letter(
            resume_text, job_text, analysis_run.result.analysis, tailored, preferences,
            settings=settings, tracker=tracker,
        )
    except Exception as exc:  # noqa: BLE001 - every failure must reach the UI safely
        failure = exc
        return CoverLetterOutcome(None, _letter_error(exc), tuple(tracker.records))
    finally:
        _settle_beta_spend(hold, tracker, failure)
    usage = tuple(tracker.records)
    run = CoverLetterRun(
        result=result, fingerprint=fingerprint(resume_text, job_text),
        resume_hash=content_hash(resume_sections), preferences=preferences, is_demo=False,
        usage=usage, model=usage[-1].model if usage else settings.anthropic_model,
        completed_at=datetime.now(timezone.utc),
    )
    return CoverLetterOutcome(run, None, usage)


def _letter_error(exc: BaseException) -> UserError:
    if isinstance(exc, (LLMInvalidOutputError, LLMEmptyResponseError)):
        return UserError("Invalid cover letter returned",
                         "Claude's reply did not match the cover letter format, so nothing was shown. Try again.")
    if isinstance(exc, LLMTruncatedError):
        return UserError("Cover letter was cut off",
                         "The letter was longer than the output limit. Try again, or shorten your notes.")
    if isinstance(exc, InputValidationError):
        return UserError("Cannot write a cover letter yet", str(exc), "warning")
    return friendly_error(exc)


def load_demo_cover_letter() -> CoverLetterRun:
    """The illustrative letter for the fictional samples, written from the demo resume. Free."""
    resume_text, job_text = load_sample_documents()
    data = json.loads((EXAMPLES_DIR / DEMO_COVER_LETTER_FILE).read_text(encoding="utf-8"))
    preferences = CoverLetterPreferences.model_validate(data["preferences"])
    letter = GeneratedCoverLetter.model_validate_json(json.dumps(data["letter"]))
    result = CoverLetterResult(letter=letter, fact_checks=check_cover_letter(
        letter, resume_text, job_text, preferences.user_context, preferences.hiring_manager))
    return CoverLetterRun(
        result=result, fingerprint=fingerprint(resume_text, job_text),
        resume_hash=content_hash(load_demo_generation().sections), preferences=preferences,
        is_demo=True, usage=(), model=None, completed_at=datetime.now(timezone.utc),
    )


def merged_letter_parts(run: CoverLetterRun, edits: Mapping[str, str]) -> dict[str, str]:
    parts = run.parts
    parts.update({key: text for key, text in edits.items() if key in parts})
    return parts


def letter_edited_keys(run: CoverLetterRun, edits: Mapping[str, str]) -> set[str]:
    generated = run.parts
    return {k for k, v in edits.items() if k in generated and v.strip() != generated[k].strip()}


def current_letter_checks(
    run: CoverLetterRun, edits: Mapping[str, str], resume_text: str, job_text: str
) -> list[FactCheck]:
    """Checks for the letter as it is now: edited parts are re-checked as your own text."""
    changed = letter_edited_keys(run, edits)
    checks = [c for c in run.result.fact_checks if letter_part_for_location(c.location) not in changed]
    for key in sorted(changed):
        checks += check_edited_letter_text(
            f"{key} (edited)", edits[key], resume_text, job_text,
            run.preferences.user_context, run.preferences.hiring_manager,
        )
    return checks


def letter_is_stale(run: CoverLetterRun, current_fp: str, resume_sections: Mapping[str, str] | None) -> bool:
    """Stale when the documents OR the tailored resume content changed since writing it."""
    return (run.fingerprint != current_fp or resume_sections is None
            or run.resume_hash != content_hash(resume_sections))


def render_letter(parts: Mapping[str, str]) -> tuple[str, str]:
    """(plain text, escaped preview Markdown). Local, free."""
    return letter_plain_text(parts), letter_markdown(parts, escape_markdown)
