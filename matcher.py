# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Resume matching engine (Phase 4).

Pipeline for one analysis (exactly one structured API request in the normal case):

    validate inputs  ->  build prompt  ->  llm_json(ResumeAnalysis)  ->  check evidence
    (Python, free)      (prompts.py)      (helper.py, 1 request)       (evidence.py, free)
                                                                            |
                                          MatchResult(final_score computed in scoring.py)

Responsibilities are split so each step can be tested and reused on its own:
  * prompts.py   - what we ask Claude.
  * helper.py    - how we talk to the API (retries, errors, usage and cost tracking).
  * schemas.py   - the shape of the answer (Pydantic).
  * evidence.py  - whether quotes really appear in the documents.
  * scoring.py   - the weighted final score (pure arithmetic, no API access).

Error handling: input problems raise InputValidationError BEFORE any API request.
API problems raise helper.LLMError subclasses (unchanged). Unsupported evidence is
flagged on the result; with strict_evidence=True it raises EvidenceValidationError.
"""

from __future__ import annotations

import logging

import anthropic

from evidence import check_evidence, detect_prompt_injection
from helper import Effort, Settings, UsageTracker, llm_json
from prompts import ANALYSIS_SYSTEM_PROMPT, build_analysis_prompt
from schemas import MatchResult, ResumeAnalysis
from scoring import SCORE_WEIGHTS, weighted_score

__all__ = [
    "ANALYSIS_EFFORT", "ANALYSIS_MAX_TOKENS", "MAX_JOB_CHARS", "MAX_RESUME_CHARS",
    "MIN_DOCUMENT_CHARS", "SCORE_WEIGHTS", "EvidenceValidationError", "InputValidationError",
    "MatchingError", "analyze_match", "calculate_fit_score", "validate_document", "weighted_score",
]

logger = logging.getLogger(__name__)

# --- Input limits ------------------------------------------------------------
# About 4 characters per token in English, so 30,000 characters is roughly 7,500 tokens.
# A two-page resume is usually 3,000-8,000 characters; these limits leave plenty of room
# while capping the cost of a single request.
MIN_DOCUMENT_CHARS = 50
MAX_RESUME_CHARS = 30_000
MAX_JOB_CHARS = 20_000

# --- Request settings ----------------------------------------------------------
# A full ResumeAnalysis is typically 1,500-3,000 output tokens. 8,000 leaves headroom so
# a long analysis is not truncated (truncation wastes the whole request), while capping
# the worst case at 8,000 x $10/M = $0.08 of output.
ANALYSIS_MAX_TOKENS = 8_000
# Thinking stays off (helper default); "low" effort keeps output focused and cheap.
ANALYSIS_EFFORT: Effort = "low"


class MatchingError(Exception):
    """Base class for matcher errors that are not API errors."""


class InputValidationError(MatchingError, ValueError):
    """A resume or job description is unusable. Raised before any API request."""


class EvidenceValidationError(MatchingError):
    """Raised only with strict_evidence=True when quotes could not be verified."""

    def __init__(self, result: MatchResult) -> None:
        count = len(result.evidence_errors)
        super().__init__(f"{count} claim(s) could not be verified against the source documents.")
        self.result = result


def validate_document(text: object, name: str, max_chars: int) -> str:
    """Return a cleaned copy of `text`, or raise InputValidationError with a helpful message.

    Cleaning: Windows/Mac line endings -> "\\n", NUL characters removed, surrounding
    whitespace stripped. The text itself is never logged or included in the message.
    """
    if not isinstance(text, str):
        raise InputValidationError(f"The {name} must be text.")
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
    if not cleaned:
        raise InputValidationError(f"The {name} is empty. Paste or upload the {name} text.")
    if len(cleaned) < MIN_DOCUMENT_CHARS:
        raise InputValidationError(
            f"The {name} is too short to analyse ({len(cleaned)} characters; "
            f"at least {MIN_DOCUMENT_CHARS} needed)."
        )
    if len(cleaned) > max_chars:
        raise InputValidationError(
            f"The {name} is too long ({len(cleaned):,} characters; the limit is {max_chars:,}). "
            "Remove unrelated sections and try again."
        )
    return cleaned


def analyze_match(
    resume_text: str,
    job_text: str,
    *,
    max_tokens: int = ANALYSIS_MAX_TOKENS,
    effort: Effort = ANALYSIS_EFFORT,
    strict_evidence: bool = False,
    settings: Settings | None = None,
    client: anthropic.Anthropic | None = None,
    tracker: UsageTracker | None = None,
) -> MatchResult:
    """Analyse a resume against a job description and return a scored MatchResult.

    Args:
        resume_text / job_text: raw document text (validated here first).
        max_tokens: output cap for the analysis request.
        effort: Claude effort level (thinking stays off).
        strict_evidence: raise EvidenceValidationError instead of returning a result
            whose quotes could not all be verified.
        settings / client / tracker: injectable for tests (defaults are shared instances).

    Raises:
        InputValidationError: bad input - no API request is made.
        helper.LLMError subclasses: authentication, rate limit, network, refusal,
            truncation or invalid structured output.
        EvidenceValidationError: only when strict_evidence=True.
    """
    resume = validate_document(resume_text, "resume", MAX_RESUME_CHARS)
    job = validate_document(job_text, "job description", MAX_JOB_CHARS)

    injection_warnings = detect_prompt_injection([("resume", resume), ("job_description", job)])

    analysis = llm_json(
        build_analysis_prompt(resume, job),
        ResumeAnalysis,
        system=ANALYSIS_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        effort=effort,
        settings=settings,
        client=client,
        tracker=tracker,
    )

    result = MatchResult(
        analysis=analysis,
        evidence_issues=injection_warnings + check_evidence(analysis, resume, job),
    )
    # Metadata only - never document text.
    logger.info(
        "Match analysis: final_score=%d evidence_errors=%d warnings=%d",
        result.final_score, len(result.evidence_errors), len(result.evidence_warnings),
    )
    if strict_evidence and result.evidence_errors:
        raise EvidenceValidationError(result)
    return result


def calculate_fit_score(resume_text: str, job_text: str, **options: object) -> int:
    """Return only the weighted 0-100 job-fit score. See analyze_match() for options."""
    return analyze_match(resume_text, job_text, **options).final_score  # type: ignore[arg-type]
