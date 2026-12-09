# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Cover letter generation (Phase 8). Independent of Streamlit.

Prompt chaining, step 3. Steps 1 (analysis) and 2 (tailored resume) are already
validated and the tailored resume has been APPROVED by the user. This step sends:

    original resume      the authoritative source of candidate facts
    job description      role requirements and the only source of employer facts
    analysis context     advisory (same compact JSON as resume generation, no scores)
    approved resume      supplementary wording/emphasis, NOT independent evidence
    candidate notes      the user's own words: hiring manager name, motivation

    validate inputs -> detect injection -> build prompt -> llm_json(GeneratedCoverLetter)
    (Python, free)     (heuristic, free)   (prompts.py)    (helper.py, 1 request)
                                                                |
                           check_cover_letter() (resume_validator.py, free)
                                                                |
                           CoverLetterResult(letter, fact_checks)

* One structured request; the only possible second request is llm_json's single
  validation retry. No extra AI calls for checking; no automatic re-analysis or
  resume regeneration.
* The letter is never modified here; questionable content is flagged for the user.
"""

from __future__ import annotations

import logging
import re
import unicodedata

import anthropic

from evidence import detect_prompt_injection
from helper import Effort, Settings, UsageTracker, llm_json
from matcher import InputValidationError
from prompts import COVER_LETTER_SYSTEM_PROMPT, COVER_LETTER_WORDS, build_cover_letter_prompt
from resume_generator import analysis_context, validate_generation_inputs
from resume_validator import check_cover_letter
from schemas import (
    CoverLetterPreferences,
    CoverLetterResult,
    FactCheck,
    GeneratedCoverLetter,
    ResumeAnalysis,
)

logger = logging.getLogger(__name__)

# A 250-400 word letter with quotes is typically 800-1,600 output tokens. 4,000 leaves
# room; worst case 4,000 x $10/M = $0.04 of output per attempt.
COVER_LETTER_MAX_TOKENS = 4_000
COVER_LETTER_EFFORT: Effort = "low"
MAX_TAILORED_RESUME_CHARS = 30_000
MIN_TAILORED_RESUME_CHARS = 50


class CoverLetterInputError(InputValidationError):
    """Cover letter inputs are unusable. Raised before any API request."""


def _has_control_characters(text: str, *, allow_newlines: bool) -> bool:
    allowed = {"\n", "\t"} if allow_newlines else set()
    return any(unicodedata.category(ch) == "Cc" and ch not in allowed for ch in text)


def validate_cover_letter_inputs(
    resume_text: object,
    job_text: object,
    analysis: object,
    tailored_resume: object,
    preferences: object,
) -> tuple[str, str, ResumeAnalysis, str, CoverLetterPreferences]:
    """Validate every input before any request. Raises CoverLetterInputError."""
    resume, job, analysis = validate_generation_inputs(resume_text, job_text, analysis)
    if not isinstance(tailored_resume, str) or len(tailored_resume.strip()) < MIN_TAILORED_RESUME_CHARS:
        raise CoverLetterInputError("Approve a tailored resume before generating a cover letter.")
    if len(tailored_resume) > MAX_TAILORED_RESUME_CHARS:
        raise CoverLetterInputError("The approved tailored resume is too long to send.")
    if not isinstance(preferences, CoverLetterPreferences):
        raise CoverLetterInputError("Invalid cover letter preferences.")
    if preferences.hiring_manager and (
        "\n" in preferences.hiring_manager
        or _has_control_characters(preferences.hiring_manager, allow_newlines=False)
    ):
        raise CoverLetterInputError("The hiring manager's name must be a single line of text.")
    if preferences.user_context and _has_control_characters(preferences.user_context, allow_newlines=True):
        raise CoverLetterInputError("Your notes contain unsupported control characters.")
    return resume, job, analysis, tailored_resume.strip(), preferences


def build_prompt(
    resume: str, job: str, analysis: ResumeAnalysis, tailored_resume: str, preferences: CoverLetterPreferences
) -> str:
    return build_cover_letter_prompt(
        resume, job, analysis_context(analysis), tailored_resume, preferences.tone,
        preferences.english, preferences.hiring_manager, preferences.user_context,
    )


def _injection_checks(
    resume: str, job: str, context: str, tailored: str, preferences: CoverLetterPreferences
) -> list[FactCheck]:
    notes = "\n".join(x for x in (preferences.hiring_manager, preferences.user_context) if x)
    issues = detect_prompt_injection([
        ("resume", resume), ("job_description", job), ("previous_analysis", context),
        ("tailored_resume", tailored), ("your_notes", notes),
    ])
    return [
        FactCheck(location=issue.location, category="prompt_injection", level="needs_review",
                  claim=issue.location, message=issue.message)
        for issue in issues
    ]


# A warning about the letter being short: "shorter than 250 words", "under the 250-word target", ...
_LENGTH_WARNING = re.compile(
    r"\b(?:short(?:er)?|under|below|fewer|less|near)\b[^.]*?\b\d{3}\b[\s-]*words?\b", re.IGNORECASE)


def letter_word_count(letter: GeneratedCoverLetter) -> int:
    """Words in the paragraphs the length target covers: opening, body, motivation and closing."""
    paragraphs = [letter.opening, *letter.body, letter.motivation, letter.closing]
    return sum(len(p.text.split()) for p in paragraphs if p is not None)


def drop_wrong_length_warnings(letter: GeneratedCoverLetter) -> GeneratedCoverLetter:
    """Remove a "the letter is too short" warning when the letter actually meets the minimum length.

    The model cannot count reliably and sometimes adds that warning to a 300-word letter (live
    evaluation 2026-12-09). Only that verifiably false warning is removed; the letter text and every
    other warning are kept unchanged. A letter that really is short keeps its warning.
    """
    if letter_word_count(letter) < COVER_LETTER_WORDS[0]:
        return letter
    kept = [w for w in letter.warnings if not _LENGTH_WARNING.search(w)]
    return letter if len(kept) == len(letter.warnings) else letter.model_copy(update={"warnings": kept})


def generate_cover_letter(
    resume_text: str,
    job_text: str,
    analysis: ResumeAnalysis,
    tailored_resume: str,
    preferences: CoverLetterPreferences | None = None,
    *,
    max_tokens: int = COVER_LETTER_MAX_TOKENS,
    effort: Effort = COVER_LETTER_EFFORT,
    settings: Settings | None = None,
    client: anthropic.Anthropic | None = None,
    tracker: UsageTracker | None = None,
) -> CoverLetterResult:
    """Generate a cover letter and fact-check it against its sources.

    `tailored_resume` is the plain text of the APPROVED (possibly edited) tailored resume.

    Raises:
        CoverLetterInputError / InputValidationError: before any API request.
        helper.LLMError subclasses: as for analysis and resume generation.
    """
    resume, job, analysis, tailored, prefs = validate_cover_letter_inputs(
        resume_text, job_text, analysis, tailored_resume, preferences or CoverLetterPreferences()
    )
    injection = _injection_checks(resume, job, analysis_context(analysis), tailored, prefs)
    letter = llm_json(
        build_prompt(resume, job, analysis, tailored, prefs),
        GeneratedCoverLetter,
        system=COVER_LETTER_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        effort=effort,
        settings=settings,
        client=client,
        tracker=tracker,
    )
    letter = drop_wrong_length_warnings(letter)
    checks = check_cover_letter(letter, resume, job, prefs.user_context, prefs.hiring_manager)
    result = CoverLetterResult(letter=letter, fact_checks=injection + checks)
    # Metadata only - never letter content.
    logger.info(
        "Cover letter generated: paragraphs=%d unsupported=%d needs_review=%d",
        len(letter.body) + 2 + (1 if letter.motivation else 0),
        len(result.checks_at("unsupported")), len(result.checks_at("needs_review")),
    )
    return result
