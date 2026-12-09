# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Tailored resume generation (Phase 7). Independent of Streamlit.

Prompt chaining: step 1 (matcher.analyze_match) produced a validated ResumeAnalysis.
Step 2, here, sends the original resume, the job description and that analysis (as
advisory context) to Claude Sonnet 5.5 and gets a GeneratedResume back:

    validate inputs -> detect injection -> build prompt (one user message, used twice)
         |
    request 1: llm_json(ResumePartProfile)   contact, headline, summary, skills, education, certs
         |   (stop here if it fails; budget re-checked before request 2)
    request 2: llm_json(ResumePartHistory)   experience, projects, achievements, other sections
         |
    merge_resume_parts() (Python, deterministic) -> GeneratedResume validated as a whole
         |
    check_generated_resume() + merge_checks() (Python, free) on the COMPLETE merged resume
         |
    ResumeGenerationResult(resume, fact_checks)

* Why two requests (2026-12-07): the API rejected the full GeneratedResume schema with
  HTTP 400 "The compiled grammar is too large" (with and without nullable unions); each half
  was accepted in a schema probe. See evaluations/REMEDIATION_2026-12-07.md.
* At most two logical requests, sequential. Each may get llm_json's single validation retry.
  No third request merges or checks anything, and there is no automatic re-analysis.
* Partial failure: if request 1 fails, request 2 is never sent; if request 2 fails, no
  resume is returned (an incomplete resume is never presented). A successful request 1 is
  never repeated automatically. Usage of both requests stays in the caller's tracker.
* API access, retries, errors and usage tracking are all reused from helper.py.
* The generated resume is never modified here; questionable content is flagged. The one
  exception is metadata: repeated `warnings` from the two requests are shown once.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

import anthropic
from pydantic import BaseModel, ValidationError

from evidence import detect_prompt_injection, normalize_text
from helper import Effort, LLMInvalidOutputError, Settings, UsageTracker, llm_json
from matcher import MAX_JOB_CHARS, MAX_RESUME_CHARS, InputValidationError, validate_document
from prompts import build_generation_prompt, generation_part_system_prompt
from resume_validator import check_generated_resume
from schemas import (
    RESUME_PART_MODELS,
    RESUME_PART_SECTIONS,
    RESUME_SHARED_LISTS,
    FactCheck,
    GeneratedResume,
    GenerationPreferences,
    ResumeAnalysis,
    ResumeGenerationResult,
)

logger = logging.getLogger(__name__)

GENERATION_EFFORT: Effort = "low"


@dataclass(frozen=True)
class ResumePart:
    """One of the two generation requests."""

    name: str                   # "profile" / "history"
    index: int                  # 1 or 2
    schema: type[BaseModel]
    max_tokens: int
    typical_output: int         # dry-run guess, used by cost_estimates

    @property
    def system(self) -> str:
        return generation_part_system_prompt(self.name)


# A complete resume with source quotes was estimated at 2,500-5,000 output tokens (one
# request, cap 10,000). Split: the profile half is short; the history half (all bullets and
# their quotes) is the long one. Worst case output: 12,000 x $10/M = $0.12 per attempt pair.
RESUME_PARTS: tuple[ResumePart, ...] = (
    ResumePart("profile", 1, RESUME_PART_MODELS["profile"], 4_000, 1_500),
    ResumePart("history", 2, RESUME_PART_MODELS["history"], 8_000, 3_000),
)
GENERATION_REQUESTS = len(RESUME_PARTS)
GENERATION_MAX_TOKENS = sum(part.max_tokens for part in RESUME_PARTS)   # total across both requests

# Called before EACH request with (part, cost already used by this generation in USD).
# Raise to stop: e.g. a budget check. Nothing is sent after it raises.
BeforeRequest = Callable[[ResumePart, float], None]


class ResumeMergeError(LLMInvalidOutputError):
    """The two halves are individually valid but do not form a valid GeneratedResume."""


class GenerationInputError(InputValidationError):
    """Generation inputs are unusable. Raised before any API request."""


def validate_generation_inputs(
    resume_text: object, job_text: object, analysis: object
) -> tuple[str, str, ResumeAnalysis]:
    """Validate the documents (same limits as analysis) and the step-1 analysis."""
    resume = validate_document(resume_text, "resume", MAX_RESUME_CHARS)
    job = validate_document(job_text, "job description", MAX_JOB_CHARS)
    if not isinstance(analysis, ResumeAnalysis):
        raise GenerationInputError("Run an analysis of these documents before generating a resume.")
    return resume, job, analysis


def analysis_context(analysis: ResumeAnalysis) -> str:
    """The parts of the step-1 analysis that help step 2, as compact JSON.

    Scores are left out: they do not help writing and could tempt "optimising for the
    score". Missing skills are included so the model knows what NOT to claim.
    """
    context = {
        "summary": analysis.summary,
        "matched": [{"skill": m.skill, "resume_evidence": m.resume_evidence}
                    for m in analysis.matched_skills],
        "not_evidenced_in_resume": [{"skill": m.skill, "importance": m.importance}
                                    for m in analysis.missing_skills],
        "suggested_rewrites": [{"original": r.original, "improved": r.improved}
                               for r in analysis.suggested_rewrites],
    }
    return json.dumps(context, ensure_ascii=False, indent=1)


def build_prompt(
    resume: str, job: str, analysis: ResumeAnalysis, preferences: GenerationPreferences
) -> str:
    return build_generation_prompt(
        resume, job, analysis_context(analysis), preferences.style, preferences.english
    )


def _injection_checks(resume: str, job: str, context: str) -> list[FactCheck]:
    issues = detect_prompt_injection(
        [("resume", resume), ("job_description", job), ("previous_analysis", context)]
    )
    return [
        FactCheck(location=issue.location, category="prompt_injection", level="needs_review",
                  claim=issue.location, message=issue.message)
        for issue in issues
    ]


# ---------------------------------------------------------------------------
# Deterministic merge (Python only; no API request)
# ---------------------------------------------------------------------------
_CORE_HEADINGS = {
    "contact", "summary", "profile", "professional summary", "skills", "technical skills",
    "experience", "work experience", "professional experience", "employment", "education",
    "projects", "certifications", "achievements",
}


def merge_resume_parts(profile: BaseModel, history: BaseModel) -> GeneratedResume:
    """Join the two halves into one GeneratedResume and validate it as a whole.

    Sections come from exactly one half (the partition is disjoint); `changes` and
    `warnings` are concatenated in request order. The only thing ever dropped is a repeated
    warning (both requests often give the same caution): see unique_warnings. Resume
    content and `changes` are never edited, reordered or dropped.
    Raises ResumeMergeError (no document content in the message) if the result is invalid.
    """
    data: dict[str, object] = {}
    for part, half in (("profile", profile), ("history", history)):
        dumped = half.model_dump()
        for field_name in RESUME_PART_SECTIONS[part]:
            data[field_name] = dumped[field_name]
    for field_name in RESUME_SHARED_LISTS:
        data[field_name] = [*profile.model_dump()[field_name], *history.model_dump()[field_name]]
    data["warnings"] = unique_warnings(data["warnings"])  # type: ignore[arg-type]
    try:
        return GeneratedResume.model_validate(data)
    except ValidationError as exc:
        raise ResumeMergeError(
            f"The two parts of the generated resume could not be combined into a valid resume "
            f"({exc.error_count()} problem(s))."
        ) from None


def _warning_key(text: str) -> str:
    """Case, whitespace and punctuation folded: 'No healthcare experience.' ==
    'no healthcare  experience'."""
    return " ".join(re.sub(r"[^\w\s]", " ", normalize_text(text)).split())


def unique_warnings(warnings: list[str]) -> list[str]:
    """Drop exact and near-duplicate warnings (same words after folding case, whitespace and
    punctuation), keeping the first in request order. Used for `warnings` only: `changes`
    are never filtered."""
    seen: set[str] = set()
    kept: list[str] = []
    for warning in warnings:
        key = _warning_key(warning)
        if key not in seen:
            seen.add(key)
            kept.append(warning)
    return kept


def split_resume(data: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    """The inverse of merge_resume_parts, for fixtures and tests: one full resume (as a dict)
    -> the (profile, history) dicts the two requests would return. Shared lists are split
    in order, first half to the profile part, so merge(split(x)) == x (when x has no
    duplicate warnings)."""
    halves: list[dict[str, object]] = []
    for part in ("profile", "history"):
        halves.append({name: data[name] for name in RESUME_PART_SECTIONS[part]})
    for name in RESUME_SHARED_LISTS:
        items = list(data[name])  # type: ignore[call-overload]
        cut = (len(items) + 1) // 2
        halves[0][name], halves[1][name] = items[:cut], items[cut:]
    return halves[0], halves[1]


def _texts(resume: GeneratedResume) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if resume.summary:
        items.append(("summary", resume.summary.text))
    for i, entry in enumerate(resume.experience):
        items += [(f"experience[{i}].bullets[{j}]", b.text) for j, b in enumerate(entry.bullets)]
    for i, entry in enumerate(resume.projects):
        items += [(f"projects[{i}].bullets[{j}]", b.text) for j, b in enumerate(entry.bullets)]
    for i, entry in enumerate(resume.education):
        items += [(f"education[{i}].details[{j}]", d.text) for j, d in enumerate(entry.details)]
    items += [(f"achievements[{i}]", a.text) for i, a in enumerate(resume.achievements)]
    for i, section in enumerate(resume.additional_sections):
        items += [(f"additional_sections[{i}].items[{j}]", t.text) for j, t in enumerate(section.items)]
    return items


def _check(location: str, claim: str, message: str) -> FactCheck:
    return FactCheck(location=location, category="merge", level="needs_review", claim=claim, message=message)


def merge_checks(resume: GeneratedResume) -> list[FactCheck]:
    """Duplicates and contradictions that two separately written halves could introduce.

    Flags only (needs_review); never edits. Facts are checked against the original resume
    by check_generated_resume(), which is the main guard against wrong information.
    """
    checks: list[FactCheck] = []
    seen: dict[str, str] = {}
    for location, text in _texts(resume):
        key = normalize_text(text)
        if key in seen:
            checks.append(_check(location, text, f"The same text also appears at {seen[key]}. "
                                 "Remove one copy if it is repeated."))
        else:
            seen[key] = location
    for i, section in enumerate(resume.additional_sections):
        if normalize_text(section.heading) in _CORE_HEADINGS:
            checks.append(_check(f"additional_sections[{i}].heading", section.heading,
                                 "This section repeats a standard resume section. Check for duplicated content."))

    def duplicates(entries: list[tuple[str, str, str | None]], kind: str) -> None:
        first: dict[str, tuple[str, str | None]] = {}
        for location, identity, dates in entries:
            key = normalize_text(identity)
            if key not in first:
                first[key] = (location, dates)
                continue
            other, other_dates = first[key]
            same = normalize_text(dates or "") == normalize_text(other_dates or "")
            checks.append(_check(location, identity, f"This {kind} also appears at {other}" + (
                "." if same else " with different dates. Check which dates are correct.")))

    duplicates([(f"experience[{i}]", f"{e.job_title} | {e.employer}", f"{e.start_date} - {e.end_date}")
                for i, e in enumerate(resume.experience)], "role")
    duplicates([(f"education[{i}]", f"{e.qualification} | {e.institution}", e.dates)
                for i, e in enumerate(resume.education)], "qualification")
    duplicates([(f"projects[{i}]", p.name, None) for i, p in enumerate(resume.projects)], "project")
    duplicates([(f"certifications[{i}]", c.name, c.date) for i, c in enumerate(resume.certifications)],
               "certification")
    return checks


def generate_resume(
    resume_text: str,
    job_text: str,
    analysis: ResumeAnalysis,
    preferences: GenerationPreferences | None = None,
    *,
    max_tokens_per_part: dict[str, int] | None = None,
    effort: Effort = GENERATION_EFFORT,
    settings: Settings | None = None,
    client: anthropic.Anthropic | None = None,
    tracker: UsageTracker | None = None,
    before_request: BeforeRequest | None = None,
) -> ResumeGenerationResult:
    """Generate a tailored resume in two requests, merge it and fact-check it.

    Raises (each annotated with `generation_part` and `generation_parts_completed`):
        GenerationInputError / InputValidationError: before any API request.
        helper.LLMError subclasses: authentication, rate limit, network, refusal,
            truncation or invalid structured output, from either request.
        ResumeMergeError: both halves were valid but do not form a valid resume.
        Whatever `before_request` raises (e.g. a budget refusal); nothing is sent after it.
    """
    preferences = preferences or GenerationPreferences()
    resume, job, analysis = validate_generation_inputs(resume_text, job_text, analysis)
    tracker = tracker if tracker is not None else UsageTracker()
    start_cost = tracker.total_cost_usd

    injection = _injection_checks(resume, job, analysis_context(analysis))
    prompt = build_prompt(resume, job, analysis, preferences)
    halves: dict[str, BaseModel] = {}
    for part in RESUME_PARTS:
        try:
            if before_request is not None:
                before_request(part, tracker.total_cost_usd - start_cost)
            halves[part.name] = llm_json(
                prompt,
                part.schema,
                system=part.system,
                max_tokens=max_tokens_per_part.get(part.name, part.max_tokens) if max_tokens_per_part
                else part.max_tokens,
                effort=effort,
                settings=settings,
                client=client,
                tracker=tracker,
            )
        except Exception as exc:
            # Metadata for callers and reports: which request failed, how many completed.
            exc.generation_part = part.name                # type: ignore[attr-defined]
            exc.generation_parts_completed = len(halves)   # type: ignore[attr-defined]
            logger.warning("Resume generation stopped at request %d of %d (%s): %s",
                           part.index, GENERATION_REQUESTS, part.name, type(exc).__name__)
            raise

    try:
        generated = merge_resume_parts(halves["profile"], halves["history"])
    except ResumeMergeError as exc:
        exc.generation_part = "merge"                      # type: ignore[attr-defined]
        exc.generation_parts_completed = len(halves)       # type: ignore[attr-defined]
        raise
    result = ResumeGenerationResult(
        resume=generated,
        fact_checks=injection + check_generated_resume(generated, resume, job) + merge_checks(generated),
    )
    # Metadata only - never resume content.
    logger.info(
        "Resume generated in %d requests: experience=%d projects=%d unsupported=%d needs_review=%d",
        GENERATION_REQUESTS, len(generated.experience), len(generated.projects),
        len(result.checks_at("unsupported")), len(result.checks_at("needs_review")),
    )
    return result
