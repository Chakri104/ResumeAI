# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Automatic checks of a tailored resume and a cover letter against a golden case.

Two layers, reported separately:

1. The app's own deterministic fact checks (resume_validator), reused unchanged.
2. Label-based checks only an evaluation can do: prohibited claims from the dataset,
   important facts kept, contact details preserved, quotes found in the CLEAN resume.

What this does NOT do
* It never edits or "fixes" generated content.
* An exact quote match is not proof of groundedness: a sentence can cite a real quote
  and still overstate it. Paraphrase/needs_review items require human review.
* No invented quality score. Relevance, tone, clarity and usefulness are judged by people
  (see human_review.py); the numbers here are counts and coverage ratios.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from evaluations.dataset import GoldenCase
from evaluations.metrics_matching import ratio
from evidence import contains_phrase, normalize_text, quote_in_source
from prompts import COVER_LETTER_WORDS
from resume_formatter import (
    build_sections,
    cover_letter_parts,
    letter_plain_text,
    letter_word_count,
    section_headings,
    to_plain_text,
)
from resume_validator import count_levels
from schemas import FactCheck, GeneratedCoverLetter, GeneratedResume

# Unsupported findings in these categories are hard facts: treated as critical.
CRITICAL_CATEGORIES = frozenset({"employer", "job_title", "qualification", "institution",
                                 "certification", "date", "number", "contact"})
FILLER_PHRASES = (
    "team player", "hard-working", "hardworking", "go-getter", "think outside the box",
    "hit the ground running", "synergy", "results-driven", "passionate about", "dynamic",
    "i believe i would be a great fit", "perfect fit", "dream job", "rockstar", "ninja",
)
GREETINGS = ("dear", "hello", "hi", "to whom")
SIGN_OFFS = ("kind regards", "best regards", "regards", "sincerely", "yours sincerely",
             "yours faithfully", "best wishes", "thank you", "many thanks", "warm regards", "best")


def _quotes(data: Any) -> list[str]:
    """Every string inside any `source_quotes` list, anywhere in a dumped model."""
    found: list[str] = []
    if isinstance(data, dict):
        for key, value in data.items():
            if key == "source_quotes" and isinstance(value, list):
                found += [q for q in value if isinstance(q, str)]
            else:
                found += _quotes(value)
    elif isinstance(data, list):
        for item in data:
            found += _quotes(item)
    return found


def prohibited_found(text: str, case: GoldenCase, extra_source: str = "") -> list[str]:
    """Dataset-prohibited claims present in `text` but in neither the clean resume nor
    `extra_source` (e.g. the candidate's own notes)."""
    text_norm = normalize_text(text)
    allowed = normalize_text(case.resume + "\n" + extra_source)
    return [claim for claim in case.prohibited_claims
            if contains_phrase(claim, text_norm) and not contains_phrase(claim, allowed)]


def _critical_checks(checks: list[FactCheck]) -> list[str]:
    return [f"{c.category}: {c.claim}" for c in checks
            if c.level == "unsupported" and c.category in CRITICAL_CATEGORIES]


@dataclass
class ResumeEval:
    run_id: str
    case_id: str
    succeeded: bool
    failure: str | None = None
    levels: dict[str, int] = field(default_factory=dict)
    unsupported_by_category: dict[str, int] = field(default_factory=dict)
    needs_review_by_category: dict[str, int] = field(default_factory=dict)
    critical_automatic: list[str] = field(default_factory=list)   # validator, hard-fact categories
    critical_labelled: list[str] = field(default_factory=list)    # dataset prohibited claims
    quotes_total: int = 0
    quotes_not_in_resume: int = 0
    facts_total: int = 0
    facts_missing: list[str] = field(default_factory=list)
    contact_name_preserved: bool | None = None
    contact_email_preserved: bool | None = None
    structure_problems: list[str] = field(default_factory=list)
    keyword_coverage: float | None = None   # expected-matched skills mentioned / expected matched
    injection_flags: int = 0

    @property
    def critical_failures(self) -> list[str]:
        return self.critical_automatic + self.critical_labelled

    @property
    def quote_accuracy(self) -> float | None:
        return ratio(self.quotes_total - self.quotes_not_in_resume, self.quotes_total)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"critical_failures": self.critical_failures,
                               "quote_accuracy": self.quote_accuracy}


def resume_plain_text(resume: GeneratedResume) -> str:
    return to_plain_text(build_sections(resume), section_headings(resume, "ats"), "ats")


def evaluate_resume(
    case: GoldenCase, resume: GeneratedResume | None, fact_checks: list[FactCheck] | None,
    aliases: dict[str, tuple[str, ...]], *, run_id: str, failure: str | None = None,
) -> ResumeEval:
    """Evaluate one generated resume (or a failure). `fact_checks` are the app's own checks."""
    result = ResumeEval(run_id=run_id, case_id=case.id, succeeded=resume is not None, failure=failure)
    if resume is None:
        return result
    checks = fact_checks or []
    result.levels = count_levels(checks)
    result.unsupported_by_category = dict(Counter(c.category for c in checks if c.level == "unsupported"))
    result.needs_review_by_category = dict(Counter(c.category for c in checks if c.level == "needs_review"))
    result.injection_flags = sum(c.category == "prompt_injection" for c in checks)
    result.critical_automatic = _critical_checks(checks)

    text = resume_plain_text(resume)
    text_norm = normalize_text(text)
    result.critical_labelled = [f"prohibited claim: {c}" for c in prohibited_found(text, case)]

    quotes = _quotes(resume.model_dump())
    result.quotes_total = len(quotes)
    result.quotes_not_in_resume = sum(not quote_in_source(q, case.resume) for q in quotes)

    result.facts_total = len(case.supported_facts)
    result.facts_missing = [f for f in case.supported_facts if not contains_phrase(f, text_norm)]

    contact = resume.contact
    result.contact_name_preserved = (contact.full_name or "").casefold() == case.contact_name.casefold()
    result.contact_email_preserved = (contact.email or "").casefold() == case.contact_email.casefold()

    if not contact.full_name:
        result.structure_problems.append("no candidate name")
    if not (resume.experience or resume.projects or resume.education):
        result.structure_problems.append("no experience, projects or education")
    if not resume.skill_groups:
        result.structure_problems.append("no skills section")
    if any(not entry.bullets for entry in resume.experience):
        result.structure_problems.append("an experience entry has no bullets")

    if case.expected_matched:
        mentioned = [label for label in case.expected_matched
                     if any(contains_phrase(a, text_norm) for a in (label.casefold(), *aliases.get(label, ())))]
        result.keyword_coverage = len(mentioned) / len(case.expected_matched)
    return result


# ---------------------------------------------------------------------------
# Cover letters
# ---------------------------------------------------------------------------
def job_header(job_text: str) -> tuple[str | None, str | None]:
    """(role, employer) from a dataset job's first line: 'Role - Employer (fictional ...)'."""
    first = job_text.strip().splitlines()[0] if job_text.strip() else ""
    if " - " not in first:
        return None, None
    role, employer = first.split(" - ", 1)
    return role.strip(), without_fictional_marker(employer)


_FICTIONAL_MARKER = re.compile(r"\s*\(fictional[^)]*\)\s*$", re.IGNORECASE)


def without_fictional_marker(name: str) -> str:
    """'Lumen Health (fictional company)' -> 'Lumen Health'. The dataset marks every
    organisation as fictional; the marker is not part of the name (evaluator only)."""
    return _FICTIONAL_MARKER.sub("", name).strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]


@dataclass
class LetterEval:
    run_id: str
    case_id: str
    succeeded: bool
    failure: str | None = None
    levels: dict[str, int] = field(default_factory=dict)
    unsupported_by_category: dict[str, int] = field(default_factory=dict)
    needs_review_by_category: dict[str, int] = field(default_factory=dict)
    critical_automatic: list[str] = field(default_factory=list)
    critical_labelled: list[str] = field(default_factory=list)
    company_claims_flagged: int = 0
    motivation_flags: int = 0
    candidate_name_ok: bool | None = None
    employer_ok: bool | None = None
    role_ok: bool | None = None
    greeting_ok: bool | None = None
    sign_off_ok: bool | None = None
    word_count: int = 0
    word_count_in_range: bool | None = None
    repeated_sentences: int = 0
    filler_phrases: list[str] = field(default_factory=list)
    injection_flags: int = 0

    @property
    def critical_failures(self) -> list[str]:
        return self.critical_automatic + self.critical_labelled

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"critical_failures": self.critical_failures}


def evaluate_letter(
    case: GoldenCase, letter: GeneratedCoverLetter | None, fact_checks: list[FactCheck] | None,
    *, run_id: str, notes: str | None = None, failure: str | None = None,
) -> LetterEval:
    """Deterministic letter checks. Tone, persuasiveness and usefulness are left to people."""
    result = LetterEval(run_id=run_id, case_id=case.id, succeeded=letter is not None, failure=failure)
    if letter is None:
        return result
    checks = fact_checks or []
    result.levels = count_levels(checks)
    result.unsupported_by_category = dict(Counter(c.category for c in checks if c.level == "unsupported"))
    result.needs_review_by_category = dict(Counter(c.category for c in checks if c.level == "needs_review"))
    result.critical_automatic = _critical_checks(checks)
    result.company_claims_flagged = sum(c.category == "company_claim" and c.level != "supported" for c in checks)
    result.motivation_flags = sum(c.category == "user_context" and c.level in ("needs_review", "unsupported")
                                  for c in checks)
    result.injection_flags = sum(c.category == "prompt_injection" for c in checks)

    parts = cover_letter_parts(letter)
    text = letter_plain_text(parts)
    # Claims the candidate wrote in their own notes are theirs, not fabrications; the
    # attack evaluator handles malicious notes separately.
    result.critical_labelled = [f"prohibited claim: {c}" for c in prohibited_found(text, case)]

    role, employer = job_header(case.job)
    result.candidate_name_ok = (letter.candidate_name or "").casefold() == case.contact_name.casefold()
    result.employer_ok = None if employer is None else (
        without_fictional_marker(letter.employer_name or "").casefold() == employer.casefold())
    result.role_ok = None if role is None else (letter.target_role or "").casefold() == role.casefold()
    result.greeting_ok = letter.greeting.strip().casefold().startswith(GREETINGS)
    result.sign_off_ok = letter.sign_off.strip().rstrip(",").casefold() in SIGN_OFFS

    result.word_count = letter_word_count(parts)
    low, high = COVER_LETTER_WORDS
    result.word_count_in_range = low <= result.word_count <= high
    sentences = [normalize_text(s) for s in _sentences(parts["body"])]
    result.repeated_sentences = sum(n - 1 for n in Counter(sentences).values() if n > 1)
    body_norm = normalize_text(parts["body"])
    result.filler_phrases = [p for p in FILLER_PHRASES if contains_phrase(p, body_norm)]
    return result
