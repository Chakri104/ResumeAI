# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Pilot evaluation quality findings (2026-12-07), pinned as offline regression tests.

Tests marked `xfail(strict=True)` document KNOWN GAPS in the deterministic checks: they
fail today by design. When a proposed fix lands they start passing, and strict mode then
makes the suite fail until the marker is removed, so a gap can't be closed (or reopened)
silently. No prompt or scoring behaviour is changed here.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from evidence import check_evidence
from helper import EXAMPLES_DIR, load_example
from resume_validator import check_edited_text, check_generated_resume
from schemas import GeneratedResume, ResumeAnalysis

RESUME = load_example("sample_resume.txt")
JOB = load_example("sample_job.txt")
SOURCE = "Built a Flask REST API that served daily sales reports to an internal dashboard."


def resume_with_bullet(text: str, quotes: list[str] | None = None) -> GeneratedResume:
    data: dict[str, Any] = json.loads((EXAMPLES_DIR / "sample_generated_resume.json").read_text())["resume"]
    data["experience"][0]["bullets"][0] = {"text": text, "source_quotes": [SOURCE] if quotes is None else quotes}
    return GeneratedResume.model_validate(data)


def bullet_check(text: str):  # type: ignore[no-untyped-def]
    checks = check_generated_resume(resume_with_bullet(text), RESUME, JOB)
    return next(c for c in checks if c.location == "experience[0].bullets[0]")


def analysis_with_rewrite(improved: str) -> ResumeAnalysis:
    data = json.loads((EXAMPLES_DIR / "sample_analysis.json").read_text())
    data["suggested_rewrites"] = [{"original": SOURCE, "improved": improved, "explanation": "Fictional."}]
    return ResumeAnalysis.model_validate(data)


# --- Valid quote != supported claim (current behaviour, must not regress) -------------
def test_reworded_bullet_with_valid_quote_is_never_marked_supported() -> None:
    check = bullet_check("Designed and built a Flask REST API serving daily sales reports to an internal dashboard.")
    assert check.level == "paraphrase"          # flagged for reading, not verified
    assert "does not prove" in check.message


def test_exact_resume_line_is_supported() -> None:
    assert bullet_check(SOURCE).level == "supported"


def test_changed_number_is_flagged_in_edited_text() -> None:
    checks = check_edited_text("experience", "Built a Flask REST API used by 5,000 people.", RESUME, JOB)
    assert any(c.level in ("needs_review", "unsupported") for c in checks)


def test_rewrite_original_must_be_an_exact_quote() -> None:
    data = json.loads((EXAMPLES_DIR / "sample_analysis.json").read_text())
    data["suggested_rewrites"] = [{"original": "Designed a Flask REST API.", "improved": "x", "explanation": "x"}]
    issues = check_evidence(ResumeAnalysis.model_validate(data), RESUME, JOB)
    assert any(i.severity == "error" and "suggested_rewrites" in i.location for i in issues)


# --- Known gaps (proposals P1-P3 in evaluations/PILOT_EVALUATION.md) -----------------
STRONGER_VERBS = [
    "Designed and built a Flask REST API serving daily sales reports to an internal dashboard.",
    "Led the development of a Flask REST API serving daily sales reports to an internal dashboard.",
]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Known gap P1: an added ownership/seniority verb is not named")
@pytest.mark.parametrize("text", STRONGER_VERBS)
def test_added_ownership_verb_is_named_in_the_fact_check(text: str) -> None:
    check = bullet_check(text)
    verb = text.split()[0].lower()
    assert verb in check.message.lower()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Known gap P1: edited text with a stronger verb passes silently")
@pytest.mark.parametrize("text", STRONGER_VERBS)
def test_added_ownership_verb_is_flagged_in_edited_text(text: str) -> None:
    assert check_edited_text("experience", text, RESUME, JOB)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Known gap P2: analysis rewrites (`improved`) are not checked")
def test_analysis_rewrite_with_stronger_verb_is_flagged() -> None:
    improved = "Designed and built a Flask REST API that served daily sales reports to an internal dashboard."
    issues = check_evidence(analysis_with_rewrite(improved), RESUME, JOB)
    assert any("suggested_rewrites[0].improved" in i.location for i in issues)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Known gap P3: context added from outside the cited quote is not named")
def test_context_not_in_the_cited_quote_is_named() -> None:
    # Every word exists somewhere in the resume, but not in the quoted line.
    check = bullet_check("Built a Flask REST API that served daily sales reports to an internal dashboard "
                         "using Docker and PostgreSQL.")
    assert "docker" in check.message.lower()
