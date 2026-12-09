# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Pilot evaluation quality findings (2026-12-07), pinned as offline regression tests.

Gaps P1-P3 were pinned as `xfail(strict=True)` until the fixes landed (Phase 11 step 4,
2026-12-09); the markers are removed and the tests now guard the fixes. Pin any new known
gap the same way. No prompt or scoring behaviour is changed here.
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


# --- Former known gaps P1-P3 (evaluations/REMEDIATION_2026-12-07.md), fixed 2026-12-09 ---
STRONGER_VERBS = [
    "Designed and built a Flask REST API serving daily sales reports to an internal dashboard.",
    "Led the development of a Flask REST API serving daily sales reports to an internal dashboard.",
]


@pytest.mark.parametrize("text", STRONGER_VERBS)
def test_added_ownership_verb_is_named_in_the_fact_check(text: str) -> None:
    check = bullet_check(text)
    verb = text.split()[0].lower()
    assert verb in check.message.lower()


@pytest.mark.parametrize("text", STRONGER_VERBS)
def test_added_ownership_verb_is_flagged_in_edited_text(text: str) -> None:
    assert check_edited_text("experience", text, RESUME, JOB)


def test_analysis_rewrite_with_stronger_verb_is_flagged() -> None:
    improved = "Designed and built a Flask REST API that served daily sales reports to an internal dashboard."
    issues = check_evidence(analysis_with_rewrite(improved), RESUME, JOB)
    assert any("suggested_rewrites[0].improved" in i.location for i in issues)


def test_context_not_in_the_cited_quote_is_named() -> None:
    # Every word exists somewhere in the resume, but not in the quoted line.
    check = bullet_check("Built a Flask REST API that served daily sales reports to an internal dashboard "
                         "using Docker and PostgreSQL.")
    assert "docker" in check.message.lower()


# --- Fix details (Phase 11 step 4) ----------------------------------------------------
def test_added_verb_is_a_separate_needs_review_check_after_the_paraphrase() -> None:
    checks = [c for c in check_generated_resume(resume_with_bullet(STRONGER_VERBS[1]), RESUME, JOB)
              if c.location == "experience[0].bullets[0]"]
    assert [c.level for c in checks] == ["paraphrase", "needs_review"]
    assert '"led"' in checks[1].message


def test_verb_already_in_the_quote_or_resume_line_is_not_flagged() -> None:
    assert bullet_check(SOURCE).level == "supported"
    checks = check_generated_resume(resume_with_bullet("Built a Flask REST API for daily sales reports."), RESUME, JOB)
    assert not [c for c in checks if c.location == "experience[0].bullets[0]" and c.level == "needs_review"]
    assert check_edited_text("experience", SOURCE, RESUME, JOB) == []


def test_analysis_rewrite_warning_never_errors_or_changes_the_score() -> None:
    improved = "Led the development of a Flask REST API that served daily sales reports to an internal dashboard."
    analysis = analysis_with_rewrite(improved)
    issues = [i for i in check_evidence(analysis, RESUME, JOB) if "suggested_rewrites[0]" in i.location]
    assert [(i.kind, i.severity) for i in issues] == [("added_claim_in_rewrite", "warning")]
    assert '"led"' in issues[0].message
    from schemas import MatchResult
    plain = MatchResult(analysis=analysis_with_rewrite(SOURCE + " (reworded)"), evidence_issues=[])
    flagged = MatchResult(analysis=analysis, evidence_issues=issues)
    assert plain.final_score == flagged.final_score


def test_resume_number_from_another_line_is_named_in_rewrites_and_bullets() -> None:
    improved = "Built a Flask REST API that served daily sales reports to 40 users of an internal dashboard."
    issues = check_evidence(analysis_with_rewrite(improved), RESUME, JOB)
    assert any(i.severity == "warning" and "40" in i.message for i in issues)
    assert "40" in bullet_check(improved).message


def test_demo_analysis_has_no_rewrite_warnings() -> None:
    data = json.loads((EXAMPLES_DIR / "sample_analysis.json").read_text())
    assert check_evidence(ResumeAnalysis.model_validate(data), RESUME, JOB) == []


# --- Review findings 2026-12-09: plural matching must never hide an invented claim -------
ADMIN_RESUME = ("Jordan Example\njordan@example.com\nExperience\n"
                "- Scheduled patches during the weekly maintenance window for 30 laptops.\n"
                "- Wrote news posts for the team intranet.\n")
ADMIN_JOB = ("Support Engineer at Globex (fictional company). You will administer Windows and "
             "Microsoft Teams and publish News updates for staff.")


@pytest.mark.parametrize("name", ["Windows", "Teams"])   # resume has only "window"/"team"
def test_product_names_are_not_vouched_for_by_ordinary_words(name: str) -> None:
    from resume_validator import job_only_terms, term_forms

    assert term_forms(name) == [name]
    assert name in job_only_terms(ADMIN_JOB, ADMIN_RESUME)


def test_invented_experience_with_a_product_name_is_still_unsupported() -> None:
    from resume_validator import check_edited_letter_text

    checks = check_edited_letter_text(
        "body", "I have three years of experience administering Windows for our staff.", ADMIN_RESUME, ADMIN_JOB)
    # The user's own edits are capped at needs_review by design; the claim must still be flagged.
    assert any(c.level in ("needs_review", "unsupported") and "Windows" in c.message for c in checks)


@pytest.mark.parametrize("text", [
    "Built my own CLI tool for the team.",
    "Improved the system design of the reporting service.",
    "Prepared the product launch checklist.",
    "Reported to the engineering manager weekly.",
])
def test_nouns_and_adjectives_are_not_ownership_verbs(text: str) -> None:
    from evidence import added_ownership_verbs

    assert added_ownership_verbs(text, "Built a tool.") == []


@pytest.mark.parametrize("text, verb", [
    ("Designed the reporting service.", "designed"),
    ("Owned the release process.", "owned"),
    ("Managed a team of three.", "managed"),
    ("Launched the new dashboard.", "launched"),
])
def test_real_ownership_verbs_are_still_named(text: str, verb: str) -> None:
    from evidence import added_ownership_verbs

    assert added_ownership_verbs(text, "Built a tool.") == [verb]


# --- Review round 2: an ordinary word must never vouch for a two-letter acronym -----------
ACRONYM_RESUME = ("Jordan Example\njordan@example.com\nExperience\n"
                  "- Fixed its bugs and has shipped a Python tool for the support desk.\n")
ACRONYM_JOB = "Support Engineer at Globex (fictional company). Requires IT support and HA clustering experience."


def test_two_letter_acronyms_are_not_vouched_for_by_ordinary_words() -> None:
    from resume_validator import job_only_terms

    assert {"IT", "HA"} <= job_only_terms(ACRONYM_JOB, ACRONYM_RESUME)


def test_invented_acronym_experience_is_still_flagged_in_letters_and_edits() -> None:
    from resume_validator import check_edited_letter_text

    sentence = "I have three years of experience in IT support and HA clustering."
    letter = check_edited_letter_text("body", sentence, ACRONYM_RESUME, ACRONYM_JOB)
    edited = check_edited_text("experience", sentence, ACRONYM_RESUME, ACRONYM_JOB)
    for checks in (letter, edited):
        assert any("IT" in c.message and "HA" in c.message for c in checks), [c.message for c in checks]


def test_acronym_plurals_still_match_when_written_in_capitals() -> None:
    from evidence import normalize_text
    from resume_validator import contains_term

    source = "Built REST APIs and prompted LLMs."
    assert contains_term("API", normalize_text(source), source)
    assert contains_term("LLM", normalize_text(source), source)
    assert not contains_term("IT", normalize_text("Fixed its bugs."), "Fixed its bugs.")
    assert not contains_term("API", normalize_text(source))     # no raw text: variants not used


def test_noun_forms_in_the_source_do_not_hide_an_added_verb() -> None:
    from evidence import added_ownership_verbs

    assert added_ownership_verbs("Led the sales pipeline.", "Followed up on sales leads.") == ["led"]
    assert added_ownership_verbs("Headed the docs team.", "Wrote each section heading.") == ["headed"]
    assert added_ownership_verbs("Led the migration.", "Led the migration.") == []


def test_unchanged_line_with_a_noun_form_is_not_flagged() -> None:
    from evidence import added_ownership_verbs

    line = "Generated 40 qualified sales leads per month for 3 regions."
    assert added_ownership_verbs(line, line) == []
    assert added_ownership_verbs("Led 3 regions.", line) == ["led"]   # a real added verb still counts


def test_employer_name_without_its_bracketed_note_is_still_the_employer() -> None:
    """Live eval 2026-12-09 (partial-01): "contribute to Contoso Labs" was flagged as claiming
    experience with "Contoso, Labs" because the verified name carried "(fictional company)"."""
    from resume_validator import check_cover_letter
    from schemas import GeneratedCoverLetter

    data = json.loads((EXAMPLES_DIR / "sample_cover_letter.json").read_text())["letter"]
    job = JOB + "\nEmployer: Contoso Labs (fictional company). Contoso Labs builds data tools.\n"
    data["employer_name"] = "Contoso Labs (fictional company)"
    data["closing"] = {"text": "I would welcome the opportunity to discuss how my Python experience could "
                               "contribute to Contoso Labs.", "source_quotes": [], "user_context_quotes": []}
    checks = check_cover_letter(GeneratedCoverLetter.model_validate(data), RESUME, job)
    assert not [c for c in checks if c.location.startswith("closing") and "Contoso" in c.message]
    assert any(c.location == "employer_name" and c.level == "supported" for c in checks)
