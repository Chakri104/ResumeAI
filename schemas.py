# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Pydantic data models for structured LLM outputs (Phase 3).

How these models are used
-------------------------
* `ResumeAnalysis` is the schema Claude must fill in. helper.llm_json() converts it
  to a JSON schema (via anthropic.transform_schema) and sends it as a native
  structured output, then validates the reply with ResumeAnalysis.model_validate_json().
* `MatchResult` wraps a validated analysis, adds the Python evidence-check results
  (`evidence_issues`, see evidence.py) and `final_score`, which is calculated in
  Python (scoring.weighted_score). Claude never supplies it.

Structured-output compatibility (Claude Sonnet 5.5, verified 2026-12-07)
------------------------------------------------------------------------
* Every object forbids extra keys (`additionalProperties: false` is required by the API).
* Every field is required - no defaults - so the schema has zero optional parameters
  (the API allows at most 24 per request).
* The API does not support `minimum`/`maximum`/`minLength`/`maxLength`. The SDK's
  transform_schema() removes them from the sent schema and copies them into the field
  description as a hint. Pydantic still enforces them when we validate the reply.

Important limitation
--------------------
Passing validation proves the output has the right SHAPE (types, ranges, required
fields). It does NOT prove the content is TRUE: a schema cannot tell whether a
quoted "evidence" line really appears in the resume. Factual grounding is checked
separately by evidence.py (exact-quote checks) and, later, Phase 9 evaluation.
"""

from __future__ import annotations

import copy
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    WithJsonSchema,
    computed_field,
    create_model,
    model_validator,
)

from scoring import weighted_score

# A string that is not empty after trimming surrounding whitespace.
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# A 0-100 integer score.
Score = Annotated[int, Field(ge=0, le=100)]


class StrictModel(BaseModel):
    """Base class: reject unknown keys, never coerce types ("50" or true is not a score),
    and keep models immutable once validated."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class CategoryScore(StrictModel):
    """Claude's score for one scoring category, with its justification.

    `applicable=False` means the job description states nothing this category could be
    scored against. The score is then ignored and the category's weight is redistributed
    (see scoring.py). It must NOT be used for "the resume lacks evidence" - that is a low
    score, not a missing category.
    """

    applicable: bool = Field(
        description=(
            "false only if the job description states nothing this category could be "
            "scored against; true otherwise, even when the resume has no evidence."
        )
    )
    score: Score = Field(
        description="Score from 0 to 100 using the rubric. Use 0 when applicable is false."
    )
    explanation: NonEmptyStr = Field(
        description="One or two sentences naming the rubric band and why it applies."
    )
    evidence: list[NonEmptyStr] = Field(
        description=(
            "Exact quotes copied from the resume that support the score (one line or "
            "sentence each). Empty list if the resume contains no supporting evidence."
        )
    )


class ScoreBreakdown(StrictModel):
    """Per-category scores. Field names must match scoring.SCORE_WEIGHTS."""

    required_skills: CategoryScore = Field(
        description="How well the resume shows the job's REQUIRED skills."
    )
    experience_level: CategoryScore = Field(
        description="How well the candidate's years and type of experience fit the role."
    )
    domain_knowledge: CategoryScore = Field(
        description="Familiarity with the job's industry or problem domain."
    )
    tools_and_technologies: CategoryScore = Field(
        description="Match on the specific tools, frameworks and platforms named in the job."
    )

    @model_validator(mode="after")
    def _at_least_one_applicable(self) -> ScoreBreakdown:
        if not self.applicable_categories():
            raise ValueError("at least one category must be applicable")
        return self

    def as_scores(self) -> dict[str, int]:
        """Return {category_name: score}, the input format for scoring.weighted_score()."""
        return {name: getattr(self, name).score for name in type(self).model_fields}

    def applicable_categories(self) -> list[str]:
        """Names of the categories marked applicable."""
        return [name for name in type(self).model_fields if getattr(self, name).applicable]


class SkillMatch(StrictModel):
    """A job requirement that the resume provides evidence for."""

    skill: NonEmptyStr = Field(description="Name of the matched skill.")
    resume_evidence: NonEmptyStr = Field(
        description="An exact quote copied from the resume that shows this skill."
    )
    job_requirement: NonEmptyStr = Field(
        description="The requirement this skill satisfies, quoted exactly from the job description."
    )


class MissingSkill(StrictModel):
    """A job requirement NOT evidenced in the provided resume.

    "Missing" means the resume text does not show it. The candidate may still have
    the skill; the recommendation should suggest adding evidence only if it is true.
    """

    skill: NonEmptyStr = Field(description="Name of the skill or requirement not evidenced.")
    job_requirement: NonEmptyStr = Field(
        description=(
            "The requirement not evidenced in the resume, quoted exactly from the job description."
        )
    )
    importance: Literal["required", "preferred"] = Field(
        description="'required' if the job lists it as a requirement, otherwise 'preferred'."
    )
    explanation: NonEmptyStr = Field(
        description="Why this requirement is considered not evidenced in the resume."
    )
    recommendation: NonEmptyStr = Field(
        description=(
            "A concrete next step, e.g. a project to build or, if the candidate genuinely "
            "has the skill, how to show it. Never suggest claiming unearned experience."
        )
    )


class ResumeRewrite(StrictModel):
    """An improved version of an existing resume bullet point."""

    original: NonEmptyStr = Field(
        description="An existing resume bullet point, quoted exactly (without the bullet symbol)."
    )
    improved: NonEmptyStr = Field(
        description=(
            "The rewritten bullet. Use only facts in the original; do not add numbers, "
            "tools or achievements that the resume does not state."
        )
    )
    explanation: NonEmptyStr = Field(description="What changed and why it is better for this job.")

    @model_validator(mode="after")
    def _must_change_something(self) -> ResumeRewrite:
        if self.improved.casefold() == self.original.casefold():
            raise ValueError("improved bullet must differ from the original")
        return self


class ResumeAnalysis(StrictModel):
    """Claude's full analysis of one resume against one job description.

    Empty lists are valid: no matched skills (weak fit), no missing skills (every
    requirement evidenced), or no rewrites (bullets already strong).
    """

    summary: NonEmptyStr = Field(
        description="A 2-4 sentence professional summary of how well the resume fits the job."
    )
    score_breakdown: ScoreBreakdown
    matched_skills: list[SkillMatch] = Field(
        description="Job requirements the resume provides evidence for. May be empty."
    )
    missing_skills: list[MissingSkill] = Field(
        description="Job requirements not evidenced in the resume. May be empty."
    )
    suggested_rewrites: list[ResumeRewrite] = Field(
        description="Improvements to existing resume bullets. May be empty."
    )
    recommendations: list[NonEmptyStr] = Field(
        description="Actionable next steps for the candidate, most important first."
    )


IssueKind = Literal[
    "unsupported_evidence",       # quote not found in the resume
    "unsupported_requirement",    # quote not found in the job description
    "unknown_original_bullet",    # rewrite's "original" not found in the resume
    "skill_conflict",             # same skill listed as both matched and missing
    "possibly_misclassified",     # "missing" skill whose name appears in the resume
    "score_without_evidence",     # applicable category scored >= 40 with no evidence
    "new_number_in_rewrite",      # rewrite adds a number that the resume never states
    "added_claim_in_rewrite",     # rewrite adds an ownership verb or number its original lacks
    "possible_prompt_injection",  # instruction-like text found in a source document
]


class ValidationIssue(StrictModel):
    """A problem found by Python checks AFTER schema validation (not produced by Claude).

    severity "error": a claim could not be verified against the source documents.
    severity "warning": a heuristic suggests something may be wrong; review it.
    """

    kind: IssueKind
    severity: Literal["error", "warning"]
    location: NonEmptyStr  # e.g. "matched_skills[2].resume_evidence"
    message: NonEmptyStr


class MatchResult(StrictModel):
    """A validated analysis, the Python checks run on it, and the final weighted score.

    `final_score` is a computed field: it is always derived from the analysis using
    scoring.SCORE_WEIGHTS (not-applicable categories excluded), appears in
    model_dump()/JSON output, and cannot be passed in (extra="forbid" rejects it),
    so the LLM can never supply its own score.

    Unsupported claims are flagged in `evidence_issues`, never silently removed or
    replaced, and they do not change the score automatically.
    """

    analysis: ResumeAnalysis
    evidence_issues: list[ValidationIssue] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def final_score(self) -> int:
        breakdown = self.analysis.score_breakdown
        return weighted_score(breakdown.as_scores(), breakdown.applicable_categories())

    @property
    def evidence_errors(self) -> list[ValidationIssue]:
        return [i for i in self.evidence_issues if i.severity == "error"]

    @property
    def evidence_warnings(self) -> list[ValidationIssue]:
        return [i for i in self.evidence_issues if i.severity == "warning"]

    @property
    def evidence_verified(self) -> bool:
        """True when every quote was found in its source document (no errors)."""
        return not self.evidence_errors


# ===========================================================================
# Phase 7 - tailored resume generation
# ===========================================================================
# Design
# ------
# * `GeneratedResume` is the schema Claude fills in. Every factual item carries
#   `source_quotes`: exact quotes from the ORIGINAL resume that support it. These quotes
#   are evidence for checking, not resume content: resume_formatter.py turns the model
#   into plain presentation text and never shows them.
# * Information the resume does not contain is None (single values) or an empty list.
#   Every field is still REQUIRED, so the API schema keeps zero optional parameters and
#   Claude is never forced to invent a value.
# * API wire format (fixed 2026-12-07): the API rejected the resume schema with HTTP 400
#   "The compiled grammar is too large" (request req_011Cho3RCyxkMNNUVde91NCW). It had 14
#   nullable `anyOf` fields, and union types multiply the grammar size. Optional values
#   are now sent as plain strings (OptionalText) or plain objects (_optional_paragraph),
#   where "" means "not stated". A BeforeValidator turns "" into None while parsing, so the
#   Python models, the UI, the demo files, exports and evaluation all still see None.
#   Nothing is dropped: only blank values become None; an object with quotes but no text
#   fails validation instead of being discarded.
# * `FactCheck` and `ResumeGenerationResult` are produced by Python (resume_validator.py),
#   never by Claude: validation metadata is kept apart from the resume content.
# * Length limits are enforced by Pydantic when the reply is validated; the API only
#   sees them as hints in the field descriptions (see the module docstring).

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)]


def blank_to_none(value: object) -> object:
    """Wire format -> model: an empty or whitespace-only string means "not stated" (None)."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def blank_object_to_none(value: object) -> object:
    """Wire format -> model: an object whose text is blank AND whose lists are all empty is
    "not stated" (None). Anything else is validated normally, so no content is dropped."""
    if (isinstance(value, dict) and isinstance(value.get("text"), str) and not value["text"].strip()
            and all(not v for k, v in value.items() if k != "text")):
        return None
    return value


def _optional_paragraph(model: type[BaseModel]) -> dict[str, Any]:
    """The API schema for an optional paragraph object: the model's own schema, with the text
    allowed to be "" (meaning none). Inlined because it must not use a union."""
    schema = copy.deepcopy(model.model_json_schema())
    assert "$defs" not in schema, "optional paragraph models must not nest other models"
    schema.pop("title", None)
    schema.pop("description", None)
    text = schema["properties"]["text"]
    text.pop("minLength", None)
    text["description"] = (text.get("description", "") + ' Use "" (empty) with empty quote lists '
                           "when there is none.").strip()
    return schema


# Sent to the API as a plain string ("" = not stated); parsed to None. See the design notes.
OptionalText = Annotated[
    ShortText | None, BeforeValidator(blank_to_none), WithJsonSchema({"type": "string", "maxLength": 150})
]
LineText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
ParagraphText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
Quote = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]

SOURCE_QUOTES_DESCRIPTION = (
    "Exact quotes copied from the ORIGINAL resume (never from the job description or the "
    "previous analysis) that support this item, one line or sentence each. Empty only if "
    "no single line supports it; such items are flagged for human review."
)


def _quotes(max_items: int = 4) -> object:
    return Field(max_length=max_items, description=SOURCE_QUOTES_DESCRIPTION)


class SourcedText(StrictModel):
    """A sentence or bullet in the generated resume plus the resume lines it is based on."""

    text: LineText = Field(description="The resume text to display (one bullet or sentence).")
    source_quotes: list[Quote] = _quotes(6)


class ContactInfo(StrictModel):
    """Contact details copied from the resume. Null when the resume does not state them."""

    full_name: OptionalText = Field(description="The candidate's name exactly as in the resume.")
    email: OptionalText = Field(description="Email exactly as in the resume, or "" if not stated.")
    phone: OptionalText = Field(description="Phone number exactly as in the resume, or "" if not stated.")
    location: OptionalText = Field(description="Location exactly as in the resume, or "" if not stated.")
    links: list[ShortText] = Field(
        max_length=5, description="Profile or portfolio links exactly as in the resume. May be empty."
    )


class SkillGroup(StrictModel):
    category: ShortText = Field(description="Group name, e.g. 'Languages' or 'Tools'.")
    skills: list[ShortText] = Field(
        min_length=1, max_length=20,
        description="Skills stated in the resume, most relevant to the job first.",
    )
    source_quotes: list[Quote] = _quotes()


class ExperienceEntry(StrictModel):
    job_title: ShortText = Field(description="Job title exactly as stated in the resume.")
    employer: ShortText = Field(description="Employer name exactly as stated in the resume.")
    location: OptionalText = Field(description="Location if the resume states it, else "".")
    start_date: OptionalText = Field(description="Start date exactly as in the resume, or "" if not stated.")
    end_date: OptionalText = Field(
        description="End date exactly as in the resume ('Present' only if the resume says so), or "" if not stated."
    )
    bullets: list[SourcedText] = Field(
        max_length=8, description="Improved descriptions of what the resume says this role involved."
    )
    source_quotes: list[Quote] = _quotes()


class EducationEntry(StrictModel):
    qualification: ShortText = Field(description="Degree or qualification exactly as in the resume.")
    institution: ShortText = Field(description="Institution exactly as in the resume.")
    location: OptionalText = Field(description="Location if stated, else "".")
    dates: OptionalText = Field(description="Dates or graduation year exactly as in the resume, or "" if not stated.")
    details: list[SourcedText] = Field(
        max_length=5, description="Relevant coursework, honours or grades stated in the resume. May be empty."
    )
    source_quotes: list[Quote] = _quotes()


class ProjectEntry(StrictModel):
    name: ShortText = Field(description="Project name as stated in the resume.")
    context: OptionalText = Field(
        description="Context stated in the resume, e.g. 'personal project' or 'university course', or "" if not stated."
    )
    bullets: list[SourcedText] = Field(max_length=6, description="Improved project descriptions.")
    source_quotes: list[Quote] = _quotes()


class CertificationEntry(StrictModel):
    name: ShortText = Field(description="Certification exactly as stated in the resume.")
    issuer: OptionalText = Field(description="Issuer if stated, else "".")
    date: OptionalText = Field(description="Date if stated, else "".")
    source_quotes: list[Quote] = _quotes()


class AdditionalSection(StrictModel):
    heading: ShortText = Field(description="Heading of a section the original resume already has.")
    items: list[SourcedText] = Field(min_length=1, max_length=8)


class ChangeExplanation(StrictModel):
    section: ShortText = Field(description="The resume section that changed, e.g. 'Summary'.")
    change: LineText = Field(description="What was changed.")
    reason: LineText = Field(description="Why it helps for this job, without adding facts.")


class GeneratedResume(StrictModel):
    """A complete tailored resume written by Claude from the original resume only.

    Lists may be empty and single values None (sent as "") whenever the original resume does not
    provide the information. `changes` and `warnings` explain the result to the user
    and are not part of the resume itself.
    """

    contact: ContactInfo
    headline: OptionalText = Field(
        description="A short professional headline that describes the candidate truthfully, or "" if not stated."
    )
    summary: Annotated[SourcedText | None, BeforeValidator(blank_object_to_none),
                       WithJsonSchema(_optional_paragraph(SourcedText))] = Field(
        description="A 2-4 sentence professional summary tailored to the target role, or "" if not stated."
    )
    skill_groups: list[SkillGroup] = Field(max_length=8)
    experience: list[ExperienceEntry] = Field(max_length=10)
    education: list[EducationEntry] = Field(max_length=5)
    projects: list[ProjectEntry] = Field(max_length=8)
    certifications: list[CertificationEntry] = Field(max_length=10)
    achievements: list[SourcedText] = Field(max_length=10)
    additional_sections: list[AdditionalSection] = Field(max_length=4)
    changes: list[ChangeExplanation] = Field(
        max_length=20, description="The main changes made compared with the original resume."
    )
    warnings: list[LineText] = Field(
        max_length=10,
        description=(
            "Things the candidate should know, e.g. job requirements the resume does not show "
            "(so they were NOT added), or details that are missing such as dates."
        ),
    )


# ---------------------------------------------------------------------------
# Two-request generation (2026-12-07). The full GeneratedResume schema compiles to a
# grammar the API rejects ("The compiled grammar is too large"), so Claude fills it in two
# halves, built here from GeneratedResume's OWN field definitions (no drift possible):
#   profile: contact, headline, summary, skill_groups, education, certifications
#   history: experience, projects, achievements, additional_sections
# Each half also has its own `changes` and `warnings`, with half the list limit, so the
# concatenation always fits GeneratedResume. resume_generator.merge_resume_parts() joins
# them in Python and validates the result as a complete GeneratedResume.
# ---------------------------------------------------------------------------
RESUME_PART_SECTIONS: dict[str, tuple[str, ...]] = {
    "profile": ("contact", "headline", "summary", "skill_groups", "education", "certifications"),
    "history": ("experience", "projects", "achievements", "additional_sections"),
}
RESUME_SHARED_LISTS = ("changes", "warnings")   # written by both parts, concatenated
_PART_LIST_LIMITS = {"changes": 10, "warnings": 5}


def _resume_part_model(name: str, part: str, doc: str) -> type[StrictModel]:
    fields: dict[str, Any] = {}
    for field_name in (*RESUME_PART_SECTIONS[part], *RESUME_SHARED_LISTS):
        info = copy.deepcopy(GeneratedResume.model_fields[field_name])
        if field_name in _PART_LIST_LIMITS:
            info = Field(max_length=_PART_LIST_LIMITS[field_name], description=info.description)
            annotation = GeneratedResume.model_fields[field_name].annotation
        else:
            annotation = info.annotation   # deepcopied FieldInfo keeps validators and wire schema
        fields[field_name] = (annotation, info)
    return create_model(name, __base__=StrictModel, __doc__=doc, **fields)


ResumePartProfile = _resume_part_model(
    "ResumePartProfile", "profile",
    "Part 1 of 2 of a tailored resume: contact, headline, summary, skills, education and "
    "certifications only. Written from the original resume only.")
ResumePartHistory = _resume_part_model(
    "ResumePartHistory", "history",
    "Part 2 of 2 of a tailored resume: experience, projects, achievements and other existing "
    "sections only. Written from the original resume only.")
RESUME_PART_MODELS: dict[str, type[StrictModel]] = {"profile": ResumePartProfile, "history": ResumePartHistory}


ResumeStyle = Literal["ats", "modern", "graduate"]
EnglishVariant = Literal["british", "american"]


class GenerationPreferences(StrictModel):
    """User-selected preferences. Presentation only: never a source of facts."""

    style: ResumeStyle = "ats"
    english: EnglishVariant = "british"


SupportLevel = Literal["supported", "paraphrase", "needs_review", "unsupported"]
ClaimCategory = Literal[
    "contact", "headline", "summary", "skill", "employer", "job_title", "date",
    "qualification", "institution", "certification", "number", "project", "bullet",
    "source_quote", "edited_text", "prompt_injection",
    # Phase 8 (cover letters)
    "recipient", "greeting", "role", "company_claim", "paragraph", "user_context",
    # Two-request generation: consistency of the merged halves
    "merge",
]


class FactCheck(StrictModel):
    """One deterministic check of a generated claim against the original resume (Python).

    supported:    the claim appears in the resume (after normalisation).
    paraphrase:   reworded, but its supporting quotes or all its key words are in the resume.
    needs_review: cannot be confirmed automatically; a human must check it.
    unsupported:  contradicts or is absent from the resume (e.g. a new employer, degree,
                  number, or a term found only in the job description).
    None of these levels proves the claim is TRUE: see resume_validator.py.
    """

    location: NonEmptyStr
    category: ClaimCategory
    level: SupportLevel
    claim: NonEmptyStr
    message: NonEmptyStr


class ResumeGenerationResult(StrictModel):
    """A validated generated resume and the Python fact checks run on it.

    The resume is never modified by the checks; questionable content is only flagged.
    """

    resume: GeneratedResume
    fact_checks: list[FactCheck] = Field(default_factory=list)

    def checks_at(self, level: SupportLevel) -> list[FactCheck]:
        return [check for check in self.fact_checks if check.level == level]

    @property
    def needs_attention(self) -> list[FactCheck]:
        """Unsupported claims first, then claims that need a human check."""
        return self.checks_at("unsupported") + self.checks_at("needs_review")


# ===========================================================================
# Phase 8 - cover letters
# ===========================================================================
# GeneratedCoverLetter is what Claude fills in. As for GeneratedResume, every field is
# required but may be None (sent as "") / empty, so the model is never forced to invent a name, an
# address or a hiring manager. Evidence (source_quotes, user_context_quotes) and warnings
# are kept next to the text for checking and are never rendered into the letter.
LetterText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
UserName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
UserNotes = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class LetterParagraph(StrictModel):
    """One paragraph of the letter plus the evidence it is based on."""

    text: LetterText = Field(description="The paragraph as it should appear in the letter.")
    source_quotes: list[Quote] = Field(
        max_length=8,
        description=(
            "Exact quotes from the ORIGINAL resume that support the candidate facts in this "
            "paragraph. Empty if the paragraph states no candidate facts."
        ),
    )
    user_context_quotes: list[Quote] = Field(
        max_length=4,
        description=(
            "Exact quotes from <candidate_notes> (the candidate's own words) used in this "
            "paragraph, e.g. their motivation. Empty if none were used."
        ),
    )


class GeneratedCoverLetter(StrictModel):
    """A cover letter written by Claude from the candidate's resume and own notes only."""

    candidate_name: OptionalText = Field(description="The candidate's name exactly as in the resume, or "" if not stated.")
    candidate_contact: list[ShortText] = Field(
        max_length=4,
        description="Contact details (email, phone, location, link) copied exactly from the resume. May be empty.",
    )
    target_role: OptionalText = Field(description="The job title exactly as in the job description, or "" if not stated.")
    employer_name: OptionalText = Field(
        description="The employer's name only if the job description states it, else ""."
    )
    recipient_name: OptionalText = Field(
        description="The hiring manager's name ONLY if the candidate supplied it in <candidate_notes>, else ""."
    )
    greeting: ShortText = Field(
        description="e.g. 'Dear Hiring Manager,' or, with a supplied name, 'Dear <name>,'."
    )
    opening: LetterParagraph = Field(description="Why the candidate is writing and the role applied for.")
    body: list[LetterParagraph] = Field(
        min_length=1, max_length=3,
        description="1-3 paragraphs connecting the candidate's relevant experience and skills to the role.",
    )
    motivation: Annotated[LetterParagraph | None, BeforeValidator(blank_object_to_none),
                          WithJsonSchema(_optional_paragraph(LetterParagraph))] = Field(
        description=(
            "Why the candidate wants this role, based ONLY on <candidate_notes> and facts in the "
            "resume, or empty (text \"\") if the candidate gave no motivation and none is stated in the resume."
        )
    )
    closing: LetterParagraph = Field(description="A short closing paragraph.")
    sign_off: ShortText = Field(description="e.g. 'Kind regards,' or 'Sincerely,'.")
    warnings: list[LineText] = Field(
        max_length=8,
        description="Things the candidate should check or add, e.g. job requirements the resume does not show.",
    )


LetterTone = Literal["professional", "concise", "enthusiastic"]


class CoverLetterPreferences(StrictModel):
    """User choices for one cover letter.

    tone and english are fixed options. hiring_manager and user_context are the user's own
    words: they are treated as facts the user supplied (and checked against), but they are
    still untrusted text in the prompt (escaped and screened for injected instructions).
    """

    tone: LetterTone = "professional"
    english: EnglishVariant = "british"
    hiring_manager: UserName | None = None
    user_context: UserNotes | None = None


class CoverLetterResult(StrictModel):
    """A validated generated cover letter and the Python fact checks run on it."""

    letter: GeneratedCoverLetter
    fact_checks: list[FactCheck] = Field(default_factory=list)

    def checks_at(self, level: SupportLevel) -> list[FactCheck]:
        return [check for check in self.fact_checks if check.level == level]

    @property
    def needs_attention(self) -> list[FactCheck]:
        return self.checks_at("unsupported") + self.checks_at("needs_review")
