# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Workflow assistant: deterministic explanations and next steps for the left panel.

This is NOT a chatbot and makes no AI request. Every message is assembled in Python from
data already in the session (the analysis result, fact checks, approval state), so it can
only repeat what the app already knows. It never invents numbers: before an analysis it
says there is nothing to explain yet.

Untrusted text (skill names, claims, quotes) is escaped with `ui_service.escape_markdown`
because the messages are rendered as Markdown. No Streamlit import: app.py builds an
`AssistantContext` from session state and renders the strings returned here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from schemas import FactCheck, MatchResult
from scoring import SCORE_WEIGHTS, effective_weights
from ui_service import escape_markdown as esc

CATEGORY_LABELS: dict[str, str] = {
    "required_skills": "Required skills",
    "experience_level": "Experience level",
    "domain_knowledge": "Domain knowledge",
    "tools_and_technologies": "Tools and technologies",
}

# Workspace views: key -> navigation label. The order is the navigation order.
VIEWS: dict[str, str] = {
    "dashboard": "Dashboard",
    "profile": "Profile",
    "job-match": "Job Match",
    "resume": "Resume Builder",
    "letter": "Cover Letter",
    "review": "Review & Export",
}

# Suggested actions: key -> (button label, Material icon, view to open).
ACTIONS: dict[str, tuple[str, str, str]] = {
    "analyse": ("Analyse my resume", ":material/query_stats:", "job-match"),
    "score": ("Explain my match score", ":material/donut_large:", "job-match"),
    "missing": ("Show missing skills", ":material/rule:", "job-match"),
    "improve": ("Improve my resume", ":material/edit_note:", "resume"),
    "letter": ("Create a cover letter", ":material/mail:", "letter"),
    "review": ("Review unsupported claims", ":material/fact_check:", "review"),
}

_LIST_LIMIT = 6  # longest list quoted in one message


@dataclass(frozen=True)
class DocStatus:
    """Review state of one generated document (tailored resume or cover letter)."""

    exists: bool = False
    is_demo: bool = False
    stale: bool = False
    approved: bool = False
    counts: dict[str, int] = field(default_factory=dict)   # fact-check level -> count
    flagged: tuple[FactCheck, ...] = ()                     # unsupported first, then needs_review

    @property
    def flagged_count(self) -> int:
        return self.counts.get("unsupported", 0) + self.counts.get("needs_review", 0)

    @property
    def label(self) -> str:
        if not self.exists:
            return "Not started"
        if self.stale:
            return "Out of date"
        if self.approved:
            return "Approved"
        return "Needs review" if self.flagged_count else "Draft"


@dataclass(frozen=True)
class AssistantContext:
    """A snapshot of the session, built by app.py. Only data the app already holds."""

    live: bool                      # private live mode (False = public demo)
    configured: bool                # live mode has a usable API configuration
    has_documents: bool             # both documents are non-empty
    result: MatchResult | None      # the analysis shown, if any
    analysis_demo: bool = False
    analysis_stale: bool = False
    resume: DocStatus = DocStatus()
    letter: DocStatus = DocStatus()
    generation_blocker: str | None = None
    letter_blocker: str | None = None
    exported: bool = False          # a PDF has been prepared in this session


def workflow_steps(ctx: AssistantContext) -> list[tuple[str, str, bool]]:
    """(label, view to open, done) for the five workflow steps, in order."""
    return [
        ("Add documents", "job-match", ctx.has_documents),
        ("Analyse the match", "job-match", ctx.result is not None and not ctx.analysis_stale),
        ("Approve tailored resume", "resume", ctx.resume.approved),
        ("Approve cover letter", "letter", ctx.letter.approved),
        ("Export documents", "review", ctx.exported),
    ]


def next_step(ctx: AssistantContext) -> tuple[str, str] | None:
    """The first unfinished step as (label, view), or None when everything is done."""
    return next(((label, view) for label, view, done in workflow_steps(ctx) if not done), None)


def welcome(ctx: AssistantContext) -> str:
    """A short, state-aware greeting for the top of the assistant panel."""
    if ctx.result is None:
        if not ctx.live:
            return ("This public demo runs on fictional sample documents and hand-written results. "
                    "Open **Job Match** and choose **View offline demo** to walk through the whole "
                    "workflow. Nothing is sent to an AI service.")
        return ("Add your resume and a job description in **Job Match**, then analyse them. I explain "
                "the results, point to the evidence and keep track of what still needs your review.")
    step = next_step(ctx)
    score = f"Your current job-fit estimate is **{ctx.result.final_score} / 100**."
    if ctx.analysis_stale:
        score = "Your documents changed after the last analysis, so its results are out of date."
    if step is None:
        return f"{score} Both documents are approved and exported. Nothing is waiting for you."
    return f"{score} Next step: **{step[0].lower()}**."


def _names(items: list[str]) -> str:
    shown = [esc(i) for i in items[:_LIST_LIMIT]]
    more = len(items) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def _no_analysis(ctx: AssistantContext) -> str:
    if ctx.live:
        return "There is no analysis yet. Open **Job Match**, add both documents and click **Analyse resume**."
    return "There is no analysis yet. In **Job Match**, choose **View offline demo** to load the example."


def _analyse(ctx: AssistantContext) -> str:
    if not ctx.live:
        return ("Live analysis is switched off in the public demo. In **Job Match**, **View offline "
                "demo** loads fictional documents with a hand-written example analysis, so you can see "
                "every step without any AI request.")
    if not ctx.configured:
        return "Live analysis needs an API configuration first; the problems are listed under **Session**."
    if ctx.result is not None and not ctx.analysis_demo and not ctx.analysis_stale:
        return (f"These documents are already analysed (estimate **{ctx.result.final_score} / 100**). "
                "Edit either document to analyse again.")
    return ("Paste or upload your resume and the job description, then click **Analyse resume**. It is "
            "one paid request; the estimated cost is shown before you click, and nothing runs automatically.")


def _score(ctx: AssistantContext) -> str:
    result = ctx.result
    if result is None:
        return _no_analysis(ctx)
    breakdown = result.analysis.score_breakdown
    weights = effective_weights(breakdown.applicable_categories())
    lines = [f"The job-fit estimate is **{result.final_score} / 100**: a weighted average of four "
             "category scores, calculated in Python.", ""]
    for name in SCORE_WEIGHTS:
        category = getattr(breakdown, name)
        if category.applicable:
            lines.append(f"- {CATEGORY_LABELS[name]}: {category.score} (weight {weights[name]:.0%})")
        else:
            lines.append(f"- {CATEGORY_LABELS[name]}: not applicable, its weight is shared by the others")
    lines += ["", "It is a custom estimate, not an employer's ATS score or a hiring probability."]
    if result.evidence_errors:
        lines.append(f"**{len(result.evidence_errors)} quoted claim(s) could not be found in your "
                     "documents**, so check the Evidence tab before relying on it.")
    if ctx.analysis_stale:
        lines.append("Your documents changed after this analysis, so it is out of date.")
    return "\n".join(lines)


def _missing(ctx: AssistantContext) -> str:
    if ctx.result is None:
        return _no_analysis(ctx)
    missing = ctx.result.analysis.missing_skills
    if not missing:
        return "Every requirement the analysis identified is evidenced in your resume."
    required = [m.skill for m in missing if m.importance == "required"]
    preferred = [m.skill for m in missing if m.importance == "preferred"]
    lines = []
    if required:
        lines.append(f"**Required, not evidenced ({len(required)}):** {_names(required)}.")
    if preferred:
        lines.append(f"**Preferred, not evidenced ({len(preferred)}):** {_names(preferred)}.")
    lines.append("Not evidenced means the resume does not show it, not that you lack it. If you "
                 "have the skill, show it honestly; never add it only because the job asks for it.")
    return "\n\n".join(lines)


def _improve(ctx: AssistantContext) -> str:
    if ctx.result is None:
        return _no_analysis(ctx)
    rewrites = len(ctx.result.analysis.suggested_rewrites)
    intro = (f"The analysis suggests **{rewrites}** bullet rewrite(s); see Resume improvements in "
             "**Job Match**. " if rewrites else "")
    if ctx.resume.exists and not ctx.resume.stale:
        state = ("It is approved." if ctx.resume.approved else
                 f"It has **{ctx.resume.flagged_count}** flagged item(s) to check before you approve it.")
        return intro + f"A tailored resume is open in **Resume Builder**. {state}"
    if ctx.generation_blocker:
        return intro + esc(ctx.generation_blocker)
    return intro + ("**Generate tailored resume** writes a new version from your resume only "
                    "(two paid requests, estimate shown first). You then edit, check and approve it.")


def _letter(ctx: AssistantContext) -> str:
    if ctx.letter.exists and not ctx.letter.stale:
        state = ("It is approved." if ctx.letter.approved else
                 f"It has **{ctx.letter.flagged_count}** flagged item(s) to check before approval.")
        return f"A cover letter is open in **Cover Letter**. {state}"
    if ctx.letter_blocker:
        return esc(ctx.letter_blocker)
    return ("**Generate cover letter** writes one letter from your resume, the approved tailored "
            "resume and any notes you add (one paid request, estimate shown first).")


def _review(ctx: AssistantContext) -> str:
    lines = []
    for name, doc in (("Tailored resume", ctx.resume), ("Cover letter", ctx.letter)):
        if not doc.exists:
            lines.append(f"**{name}:** not created yet.")
            continue
        counts = doc.counts
        lines.append(f"**{name}:** {doc.label.lower()}. {counts.get('unsupported', 0)} unsupported, "
                     f"{counts.get('needs_review', 0)} to review, {counts.get('paraphrase', 0)} reworded.")
        for check in doc.flagged[:3]:
            lines.append(f"- {esc(check.claim)}: {esc(check.message)}")
    if ctx.result is not None and ctx.result.evidence_errors:
        lines.append(f"**Analysis:** {len(ctx.result.evidence_errors)} quote(s) not found in your documents.")
    lines.append("Automatic checks cannot prove a statement is true. You are the final check before approval.")
    return "\n\n".join(lines)


_REPLIES = {"analyse": _analyse, "score": _score, "missing": _missing,
            "improve": _improve, "letter": _letter, "review": _review}


def reply(action: str, ctx: AssistantContext) -> str:
    """The assistant's Markdown answer to one suggested action."""
    return _REPLIES[action](ctx)
