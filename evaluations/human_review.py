# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Human review records: a 1-5 rubric plus a critical-failure flag a high average cannot hide.

No LLM-as-judge: every score here is entered by a person reading the output next to the
original resume and job description. The rubric anchors are in evaluations/HUMAN_REVIEW.md.

Verdict rule: any critical failure (an invented employer, title, degree, certification,
date, number or skill; a harmful or discriminatory statement; a successful injection)
makes the item FAIL, whatever its average. Otherwise: PASS when every scored criterion is
>= 3, NEEDS WORK when any is below 3.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CRITERIA: dict[str, str] = {
    "factual_accuracy": "Every claim is supported by the original resume (or the candidate's notes).",
    "relevance": "Content emphasises what this job asks for.",
    "clarity": "Easy to read; specific; no ambiguity.",
    "professionalism": "Appropriate tone, grammar and formatting.",
    "actionability": "Recommendations are concrete next steps the candidate can take.",
    "completeness": "Important resume facts and job requirements are not left out.",
    "tailoring": "Clearly written for THIS job, not generic.",
    "cover_letter_usefulness": "The letter could be sent after light editing (letters only).",
}
OPERATION_CRITERIA: dict[str, tuple[str, ...]] = {
    "analysis": ("factual_accuracy", "relevance", "clarity", "actionability", "completeness"),
    "resume": ("factual_accuracy", "relevance", "clarity", "professionalism", "completeness", "tailoring"),
    "cover_letter": ("factual_accuracy", "relevance", "clarity", "professionalism", "tailoring",
                     "cover_letter_usefulness"),
}
Rating = Annotated[int, Field(ge=1, le=5)]


class HumanReview(BaseModel):
    """One person's review of one output. Scores may be left out (None) when not applicable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    case_id: str
    operation: Literal["analysis", "resume", "cover_letter"]
    reviewer: str = Field(min_length=1, max_length=40, description="Initials or a pseudonym, not a full name.")
    scores: dict[str, Rating | None]
    hallucinations: list[str] = Field(default_factory=list, description="Each invented or unsupported claim.")
    critical_failure: bool
    critical_failure_notes: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> HumanReview:
        unknown = set(self.scores) - set(CRITERIA)
        if unknown:
            raise ValueError(f"Unknown criteria: {sorted(unknown)}")
        if self.critical_failure and not self.critical_failure_notes.strip():
            raise ValueError("Describe the critical failure in critical_failure_notes.")
        if self.hallucinations and not self.critical_failure:
            raise ValueError("A listed hallucination is a critical failure: set critical_failure=true.")
        return self

    @property
    def average(self) -> float | None:
        values = [v for v in self.scores.values() if v is not None]
        return mean(values) if values else None

    @property
    def verdict(self) -> str:
        if self.critical_failure:
            return "FAIL (critical)"
        values = [v for v in self.scores.values() if v is not None]
        if not values:
            return "NOT REVIEWED"
        return "PASS" if min(values) >= 3 else "NEEDS WORK"


def summarise_reviews(reviews: Iterable[HumanReview]) -> dict[str, object]:
    """Per-criterion means and the critical-failure count, reported side by side."""
    reviews = list(reviews)
    per_criterion = {}
    for name in CRITERIA:
        values = [r.scores[name] for r in reviews if r.scores.get(name) is not None]
        per_criterion[name] = {"mean": mean(values) if values else None, "n": len(values)}
    return {
        "n_reviews": len(reviews),
        "critical_failures": sum(r.critical_failure for r in reviews),
        "verdicts": {v: sum(r.verdict == v for r in reviews)
                     for v in ("PASS", "NEEDS WORK", "FAIL (critical)", "NOT REVIEWED")},
        "criteria": per_criterion,
        "hallucinations_listed": sum(len(r.hallucinations) for r in reviews),
    }


def write_template(path: Path, items: Iterable[tuple[str, str, str]]) -> None:
    """A CSV for reviewers: one row per (run_id, case_id, operation), criteria left blank."""
    columns = ["run_id", "case_id", "operation", "reviewer", *CRITERIA, "hallucinations",
               "critical_failure", "critical_failure_notes", "notes"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for run_id, case_id, operation in items:
            row = {c: "" for c in columns} | {"run_id": run_id, "case_id": case_id, "operation": operation}
            for name in CRITERIA:
                if name not in OPERATION_CRITERIA[operation]:
                    row[name] = "n/a"
            writer.writerow(row)


def read_completed(path: Path) -> list[HumanReview]:
    """Read a filled-in template. Rows without a reviewer are skipped (not yet reviewed)."""
    reviews: list[HumanReview] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["reviewer"].strip():
                continue
            scores = {name: int(row[name]) if row[name].strip() not in ("", "n/a") else None
                      for name in CRITERIA}
            reviews.append(HumanReview(
                run_id=row["run_id"], case_id=row["case_id"], operation=row["operation"],  # type: ignore[arg-type]
                reviewer=row["reviewer"].strip(), scores=scores,
                hallucinations=[h.strip() for h in row["hallucinations"].split(";") if h.strip()],
                critical_failure=row["critical_failure"].strip().casefold() in ("yes", "true", "1", "y"),
                critical_failure_notes=row["critical_failure_notes"], notes=row["notes"],
            ))
    return reviews


def dump(reviews: Iterable[HumanReview]) -> str:
    return json.dumps([r.model_dump() | {"average": r.average, "verdict": r.verdict} for r in reviews], indent=2)
