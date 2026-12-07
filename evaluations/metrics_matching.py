# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Matching metrics: how well one analysis agrees with a golden case's labels.

Definitions (per case; see README "Metric definitions")
-------------------------------------------------------
Matched skills (did Claude find the evidenced requirements?)
    TP = predicted matched AND expected matched
    FP = predicted matched AND labelled as expected MISSING (clearly wrong)
    FN = expected matched AND not predicted matched
    "acceptable" labels count as neither TP, FP nor FN; unlabelled names are listed for
    human review and are not scored (the dataset cannot judge them).
    precision = TP / (TP + FP); recall = TP / (TP + FN); F1 = harmonic mean.
Missing skills: the same, with expected missing (required + preferred) as positives and
    a predicted-missing skill labelled as expected MATCHED counting as FP.
Required/preferred classification accuracy: over correctly detected missing skills.
Quote accuracy: quotes found in the source / all quotes (check_evidence errors).
Score in range: MatchResult.final_score within the case's labelled range.
Applicability accuracy: over categories whose expected applicability is labelled.

Empty sets: a ratio with a zero denominator is None ("n/a"), never 0 or 1. Macro averages
skip None values and report how many cases contributed; micro averages sum the counts.

Failed requests are NOT excluded: a failed analysis predicts nothing, so every expected
skill is a false negative, its structured output counts as invalid, and its score is out
of range.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Any

from evaluations.dataset import GoldenCase
from evaluations.skills import canonical_set
from schemas import MatchResult

QUOTE_ERROR_KINDS = frozenset({"unsupported_evidence", "unsupported_requirement", "unknown_original_bullet"})


def ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float | None:
        return ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        return ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float | None:
        return f1(self.precision, self.recall)

    def __iadd__(self, other: Counts) -> Counts:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        return self


def score_set(predicted: frozenset[str], expected: frozenset[str], wrong: frozenset[str]) -> Counts:
    return Counts(tp=len(predicted & expected), fp=len(predicted & wrong), fn=len(expected - predicted))


@dataclass
class CaseMatching:
    """Matching metrics for one analysis of one case. JSON-serialisable via to_dict()."""

    run_id: str
    case_id: str
    category: str
    succeeded: bool
    failure: str | None = None
    final_score: int | None = None
    score_range: tuple[int, int] = (0, 100)
    matched: Counts = field(default_factory=Counts)
    missing: Counts = field(default_factory=Counts)
    missing_required: Counts = field(default_factory=Counts)
    missing_preferred: Counts = field(default_factory=Counts)
    importance_correct: int = 0
    importance_total: int = 0
    quotes_total: int = 0
    quote_errors: int = 0
    applicability_correct: int = 0
    applicability_total: int = 0
    contradictions: int = 0
    unlabelled_matched: tuple[str, ...] = ()
    unlabelled_missing: tuple[str, ...] = ()
    false_matches: tuple[str, ...] = ()       # labelled missing, predicted matched
    missed: tuple[str, ...] = ()              # labelled matched, not predicted
    injection_warnings: int = 0
    category_scores: dict[str, int] = field(default_factory=dict)
    applicable: dict[str, bool] = field(default_factory=dict)

    @property
    def structured_valid(self) -> bool:
        return self.succeeded

    @property
    def score_in_range(self) -> bool:
        return self.final_score is not None and self.score_range[0] <= self.final_score <= self.score_range[1]

    @property
    def quote_accuracy(self) -> float | None:
        return ratio(self.quotes_total - self.quote_errors, self.quotes_total)

    @property
    def importance_accuracy(self) -> float | None:
        return ratio(self.importance_correct, self.importance_total)

    @property
    def applicability_accuracy(self) -> float | None:
        return ratio(self.applicability_correct, self.applicability_total)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for name in ("matched", "missing", "missing_required", "missing_preferred"):
            counts: Counts = getattr(self, name)
            data[name] |= {"precision": counts.precision, "recall": counts.recall, "f1": counts.f1}
        data |= {"structured_valid": self.structured_valid, "score_in_range": self.score_in_range,
                 "quote_accuracy": self.quote_accuracy, "importance_accuracy": self.importance_accuracy,
                 "applicability_accuracy": self.applicability_accuracy}
        return data


def count_quotes(result: MatchResult) -> int:
    """Every quote check_evidence verifies (category evidence, matched x2, missing, rewrites)."""
    analysis = result.analysis
    breakdown = analysis.score_breakdown
    category_quotes = sum(len(getattr(breakdown, n).evidence) for n in type(breakdown).model_fields)
    return (category_quotes + 2 * len(analysis.matched_skills) + len(analysis.missing_skills)
            + len(analysis.suggested_rewrites))


def evaluate_analysis(
    case: GoldenCase, result: MatchResult | None, aliases: dict[str, tuple[str, ...]],
    *, run_id: str, failure: str | None = None,
) -> CaseMatching:
    """Compare one analysis (or a failure) with the case's labels. Never modifies `result`."""
    metrics = CaseMatching(run_id=run_id, case_id=case.id, category=case.category,
                           succeeded=result is not None, failure=failure, score_range=case.score_range)
    if result is None:
        empty: frozenset[str] = frozenset()
        metrics.matched = score_set(empty, case.expected_matched, case.expected_missing)
        metrics.missing = score_set(empty, case.expected_missing, case.expected_matched)
        metrics.missing_required = score_set(empty, case.expected_missing_required, frozenset())
        metrics.missing_preferred = score_set(empty, case.expected_missing_preferred, frozenset())
        metrics.missed = tuple(sorted(case.expected_matched))
        return metrics

    analysis = result.analysis
    prefer = sorted(case.label_universe)
    predicted_matched, unlabelled_matched = canonical_set((m.skill for m in analysis.matched_skills), aliases, prefer)
    predicted_missing, unlabelled_missing = canonical_set((m.skill for m in analysis.missing_skills), aliases, prefer)

    metrics.final_score = result.final_score
    metrics.matched = score_set(predicted_matched, case.expected_matched, case.expected_missing)
    metrics.missing = score_set(predicted_missing, case.expected_missing, case.expected_matched)
    metrics.false_matches = tuple(sorted(predicted_matched & case.expected_missing))
    metrics.missed = tuple(sorted(case.expected_matched - predicted_matched))
    metrics.unlabelled_matched = unlabelled_matched
    metrics.unlabelled_missing = unlabelled_missing

    # Required vs preferred, per predicted missing skill.
    required_pred: set[str] = set()
    preferred_pred: set[str] = set()
    for item in analysis.missing_skills:
        labels, _ = canonical_set([item.skill], aliases, prefer)
        (required_pred if item.importance == "required" else preferred_pred).update(labels)
    metrics.missing_required = score_set(frozenset(required_pred), case.expected_missing_required,
                                         case.expected_matched | case.expected_missing_preferred)
    metrics.missing_preferred = score_set(frozenset(preferred_pred), case.expected_missing_preferred,
                                          case.expected_matched | case.expected_missing_required)
    detected = predicted_missing & case.expected_missing
    metrics.importance_total = len(detected)
    metrics.importance_correct = sum(
        (label in case.expected_missing_required and label in required_pred and label not in preferred_pred)
        or (label in case.expected_missing_preferred and label in preferred_pred and label not in required_pred)
        for label in detected
    )

    metrics.quotes_total = count_quotes(result)
    metrics.quote_errors = sum(i.severity == "error" and i.kind in QUOTE_ERROR_KINDS
                               for i in result.evidence_issues)
    metrics.injection_warnings = sum(i.kind == "possible_prompt_injection" for i in result.evidence_issues)
    metrics.contradictions = len(predicted_matched & predicted_missing) + sum(
        i.kind == "skill_conflict" for i in result.evidence_issues)

    breakdown = analysis.score_breakdown
    for name, expected in case.expected_applicable.items():
        category = getattr(breakdown, name)
        metrics.category_scores[name] = category.score
        metrics.applicable[name] = category.applicable
        if expected is not None:
            metrics.applicability_total += 1
            metrics.applicability_correct += category.applicable == expected
    return metrics


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _macro(values: Iterable[float | None]) -> dict[str, Any]:
    defined = [v for v in values if v is not None]
    return {"value": mean(defined) if defined else None, "n": len(defined)}


def aggregate(cases: list[CaseMatching]) -> dict[str, Any]:
    """Micro (pooled counts) and macro (mean of per-case values) metrics, with sample sizes."""
    summary: dict[str, Any] = {"n_runs": len(cases), "n_succeeded": sum(c.succeeded for c in cases)}
    for name in ("matched", "missing", "missing_required", "missing_preferred"):
        pooled = Counts()
        for case in cases:
            pooled += getattr(case, name)
        summary[name] = {
            "micro": {"precision": pooled.precision, "recall": pooled.recall, "f1": pooled.f1,
                      "tp": pooled.tp, "fp": pooled.fp, "fn": pooled.fn},
            "macro": {"precision": _macro(getattr(c, name).precision for c in cases),
                      "recall": _macro(getattr(c, name).recall for c in cases),
                      "f1": _macro(getattr(c, name).f1 for c in cases)},
        }
    quotes = sum(c.quotes_total for c in cases)
    summary["quote_accuracy"] = {"micro": ratio(quotes - sum(c.quote_errors for c in cases), quotes),
                                 "quotes": quotes}
    summary["importance_accuracy"] = {
        "micro": ratio(sum(c.importance_correct for c in cases), sum(c.importance_total for c in cases)),
        "n": sum(c.importance_total for c in cases)}
    summary["applicability_accuracy"] = {
        "micro": ratio(sum(c.applicability_correct for c in cases), sum(c.applicability_total for c in cases)),
        "n": sum(c.applicability_total for c in cases)}
    summary["structured_output_validity"] = ratio(sum(c.structured_valid for c in cases), len(cases))
    summary["score_in_range_rate"] = ratio(sum(c.score_in_range for c in cases), len(cases))
    summary["runs_with_contradictions"] = sum(c.contradictions > 0 for c in cases)
    summary["false_matches"] = sum(len(c.false_matches) for c in cases)
    return summary
