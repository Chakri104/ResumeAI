# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Deterministic weighted scoring (pure Python, no API access).

Kept separate from matcher.py so that scoring can be imported by schemas.py
without a circular import, and so the arithmetic can be tested on its own.

Design rule: Claude scores each category (0-100) with evidence; the final score is
calculated here, never supplied by the LLM.

Not-applicable categories
-------------------------
If the job description states nothing a category could be scored against (for
example, it names no tools at all), the category is marked not applicable. It is
then left out and the remaining weights are scaled up proportionally, so an absent
requirement is never counted as a candidate failure (a 0).
Example: tools (10%) not applicable -> required 50/90, experience 25/90, domain 15/90.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

# Category weights (must sum to 1.0). Keys match the fields of schemas.ScoreBreakdown.
SCORE_WEIGHTS: dict[str, float] = {
    "required_skills": 0.50,
    "experience_level": 0.25,
    "domain_knowledge": 0.15,
    "tools_and_technologies": 0.10,
}


def weighted_score(
    category_scores: Mapping[str, int],
    applicable: Collection[str] | None = None,
) -> int:
    """Combine 0-100 category scores into one 0-100 score using SCORE_WEIGHTS.

    Args:
        category_scores: a score for every category in SCORE_WEIGHTS.
        applicable: categories to include. None means all. Excluded categories'
            weight is redistributed proportionally across the included ones.

    Rounds half up (79.5 -> 80), unlike Python's round(), which rounds half to even.

    Raises:
        ValueError: missing/unexpected categories, a score outside 0-100, or no
            applicable categories.
    """
    if set(category_scores) != set(SCORE_WEIGHTS):
        raise ValueError(
            f"Expected categories {sorted(SCORE_WEIGHTS)}, got {sorted(category_scores)}."
        )
    for name, score in category_scores.items():
        if not 0 <= score <= 100:
            raise ValueError(f"Score for {name} must be between 0 and 100.")

    weights = effective_weights(applicable)
    total = sum(weight * category_scores[name] for name, weight in weights.items())
    # round(..., 9) removes float noise such as 79.49999999 before rounding half up.
    return int(round(total, 9) + 0.5)


def effective_weights(applicable: Collection[str] | None = None) -> dict[str, float]:
    """The weights actually applied: applicable categories only, rescaled to sum to 1.0.

    Categories that are not applicable get no entry. With every category applicable,
    this equals SCORE_WEIGHTS. Used by weighted_score() and shown in the UI.

    Raises:
        ValueError: no applicable categories, or an unknown category name.
    """
    included = set(SCORE_WEIGHTS) if applicable is None else set(applicable)
    if not included:
        raise ValueError("At least one category must be applicable.")
    if not included <= set(SCORE_WEIGHTS):
        raise ValueError(f"Unknown categories: {sorted(included - set(SCORE_WEIGHTS))}.")
    total_weight = sum(SCORE_WEIGHTS[name] for name in included)
    # Keep SCORE_WEIGHTS order so callers can rely on a stable category order.
    return {name: SCORE_WEIGHTS[name] / total_weight for name in SCORE_WEIGHTS if name in included}
