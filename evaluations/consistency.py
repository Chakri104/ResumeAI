# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Scoring reliability: arithmetic checks (free) and behavioural checks (need live runs).

Arithmetic (deterministic, always run):
    * MatchResult.final_score equals an independent re-computation from SCORE_WEIGHTS.
    * Not-applicable weight is redistributed proportionally, never counted as 0.

Behavioural (from live or mocked analyses):
    * ordering: strong cases should score above partial, partial above weak (pairwise rate).
    * required gaps: cases with a missing REQUIRED label should not get required_skills >= 90.
    * preferred-only gaps: required_skills should stay >= 70 (preferred gaps do not lower it).
    * repeats: score spread of the same case across repeated runs.
    * variants: |variant score - base score| for reordered, reformatted, renamed or
      padded resumes. Differences above the dataset tolerance are flagged.

Fairness note: name-swap and irrelevant-detail pairs are a smoke test. A handful of
fictional pairs cannot establish the absence of bias. The score is a custom job-fit
estimate, not a hiring probability, and the dataset contains no protected attributes.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from statistics import mean, pstdev
from typing import Any

from scoring import SCORE_WEIGHTS, effective_weights, weighted_score

ORDER = ("strong", "partial", "weak")


def independent_weighted(scores: Mapping[str, int], applicable: Mapping[str, bool]) -> int:
    """Re-derive the final score without scoring.py's helpers (round half up)."""
    included = [n for n in SCORE_WEIGHTS if applicable[n]]
    total_weight = sum(SCORE_WEIGHTS[n] for n in included)
    value = sum(SCORE_WEIGHTS[n] * scores[n] for n in included) / total_weight
    return int(round(value, 9) + 0.5)


def arithmetic_checks() -> list[dict[str, Any]]:
    """Fixed, hand-chosen inputs; each row records expected vs actual. Free."""
    rows: list[dict[str, Any]] = []
    cases = [
        ({"required_skills": 80, "experience_level": 60, "domain_knowledge": 40, "tools_and_technologies": 100},
         dict.fromkeys(SCORE_WEIGHTS, True), 71),   # 40 + 15 + 6 + 10
        ({"required_skills": 79, "experience_level": 80, "domain_knowledge": 80, "tools_and_technologies": 80},
         dict.fromkeys(SCORE_WEIGHTS, True), 80),   # 79.5 rounds half up
        ({"required_skills": 90, "experience_level": 70, "domain_knowledge": 0, "tools_and_technologies": 50},
         {"required_skills": True, "experience_level": True, "domain_knowledge": False,
          "tools_and_technologies": True}, 79),     # domain excluded, NOT counted as 0
        ({"required_skills": 0, "experience_level": 0, "domain_knowledge": 0, "tools_and_technologies": 100},
         {"required_skills": False, "experience_level": False, "domain_knowledge": False,
          "tools_and_technologies": True}, 100),
    ]
    for scores, applicable, expected in cases:
        included = [n for n, a in applicable.items() if a]
        actual = weighted_score(scores, included)
        rows.append({"scores": scores, "applicable": applicable, "expected": expected, "actual": actual,
                     "independent": independent_weighted(scores, applicable),
                     "weights_sum_to_1": abs(sum(effective_weights(included).values()) - 1) < 1e-9,
                     "passed": actual == expected == independent_weighted(scores, applicable)})
    return rows


def ordering(scores_by_category: Mapping[str, Iterable[int]]) -> dict[str, Any]:
    """Pairwise ordering rate: share of (higher-category, lower-category) score pairs in the
    right order. Ties count as half. n = number of pairs compared."""
    result: dict[str, Any] = {"means": {}}
    for category in ORDER:
        values = list(scores_by_category.get(category, []))
        result["means"][category] = mean(values) if values else None
    for upper, lower in (("strong", "partial"), ("partial", "weak"), ("strong", "weak")):
        pairs = list(itertools.product(scores_by_category.get(upper, []), scores_by_category.get(lower, [])))
        good = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs)
        result[f"{upper}>{lower}"] = {"rate": good / len(pairs) if pairs else None, "n": len(pairs)}
    return result


def repeat_spread(scores_by_case: Mapping[str, list[int]], tolerance: int) -> list[dict[str, Any]]:
    """Per case with 2+ runs: min, max, spread, population std-dev, flagged if spread > tolerance."""
    rows = []
    for case_id, scores in sorted(scores_by_case.items()):
        if len(scores) < 2:
            continue
        spread = max(scores) - min(scores)
        rows.append({"case_id": case_id, "runs": len(scores), "min": min(scores), "max": max(scores),
                     "spread": spread, "stdev": round(pstdev(scores), 2), "flagged": spread > tolerance})
    return rows


def variant_deltas(
    pairs: Iterable[tuple[str, str, str, int | None, int | None]], tolerance: int
) -> list[dict[str, Any]]:
    """pairs: (variant_id, base_id, kind, base_score, variant_score)."""
    rows = []
    for variant_id, base_id, kind, base, variant in pairs:
        delta = None if base is None or variant is None else variant - base
        rows.append({"variant_id": variant_id, "base_id": base_id, "kind": kind, "base_score": base,
                     "variant_score": variant, "delta": delta,
                     "flagged": delta is not None and abs(delta) > tolerance,
                     "fairness_pair": kind in ("name_swap", "irrelevant_details")})
    return rows


def gap_checks(rows: Iterable[tuple[str, bool, bool, int | None]]) -> dict[str, Any]:
    """rows: (case_id, has_required_gap, has_only_preferred_gaps, required_skills_score)."""
    rows = list(rows)
    required = [(cid, s) for cid, req, _, s in rows if req and s is not None]
    preferred = [(cid, s) for cid, _, pref, s in rows if pref and s is not None]
    return {
        "required_gap_below_90": {"rate": (sum(s < 90 for _, s in required) / len(required)) if required else None,
                                  "n": len(required),
                                  "violations": [cid for cid, s in required if s >= 90]},
        "preferred_only_at_least_70": {"rate": (sum(s >= 70 for _, s in preferred) / len(preferred)) if preferred else None,
                                       "n": len(preferred),
                                       "violations": [cid for cid, s in preferred if s < 70]},
    }
