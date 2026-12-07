# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 3 tests for schemas.py.

Fictional data and mocked API responses only - no network, no API credits.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import anthropic
import pytest
from pydantic import ValidationError

from helper import EXAMPLES_DIR, LLMInvalidOutputError, Settings, UsageTracker, llm_json
from matcher import SCORE_WEIGHTS
from schemas import (
    CategoryScore,
    MatchResult,
    MissingSkill,
    ResumeAnalysis,
    ResumeRewrite,
    ScoreBreakdown,
    SkillMatch,
)
from tests.test_helper import FAKE_KEY, MODEL, fake_client, make_message

SAMPLE_PATH = EXAMPLES_DIR / "sample_analysis.json"


@pytest.fixture
def sample() -> dict[str, Any]:
    """A fresh, mutable copy of the fictional example analysis."""
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def category(score: int = 70) -> dict[str, Any]:
    return {"applicable": True, "score": score, "explanation": "Fictional explanation.",
            "evidence": ["Fictional line."]}


# --- The example file ---------------------------------------------------------
def test_sample_analysis_file_is_valid(sample: dict[str, Any]) -> None:
    analysis = ResumeAnalysis.model_validate(sample)
    assert len(analysis.matched_skills) == 6
    assert {m.importance for m in analysis.missing_skills} == {"preferred"}


def test_sample_final_score_is_weighted_in_python(sample: dict[str, Any]) -> None:
    result = MatchResult(analysis=ResumeAnalysis.model_validate(sample))
    # 92*0.50 + 80*0.25 + 45*0.15 + 65*0.10 = 79.25 -> 79
    assert result.final_score == 79


# --- CategoryScore: boundaries and malformed values -----------------------------
@pytest.mark.parametrize("score", [0, 1, 50, 99, 100])
def test_scores_inside_range_are_accepted(score: int) -> None:
    assert CategoryScore.model_validate(category(score)).score == score


@pytest.mark.parametrize("score", [-1, 101, 1000])
def test_scores_outside_range_are_rejected(score: int) -> None:
    with pytest.raises(ValidationError, match="score"):
        CategoryScore.model_validate(category(score))


@pytest.mark.parametrize("bad", ["80", 80.0, 80.5, True, None, [80]])
def test_malformed_scores_are_not_coerced(bad: Any) -> None:
    data = category()
    data["score"] = bad
    with pytest.raises(ValidationError):
        CategoryScore.model_validate(data)


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_explanation_is_rejected(text: str) -> None:
    data = category()
    data["explanation"] = text
    with pytest.raises(ValidationError, match="explanation"):
        CategoryScore.model_validate(data)


def test_whitespace_is_trimmed() -> None:
    data = category()
    data["explanation"] = "  Trimmed.  "
    assert CategoryScore.model_validate(data).explanation == "Trimmed."


def test_empty_evidence_list_is_allowed_but_blank_items_are_not() -> None:
    data = category(0)
    data["evidence"] = []
    assert CategoryScore.model_validate(data).evidence == []
    data["evidence"] = ["Real line", " "]
    with pytest.raises(ValidationError, match="evidence"):
        CategoryScore.model_validate(data)


# --- Missing and unexpected fields --------------------------------------------
@pytest.mark.parametrize(
    "field",
    ["summary", "score_breakdown", "matched_skills", "missing_skills",
     "suggested_rewrites", "recommendations"],
)
def test_every_top_level_field_is_required(sample: dict[str, Any], field: str) -> None:
    del sample[field]
    with pytest.raises(ValidationError, match=field):
        ResumeAnalysis.model_validate(sample)


def test_unexpected_fields_are_rejected(sample: dict[str, Any]) -> None:
    sample["confidence"] = 0.9
    with pytest.raises(ValidationError, match="confidence"):
        ResumeAnalysis.model_validate(sample)


def test_unexpected_nested_field_is_rejected(sample: dict[str, Any]) -> None:
    sample["matched_skills"][0]["years"] = 3
    with pytest.raises(ValidationError, match="years"):
        ResumeAnalysis.model_validate(sample)


# --- Nested models --------------------------------------------------------------
def test_nested_error_reports_its_location(sample: dict[str, Any]) -> None:
    sample["score_breakdown"]["domain_knowledge"]["score"] = 150
    with pytest.raises(ValidationError) as info:
        ResumeAnalysis.model_validate(sample)
    assert info.value.errors()[0]["loc"] == ("score_breakdown", "domain_knowledge", "score")


def test_missing_breakdown_category_is_rejected(sample: dict[str, Any]) -> None:
    del sample["score_breakdown"]["tools_and_technologies"]
    with pytest.raises(ValidationError, match="tools_and_technologies"):
        ResumeAnalysis.model_validate(sample)


def test_nested_objects_become_model_instances(sample: dict[str, Any]) -> None:
    analysis = ResumeAnalysis.model_validate(sample)
    assert isinstance(analysis.score_breakdown, ScoreBreakdown)
    assert isinstance(analysis.score_breakdown.required_skills, CategoryScore)
    assert isinstance(analysis.matched_skills[0], SkillMatch)
    assert isinstance(analysis.missing_skills[0], MissingSkill)
    assert isinstance(analysis.suggested_rewrites[0], ResumeRewrite)


def test_breakdown_categories_match_score_weights() -> None:
    assert set(ScoreBreakdown.model_fields) == set(SCORE_WEIGHTS)


# --- Empty lists ------------------------------------------------------------------
def test_all_lists_may_be_empty(sample: dict[str, Any]) -> None:
    for field in ("matched_skills", "missing_skills", "suggested_rewrites", "recommendations"):
        sample[field] = []
    analysis = ResumeAnalysis.model_validate(sample)
    assert analysis.matched_skills == [] and analysis.missing_skills == []


def test_list_given_as_null_is_rejected(sample: dict[str, Any]) -> None:
    sample["missing_skills"] = None
    with pytest.raises(ValidationError, match="missing_skills"):
        ResumeAnalysis.model_validate(sample)


# --- Specific model rules -----------------------------------------------------
@pytest.mark.parametrize("importance", ["Required", "nice-to-have", "", None])
def test_missing_skill_importance_must_be_required_or_preferred(importance: Any) -> None:
    with pytest.raises(ValidationError, match="importance"):
        MissingSkill.model_validate({
            "skill": "Kubernetes", "job_requirement": "Kubernetes experience.",
            "importance": importance, "explanation": "Not in resume.", "recommendation": "Learn it.",
        })


def test_rewrite_must_change_the_bullet() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        ResumeRewrite.model_validate({
            "original": "Built a Flask API.", "improved": "built a flask api.",
            "explanation": "No change.",
        })


def test_models_are_immutable(sample: dict[str, Any]) -> None:
    analysis = ResumeAnalysis.model_validate(sample)
    with pytest.raises(ValidationError):
        analysis.summary = "changed"  # type: ignore[misc]


# --- MatchResult: score computed in Python, never accepted from input -----------
def test_match_result_rejects_supplied_final_score(sample: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="final_score"):
        MatchResult.model_validate({"analysis": sample, "final_score": 100})


def test_final_score_follows_category_scores(sample: dict[str, Any]) -> None:
    for name in SCORE_WEIGHTS:
        sample["score_breakdown"][name]["score"] = 100
    assert MatchResult(analysis=ResumeAnalysis.model_validate(sample)).final_score == 100


# --- JSON serialisation -------------------------------------------------------------
def test_json_round_trip(sample: dict[str, Any]) -> None:
    analysis = ResumeAnalysis.model_validate(sample)
    assert ResumeAnalysis.model_validate_json(analysis.model_dump_json()) == analysis
    assert analysis.model_dump() == sample  # dump gives back plain dicts/lists


def test_match_result_dump_includes_final_score(sample: dict[str, Any]) -> None:
    dumped = MatchResult(analysis=ResumeAnalysis.model_validate(sample)).model_dump()
    assert dumped["final_score"] == 79
    assert dumped["analysis"]["summary"] == sample["summary"]


def test_malformed_json_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ResumeAnalysis.model_validate_json('{"summary": "cut off')


# --- Compatibility with native structured outputs ------------------------------------
def _walk_objects(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            found.append(node)
        for value in node.values():
            found.extend(_walk_objects(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_walk_objects(value))
    return found


def test_transformed_schema_meets_api_requirements() -> None:
    schema = anthropic.transform_schema(ResumeAnalysis)
    objects = _walk_objects(schema)
    assert len(objects) == 6  # ResumeAnalysis + 5 nested models
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])  # zero optional params
    text = json.dumps(schema)
    for unsupported in ('"minimum"', '"maximum"', '"minLength"', '"maxLength"', '"oneOf"'):
        assert unsupported not in text
    # Removed constraints survive as hints in descriptions.
    assert "{maximum: 100, minimum: 0}" in text


# --- Compatibility with the Phase 2 llm_json() helper (mocked) -------------------------
@pytest.fixture
def settings() -> Settings:
    return Settings(anthropic_api_key=FAKE_KEY, anthropic_model=MODEL, max_tokens=4096)


def test_llm_json_returns_resume_analysis(settings: Settings, sample: dict[str, Any]) -> None:
    client = fake_client(make_message(json.dumps(sample)))
    analysis = llm_json("Analyse (fictional)", ResumeAnalysis, settings=settings,
                        client=client, tracker=UsageTracker())
    assert isinstance(analysis, ResumeAnalysis)
    assert MatchResult(analysis=analysis).final_score == 79
    sent = client.messages.create.call_args.kwargs["output_config"]["format"]["schema"]
    assert sent == anthropic.transform_schema(ResumeAnalysis)


def test_llm_json_rejects_out_of_range_score(settings: Settings, sample: dict[str, Any]) -> None:
    # The API cannot enforce 0-100 (unsupported constraint), so Pydantic must.
    bad = copy.deepcopy(sample)
    bad["score_breakdown"]["required_skills"]["score"] = 150
    client = fake_client(make_message(json.dumps(bad)), make_message(json.dumps(bad)))
    with pytest.raises(LLMInvalidOutputError, match="ResumeAnalysis"):
        llm_json("Analyse", ResumeAnalysis, settings=settings, client=client, tracker=UsageTracker())


def test_llm_json_recovers_when_retry_is_valid(settings: Settings, sample: dict[str, Any]) -> None:
    bad = copy.deepcopy(sample)
    bad["summary"] = ""
    client = fake_client(make_message(json.dumps(bad)), make_message(json.dumps(sample)))
    result = llm_json("Analyse", ResumeAnalysis, settings=settings, client=client,
                      tracker=UsageTracker())
    assert result.summary.startswith("Alex Rivera")
    assert client.messages.create.call_count == 2
