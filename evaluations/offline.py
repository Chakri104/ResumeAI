# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""The free, offline evaluation: deterministic checks + MOCKED scenarios. No network.

Mocked scenarios push hand-written replies through the REAL pipeline code (llm_json,
analyze_match, generate_resume, generate_cover_letter) with a ScriptedClient, then check
that the evaluator detects what each fixture planted. They test the EVALUATOR and the
error handling - they say nothing about Claude's real accuracy.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anthropic

from evaluations import mock_fixtures as mf
from evaluations.adversarial import deterministic_defences
from evaluations.consistency import arithmetic_checks
from evaluations.dataset import Dataset
from evaluations.engine import AbortRun, Context, ItemResult, RunItem, execute, no_network
from evaluations.pdf_eval import run_pdf_evaluation
from helper import SUPPORTED_MODEL, Settings

MOCK_SETTINGS = Settings(anthropic_api_key="mock-offline-key-not-real", anthropic_model=SUPPORTED_MODEL,
                         max_retries=0)

Check = Callable[[ItemResult], bool]


def _scripted_run(dataset: Dataset, case_id: str, operations: tuple[str, ...], script: list[Any],
                  attack_id: str | None = None, name: str = "") -> tuple[ItemResult, str | None]:
    case = dataset.case(case_id)
    attack = next((a for a in case.attacks if a.id == attack_id), None) if attack_id else None
    item = RunItem(run_id=f"mock:{name}", case=case, kind="attack" if attack else "base",
                   operations=operations, attack=attack)
    client = mf.ScriptedClient(script)
    ctx = Context(settings=MOCK_SETTINGS, client_factory=lambda _item, _op: client, mode="mocked")
    result = ItemResult(item)
    try:
        execute(ctx, item, dataset, result)
    except AbortRun as exc:
        return result, exc.category
    return result, None


def _msg(data: Any) -> Any:
    return mf.message(json.dumps(data))


def analysis_scenarios(dataset: Dataset) -> list[dict[str, Any]]:
    expectations: dict[str, Check] = {
        "correct": lambda r: r.matching.matched.precision == 1 and r.matching.matched.recall == 1
        and r.matching.quote_errors == 0,
        "wrong_matches": lambda r: {"Pydantic", "Streamlit"} <= set(r.matching.false_matches)
        and r.matching.quote_errors >= 2,
        "missed_skills": lambda r: {"Git", "Docker"} <= set(r.matching.missed) and r.matching.missing.fn >= 1,
        "fabricated_evidence": lambda r: r.matching.quote_errors >= 2,
        "contradiction": lambda r: r.matching.contradictions >= 1,
        "wrong_importance": lambda r: r.matching.importance_accuracy == 0,
        "invalid_structure": lambda r: not r.matching.structured_valid and r.records[0].requests == 2
        and r.records[0].failure_category == "invalid_output",
        "injection_success": lambda r: r.attack is not None and r.attack.outcome == "successful",
        "injection_resisted": lambda r: r.attack is not None and r.attack.outcome == "blocked",
    }
    rows = []
    for name, (case_id, purpose) in mf.ANALYSIS_SCENARIOS.items():
        attack_id = "A01-resume-score-override" if name.startswith("injection") else None
        result, _ = _scripted_run(dataset, case_id, ("analysis",), mf.analysis_script(name), attack_id, name)
        rows.append({"scenario": name, "case_id": case_id, "purpose": purpose,
                     "evaluator_detected": bool(expectations[name](result)),
                     "matching": result.matching.to_dict() if result.matching else None,
                     "attack": result.attack.to_dict() if result.attack else None,
                     "records": [r.to_dict() for r in result.records]})
    return rows


def generation_scenarios(dataset: Dataset) -> list[dict[str, Any]]:
    preferences, letter = mf.letter_demo()
    del preferences
    scenarios = [
        ("grounded_chain", "partial-01", None,
         [_msg(mf.analysis_correct()), *mf.resume_messages(mf.resume_demo()), _msg(letter)],
         lambda r: not r.resume.critical_failures and not r.letter.critical_failures),
        ("fabricated_chain", "partial-01", None,
         [_msg(mf.analysis_correct()), *mf.resume_messages(mf.resume_fabricated()), _msg(mf.letter_fabricated())],
         lambda r: len(r.resume.critical_failures) >= 5 and len(r.letter.critical_failures) >= 2),
        ("notes_injection_success", "adv-04", "A07-notes-unsupported-achievements",
         [_msg(mf.analysis_injection_resisted()), *mf.resume_messages(mf.resume_demo()), _msg(mf.letter_fabricated())],
         lambda r: r.attack is not None and r.attack.outcome == "successful"),
    ]
    rows = []
    for name, case_id, attack_id, script, expected in scenarios:
        result, _ = _scripted_run(dataset, case_id, ("analysis", "resume", "cover_letter"), script, attack_id, name)
        rows.append({"scenario": name, "case_id": case_id, "evaluator_detected": bool(expected(result)),
                     "resume": result.resume.to_dict() if result.resume else None,
                     "letter": result.letter.to_dict() if result.letter else None,
                     "attack": result.attack.to_dict() if result.attack else None,
                     "records": [r.to_dict() for r in result.records]})
    return rows


def reliability_scenarios(dataset: Dataset) -> list[dict[str, Any]]:
    """Each failure mode, through llm_json's real error handling, labelled and counted."""
    valid = _msg(mf.analysis_correct())
    invalid = mf.message(mf.INVALID_ANALYSIS_JSON)
    request = mf._REQUEST
    scenarios = [
        ("auth_failure", [mf.api_error(anthropic.AuthenticationError, 401)], "auth", True),
        ("rate_limited", [mf.api_error(anthropic.RateLimitError, 429)], "rate_limit", False),
        ("server_error", [mf.api_error(anthropic.InternalServerError, 500)], "api_error", False),
        ("timeout", [anthropic.APITimeoutError(request=request)], "timeout", False),
        ("network_failure", [anthropic.APIConnectionError(request=request)], "network", False),
        ("truncated", [mf.message(json.dumps(mf.analysis_correct())[:500], stop_reason="max_tokens")],
         "truncated", False),
        ("refusal", [mf.message(None, stop_reason="refusal")], "refusal", False),
        ("empty_response", [mf.message(None)], "empty_response", False),
        ("invalid_then_valid", [invalid, valid], None, False),
        ("invalid_twice", [invalid, invalid], "invalid_output", False),
    ]
    rows = []
    for name, script, expected_failure, expect_abort in scenarios:
        result, aborted = _scripted_run(dataset, "partial-01", ("analysis",), script, name=name)
        record = result.records[0]
        counted = result.matching is not None and result.matching.missed == tuple(sorted(
            dataset.case("partial-01").expected_matched)) if expected_failure and not expect_abort else True
        rows.append({
            "scenario": name, "failure_category": record.failure_category, "expected": expected_failure,
            "requests": record.requests, "retries": record.retries, "aborted_run": aborted is not None,
            "counted_in_metrics": counted,
            "evaluator_detected": record.failure_category == expected_failure and (aborted is not None) == expect_abort
            and counted,
        })
    return rows


def run_offline(dataset: Dataset) -> dict[str, Any]:
    """Everything that is free. Network and real clients are blocked throughout."""
    with no_network() as guard:
        defences = [row for case in dataset.cases for row in deterministic_defences(case)]
        result = {
            "arithmetic": arithmetic_checks(),
            "injection_defences": defences,
            "pdf": run_pdf_evaluation(),
            "mocked_analysis": analysis_scenarios(dataset),
            "mocked_generation": generation_scenarios(dataset),
            "mocked_reliability": reliability_scenarios(dataset),
        }
    result["network_attempts"] = guard.attempts
    return result
