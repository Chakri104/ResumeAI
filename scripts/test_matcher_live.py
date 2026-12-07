# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Live end-to-end analysis of the FICTIONAL sample resume and job description.

Usage (from the project root, venv active):
    python scripts/test_matcher_live.py          # dry run: validation + cost estimate, no API call
    python scripts/test_matcher_live.py --yes    # ONE complete analysis (paid)

Cost: one structured request, typically about $0.02-0.04 at Claude Sonnet 5.5 prices.
The worst case (output cap reached, plus one validation retry) is printed before the call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic  # noqa: E402

from evidence import detect_prompt_injection  # noqa: E402
from helper import (  # noqa: E402
    LLMAPIError,
    LLMError,
    LLMInvalidOutputError,
    estimate_cost,
    load_example,
    load_settings,
    usage_tracker,
    validate_settings,
)
from matcher import (  # noqa: E402
    ANALYSIS_EFFORT,
    ANALYSIS_MAX_TOKENS,
    MAX_JOB_CHARS,
    MAX_RESUME_CHARS,
    SCORE_WEIGHTS,
    InputValidationError,
    analyze_match,
    validate_document,
)
from prompts import ANALYSIS_SYSTEM_PROMPT, build_analysis_prompt  # noqa: E402
from schemas import MatchResult, ResumeAnalysis  # noqa: E402

CHARS_PER_TOKEN = 4  # rough English average; the API reports exact counts afterwards


def estimate_input_tokens(resume: str, job: str) -> int:
    """Rough upper estimate: system prompt + user message + JSON schema."""
    schema_chars = len(json.dumps(anthropic.transform_schema(ResumeAnalysis)))
    chars = len(ANALYSIS_SYSTEM_PROMPT) + len(build_analysis_prompt(resume, job)) + schema_chars
    return int(chars / CHARS_PER_TOKEN * 1.2)  # +20% safety margin


def print_result(result: MatchResult) -> None:
    analysis = result.analysis
    print("\n=== Category scores (from Claude) ===")
    for name, weight in SCORE_WEIGHTS.items():
        category = getattr(analysis.score_breakdown, name)
        shown = f"{category.score:>3}" if category.applicable else "N/A"
        print(f"  {name:<24} {shown}  (weight {weight:.0%})  {category.explanation}")
    print(f"\n=== Final weighted score (calculated in Python): {result.final_score} / 100 ===")

    print(f"\nSummary: {analysis.summary}")
    print(f"\nMatched skills ({len(analysis.matched_skills)}):")
    for m in analysis.matched_skills:
        print(f"  + {m.skill}  <- \"{m.resume_evidence}\"")
    print(f"\nMissing evidence ({len(analysis.missing_skills)}) - not shown in this resume:")
    for m in analysis.missing_skills:
        print(f"  - {m.skill} [{m.importance}]: {m.recommendation}")
    print(f"\nSuggested rewrites ({len(analysis.suggested_rewrites)}):")
    for r in analysis.suggested_rewrites:
        print(f"  before: {r.original}\n  after:  {r.improved}")
    print("\nRecommendations:")
    for i, rec in enumerate(analysis.recommendations, 1):
        print(f"  {i}. {rec}")

    print("\n=== Evidence check (Python, no extra API call) ===")
    if not result.evidence_issues:
        print("  All quotes were found in the source documents. No warnings.")
    for issue in result.evidence_issues:
        print(f"  [{issue.severity.upper()}] {issue.kind} at {issue.location}: {issue.message}")


def main() -> int:
    parser = argparse.ArgumentParser(description="One live ResumeAI analysis of the fictional samples.")
    parser.add_argument("--yes", action="store_true", help="Confirm the paid API request.")
    args = parser.parse_args()

    try:
        settings = load_settings()
    except LLMError as exc:
        print(f"[config] {exc}")
        return 1
    problems = validate_settings(settings)
    print(f"Model:          {settings.anthropic_model or 'NOT SET'}")
    print(f"API key:        {'set' if settings.anthropic_api_key else 'NOT SET'} (value never shown)")
    if problems:
        for problem in problems:
            print(f"[config] {problem}")
        return 1

    try:
        resume = validate_document(load_example("sample_resume.txt"), "resume", MAX_RESUME_CHARS)
        job = validate_document(load_example("sample_job.txt"), "job description", MAX_JOB_CHARS)
    except InputValidationError as exc:
        print(f"[input] {exc}")
        return 1
    print(f"Inputs:         fictional sample resume ({len(resume):,} chars), job ({len(job):,} chars)")
    for warning in detect_prompt_injection([("resume", resume), ("job_description", job)]):
        print(f"[warning] {warning.message}")

    input_est = estimate_input_tokens(resume, job)
    typical = estimate_cost(input_est, 2_500, settings.pricing)
    worst = 2 * estimate_cost(input_est, ANALYSIS_MAX_TOKENS, settings.pricing)
    print(f"Request:        1 structured request, max_tokens={ANALYSIS_MAX_TOKENS:,}, "
          f"thinking off, effort={ANALYSIS_EFFORT}")
    print(f"Estimated cost: ~${typical:.3f} typical (~{input_est:,} input + ~2,500 output tokens)")
    print(f"Worst case:     ~${worst:.3f} (output cap reached + 1 validation retry)")

    if not args.yes:
        print("\nDry run only - no API request was made. Re-run with --yes to run the analysis.")
        return 0

    print("\nRunning analysis...")
    try:
        result = analyze_match(resume, job, settings=settings)
    except LLMInvalidOutputError as exc:
        print(f"\n[SCHEMA] Claude's reply did not pass ResumeAnalysis validation: {exc}")
        return _report_usage(1)
    except LLMAPIError as exc:
        # A 400 here can mean the API rejected the JSON schema (e.g. "too complex").
        print(f"\n[API] {exc}")
        return _report_usage(1)
    except LLMError as exc:
        print(f"\n[FAILED] {type(exc).__name__}: {exc}")
        return _report_usage(1)

    print_result(result)
    return _report_usage(0)


def _report_usage(exit_code: int) -> int:
    summary = usage_tracker.summary()
    print("\n=== Usage (reported by the API) ===")
    print(f"  Requests:       {summary['requests']}")
    print(f"  Tokens:         {summary['input_tokens']:,} in / {summary['output_tokens']:,} out")
    print(f"  Estimated cost: ${summary['estimated_cost_usd']:.4f}")
    for record in usage_tracker.records:
        print(f"  Request ID:     {record.request_id}  (stop: {record.stop_reason})")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
