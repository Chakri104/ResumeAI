# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Live cover letter generation for the FICTIONAL sample documents (Phase 8).

Usage (from the project root, venv active):
    python scripts/test_cover_letter_live.py         # dry run: checks + cost estimate, free
    python scripts/test_cover_letter_live.py --yes   # ONE cover letter request (paid)

To keep the cost to a single request, the earlier steps of the chain use hand-written
fixtures: examples/sample_analysis.json (analysis) and examples/sample_generated_resume.json
(standing in for the approved tailored resume). Only fictional documents are sent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic  # noqa: E402

from cover_letter_generator import (  # noqa: E402
    COVER_LETTER_EFFORT,
    COVER_LETTER_MAX_TOKENS,
    build_prompt,
    generate_cover_letter,
    validate_cover_letter_inputs,
)
from helper import (  # noqa: E402
    EXAMPLES_DIR,
    LLMError,
    UsageTracker,
    estimate_cost,
    load_example,
    load_settings,
    validate_settings,
)
from matcher import InputValidationError  # noqa: E402
from prompts import COVER_LETTER_SYSTEM_PROMPT  # noqa: E402
from resume_formatter import cover_letter_parts, letter_plain_text, letter_word_count  # noqa: E402
from resume_validator import count_levels  # noqa: E402
from schemas import CoverLetterPreferences, GeneratedCoverLetter, ResumeAnalysis  # noqa: E402
from ui_service import load_demo_generation, tailored_resume_text  # noqa: E402

CHARS_PER_TOKEN = 4
TYPICAL_OUTPUT_TOKENS = 1_500
FICTIONAL_NOTES = (
    "I enjoy building tools that other developers rely on, and I want to move from classic "
    "machine learning projects into practical AI features."
)


def estimate_input_tokens(prompt: str) -> int:
    schema_chars = len(json.dumps(anthropic.transform_schema(GeneratedCoverLetter)))
    return int((len(COVER_LETTER_SYSTEM_PROMPT) + len(prompt) + schema_chars) / CHARS_PER_TOKEN * 1.2)


def main() -> int:
    parser = argparse.ArgumentParser(description="One live cover letter generation (fictional samples).")
    parser.add_argument("--yes", action="store_true", help="Confirm the paid API request.")
    parser.add_argument("--tone", choices=["professional", "concise", "enthusiastic"], default="professional")
    parser.add_argument("--english", choices=["british", "american"], default="british")
    parser.add_argument("--no-notes", action="store_true", help="Send no candidate notes.")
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

    analysis = ResumeAnalysis.model_validate_json((EXAMPLES_DIR / "sample_analysis.json").read_text())
    tailored_run = load_demo_generation()
    tailored = tailored_resume_text(tailored_run, tailored_run.sections, "ats")
    preferences = CoverLetterPreferences(
        tone=args.tone, english=args.english, user_context=None if args.no_notes else FICTIONAL_NOTES
    )
    try:
        resume, job, analysis, tailored, preferences = validate_cover_letter_inputs(
            load_example("sample_resume.txt"), load_example("sample_job.txt"), analysis, tailored, preferences
        )
    except InputValidationError as exc:
        print(f"[input] {exc}")
        return 1
    input_est = estimate_input_tokens(build_prompt(resume, job, analysis, tailored, preferences))
    typical = estimate_cost(input_est, TYPICAL_OUTPUT_TOKENS, settings.pricing)
    worst = 2 * estimate_cost(input_est, COVER_LETTER_MAX_TOKENS, settings.pricing)
    print("Inputs:         fictional sample resume, job, hand-written analysis and tailored resume, "
          f"{'no notes' if args.no_notes else 'fictional candidate notes'}")
    print(f"Preferences:    tone={args.tone}, english={args.english}")
    print(f"Request:        1 structured request, max_tokens={COVER_LETTER_MAX_TOKENS:,}, thinking off, "
          f"effort={COVER_LETTER_EFFORT}")
    print(f"Estimated cost: ~${typical:.3f} typical (~{input_est:,} input + ~{TYPICAL_OUTPUT_TOKENS:,} output tokens)")
    print(f"Worst case:     ~${worst:.3f} (output cap reached + 1 validation retry)")

    if not args.yes:
        print("\nDry run only - no API request was made. Re-run with --yes to generate.")
        return 0

    tracker = UsageTracker()  # private tracker: reports this run only
    print("\nGenerating...")
    try:
        result = generate_cover_letter(resume, job, analysis, tailored, preferences,
                                       settings=settings, tracker=tracker)
    except LLMError as exc:
        print(f"\n[FAILED] {type(exc).__name__}: {exc}")
        return _report_usage(tracker, 1)

    parts = cover_letter_parts(result.letter)
    print(f"\n=== Letter: {letter_word_count(parts)} words in the body ===")
    print("\n=== Fact checks (Python, no extra API call; no flags does not mean verified) ===")
    print("  " + ", ".join(f"{level}: {count}" for level, count in count_levels(result.fact_checks).items()))
    for check in result.needs_attention:
        print(f"  [{check.level.upper()}] {check.location}: {check.claim} -> {check.message}")
    if result.letter.warnings:
        print("\n=== Generator warnings ===")
        for warning in result.letter.warnings:
            print(f"  - {warning}")
    print("\n=== Plain-text letter (review before use) ===\n")
    print(letter_plain_text(parts))
    return _report_usage(tracker, 0)


def _report_usage(tracker: UsageTracker, exit_code: int) -> int:
    summary = tracker.summary()
    print("=== Usage (reported by the API) ===")
    print(f"  Requests:       {summary['requests']}")
    print(f"  Tokens:         {summary['input_tokens']:,} in / {summary['output_tokens']:,} out")
    print(f"  Estimated cost: ${summary['estimated_cost_usd']:.4f}")
    for record in tracker.records:
        print(f"  Request ID:     {record.request_id}  (stop: {record.stop_reason})")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
