# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Live tailored-resume generation for the FICTIONAL sample documents (Phase 7).

Usage (from the project root, venv active):
    python scripts/test_resume_generation_live.py         # dry run: checks + cost estimate, free
    python scripts/test_resume_generation_live.py --yes   # ONE generation = 2 sequential requests (paid)

To keep the cost to one generation (two requests: profile, then history), step 1 of the chain uses the hand-written
examples/sample_analysis.json instead of a live analysis. Only fictional documents are sent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic  # noqa: E402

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
from resume_formatter import build_sections, section_headings, to_plain_text  # noqa: E402
from resume_generator import (  # noqa: E402
    GENERATION_EFFORT,
    GENERATION_MAX_TOKENS,
    GENERATION_REQUESTS,
    RESUME_PARTS,
    build_prompt,
    generate_resume,
    validate_generation_inputs,
)
from resume_validator import count_levels  # noqa: E402
from schemas import GenerationPreferences, ResumeAnalysis  # noqa: E402

CHARS_PER_TOKEN = 4
TYPICAL_OUTPUT_TOKENS = 4_000


def part_input_tokens(part, prompt: str) -> int:  # type: ignore[no-untyped-def]
    """One request's input: its scoped system prompt + the shared user message + its schema."""
    schema_chars = len(json.dumps(anthropic.transform_schema(part.schema)))
    return int((len(part.system) + len(prompt) + schema_chars) / CHARS_PER_TOKEN * 1.2)


def main() -> int:
    parser = argparse.ArgumentParser(description="One live tailored-resume generation (fictional samples).")
    parser.add_argument("--yes", action="store_true", help="Confirm the paid API request.")
    parser.add_argument("--english", choices=["british", "american"], default="british")
    parser.add_argument("--style", choices=["ats", "modern", "graduate"], default="ats")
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
    try:
        resume, job, analysis = validate_generation_inputs(
            load_example("sample_resume.txt"), load_example("sample_job.txt"), analysis
        )
    except InputValidationError as exc:
        print(f"[input] {exc}")
        return 1
    preferences = GenerationPreferences(style=args.style, english=args.english)
    prompt = build_prompt(resume, job, analysis, preferences)
    part_inputs = {part.name: part_input_tokens(part, prompt) for part in RESUME_PARTS}
    input_est = sum(part_inputs.values())
    typical = estimate_cost(input_est, TYPICAL_OUTPUT_TOKENS, settings.pricing)
    # Each request sends the same documents with its own scope and schema; worst case per request =
    # its output cap reached + 1 validation retry. Request 2 is only sent if request 1 succeeded.
    worst = sum(2 * estimate_cost(part_inputs[part.name], part.max_tokens, settings.pricing) for part in RESUME_PARTS)
    print(f"Inputs:         fictional sample resume ({len(resume):,} chars), job ({len(job):,} chars), "
          "hand-written sample analysis as step-1 context")
    print(f"Preferences:    style={args.style}, english={args.english}")
    caps = ", ".join(f"{p.name} max_tokens={p.max_tokens:,}" for p in RESUME_PARTS)
    print(f"Requests:       {GENERATION_REQUESTS} sequential structured requests ({caps}; "
          f"total cap {GENERATION_MAX_TOKENS:,}), thinking off, effort={GENERATION_EFFORT}")
    print(f"Estimated cost: ~${typical:.3f} typical (~{input_est:,} input + ~{TYPICAL_OUTPUT_TOKENS:,} output tokens)")
    print(f"Worst case:     ~${worst:.3f} (every output cap reached + 1 validation retry per request)")

    if not args.yes:
        print("\nDry run only - no API request was made. Re-run with --yes to generate.")
        return 0

    tracker = UsageTracker()  # private tracker: reports this run only
    print("\nGenerating...")
    try:
        result = generate_resume(resume, job, analysis, preferences, settings=settings, tracker=tracker)
    except LLMError as exc:
        print(f"\n[FAILED] {type(exc).__name__}: {exc}")
        return _report_usage(tracker, 1)

    generated = result.resume
    sections = build_sections(generated)
    print("\n=== Generated sections ===")
    for key, body in sections.items():
        if body:
            print(f"  {key:<15} {len(body.splitlines()):>3} line(s)")
    print("\n=== Fact checks (Python, no extra API call) ===")
    print("  " + ", ".join(f"{level}: {count}" for level, count in count_levels(result.fact_checks).items()))
    for check in result.needs_attention:
        print(f"  [{check.level.upper()}] {check.location}: {check.claim} -> {check.message}")
    if generated.warnings:
        print("\n=== Generator warnings ===")
        for warning in generated.warnings:
            print(f"  - {warning}")
    print("\n=== Plain-text resume (review before use) ===\n")
    print(to_plain_text(sections, section_headings(generated, args.style), args.style))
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
