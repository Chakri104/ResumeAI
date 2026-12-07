# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Live connection check: ONE small, paid request to Claude using fictional data.

Usage (from the project root, venv active):
    python scripts/test_connection.py          # dry run: validates config, no API call
    python scripts/test_connection.py --yes    # makes the single live request

Cost: roughly 40-60 input tokens and at most 32 output tokens, about $0.0004
at Claude Sonnet 5.5 prices ($2 / $10 per million tokens). The upper bound is printed
before the call.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `import helper` when run as `python scripts/test_connection.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helper import (  # noqa: E402
    LLMError,
    estimate_cost,
    llm,
    load_settings,
    usage_tracker,
    validate_settings,
)

MAX_OUTPUT_TOKENS = 32
# Fictional data only - never put a real resume in a test script.
PROMPT = (
    "Fictional candidate Alex Rivera knows Python and SQL. "
    "In one short sentence, name one of Alex's skills."
)
SYSTEM = "You are a concise assistant. Reply in one sentence."


def main() -> int:
    parser = argparse.ArgumentParser(description="Single live Claude API connection test.")
    parser.add_argument("--yes", action="store_true", help="Confirm the paid API request.")
    args = parser.parse_args()

    try:
        settings = load_settings()
    except LLMError as exc:
        print(f"[config] {exc}")
        return 1

    problems = validate_settings(settings)
    print(f"Model:        {settings.anthropic_model or 'NOT SET'}")
    print(f"API key:      {'set' if settings.anthropic_api_key else 'NOT SET'} (value never shown)")
    if problems:
        for problem in problems:
            print(f"[config] {problem}")
        return 1

    # Upper bound: generous 100-token input allowance + full output cap.
    worst_case = estimate_cost(100, MAX_OUTPUT_TOKENS, settings.pricing)
    print(f"Max cost:     ~${worst_case:.6f} (1 request, max_tokens={MAX_OUTPUT_TOKENS}, thinking off)")

    if not args.yes:
        print("\nDry run only - configuration is valid. Re-run with --yes to make the live request.")
        return 0

    try:
        reply = llm(PROMPT, system=SYSTEM, max_tokens=MAX_OUTPUT_TOKENS, settings=settings)
    except LLMError as exc:
        print(f"\n[FAILED] {type(exc).__name__}: {exc}")
        return 1

    record = usage_tracker.records[-1]
    print("\n[OK] Connected to Claude.")
    print(f"Reply:        {reply}")
    print(f"Served by:    {record.model}")
    print(f"Tokens:       {record.input_tokens} in / {record.output_tokens} out")
    print(f"Est. cost:    ${record.estimated_cost_usd:.6f}")
    print(f"Request ID:   {record.request_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
