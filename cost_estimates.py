# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Pre-request cost estimates shared by the app (Phase 10) and the evaluation runner.

    input tokens  ~ (system prompt + user message + JSON schema characters) / 4 x 1.6
                  (1.6 calibrated on the one live measurement: the sample analysis used
                  5,257 input tokens where chars/4 gives ~3,330 - JSON schemas tokenise densely)
    typical cost  = input estimate + a typical output size (analysis output measured live
                    on 2026-12-07: 2,455 tokens; resume and letter sizes are dry-run guesses)
    worst case    = (input estimate x 1.25 safety + max_tokens output) x (validation_retries + 1)

A tailored resume takes TWO requests (resume_generator.RESUME_PARTS). Its input estimate is
the sum over both requests (each repeats the documents plus its own schema and scope), its
max_tokens is the sum of the two caps, and costs are linear, so the same formulas apply.

Prices come from Settings.pricing. These are client-side ESTIMATES: they cannot cap what
the provider bills. Pure Python, no API access.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import cache

import anthropic

from cover_letter_generator import COVER_LETTER_EFFORT, COVER_LETTER_MAX_TOKENS
from helper import Pricing, estimate_cost
from matcher import ANALYSIS_EFFORT, ANALYSIS_MAX_TOKENS
from prompts import (
    ANALYSIS_SYSTEM_PROMPT,
    COVER_LETTER_SYSTEM_PROMPT,
    build_analysis_prompt,
    build_cover_letter_prompt,
    build_generation_prompt,
)
from resume_generator import GENERATION_EFFORT, GENERATION_MAX_TOKENS, GENERATION_REQUESTS, RESUME_PARTS
from schemas import GeneratedCoverLetter, GeneratedResume, ResumeAnalysis

CHARS_PER_TOKEN = 4
INPUT_CALIBRATION = 1.6     # measured/raw ratio on 2026-12-07 was ~1.58
WORST_CASE_INPUT_SAFETY = 1.25
VALIDATION_RETRIES = 1   # llm_json's default; the pipelines do not change it
OPERATIONS = ("analysis", "resume", "cover_letter")


@dataclass(frozen=True)
class OperationConfig:
    name: str
    system: str
    schema: type
    max_tokens: int
    effort: str
    typical_output: int
    requests: int = 1        # logical requests per operation (before validation retries)

    @property
    def version(self) -> str:
        """Identifies the prompt + request settings, so reports can be compared over time."""
        digest = hashlib.sha256(f"{self.system}|{self.max_tokens}|{self.effort}".encode()).hexdigest()
        return f"{self.name}-{digest[:10]}"


CONFIGS: dict[str, OperationConfig] = {
    "analysis": OperationConfig("analysis", ANALYSIS_SYSTEM_PROMPT, ResumeAnalysis,
                                ANALYSIS_MAX_TOKENS, ANALYSIS_EFFORT, 2_500),
    "resume": OperationConfig("resume", "\n".join(part.system for part in RESUME_PARTS), GeneratedResume,
                              GENERATION_MAX_TOKENS, GENERATION_EFFORT,
                              sum(part.typical_output for part in RESUME_PARTS), GENERATION_REQUESTS),
    "cover_letter": OperationConfig("cover_letter", COVER_LETTER_SYSTEM_PROMPT, GeneratedCoverLetter,
                                    COVER_LETTER_MAX_TOKENS, COVER_LETTER_EFFORT, 1_500),
}
# Size stand-in for the analysis context when no analysis exists yet (dry runs).
ANALYSIS_CONTEXT_PROXY_CHARS = 3_000


@cache
def _schema_chars(schema: type) -> int:
    return len(json.dumps(anthropic.transform_schema(schema)))


def estimate_input_tokens(operation: str, resume: str, job: str, *, context: str | None = None,
                          tailored: str | None = None, notes: str | None = None) -> int:
    config = CONFIGS[operation]
    context = context if context is not None else "x" * ANALYSIS_CONTEXT_PROXY_CHARS
    if operation == "analysis":
        prompt = build_analysis_prompt(resume, job)
    elif operation == "resume":
        prompt = build_generation_prompt(resume, job, context, "ats", "british")
    else:
        prompt = build_cover_letter_prompt(resume, job, context, tailored or resume, "professional",
                                           "british", None, notes)
    if operation == "resume":
        chars = sum(len(part.system) + len(prompt) + _schema_chars(part.schema) for part in RESUME_PARTS)
    else:
        chars = len(config.system) + len(prompt) + _schema_chars(config.schema)
    return math.ceil(chars / CHARS_PER_TOKEN * INPUT_CALIBRATION)


def estimate_part_input_tokens(part_name: str, resume: str, job: str, *, context: str | None = None) -> int:
    """Input estimate for ONE of the two resume requests (used for the check between them)."""
    part = next(p for p in RESUME_PARTS if p.name == part_name)
    context = context if context is not None else "x" * ANALYSIS_CONTEXT_PROXY_CHARS
    prompt = build_generation_prompt(resume, job, context, "ats", "british")
    chars = len(part.system) + len(prompt) + _schema_chars(part.schema)
    return math.ceil(chars / CHARS_PER_TOKEN * INPUT_CALIBRATION)


def part_worst_usd(part_name: str, input_tokens: int, pricing: Pricing) -> float:
    """Worst case of one resume request: input x 1.25 + its max_tokens, with one retry."""
    part = next(p for p in RESUME_PARTS if p.name == part_name)
    return (VALIDATION_RETRIES + 1) * estimate_cost(
        math.ceil(input_tokens * WORST_CASE_INPUT_SAFETY), part.max_tokens, pricing)


@dataclass(frozen=True)
class Estimate:
    operation: str
    input_tokens: int
    typical_usd: float
    worst_usd: float


def estimate(operation: str, input_tokens: int, pricing: Pricing) -> Estimate:
    config = CONFIGS[operation]
    return Estimate(
        operation=operation, input_tokens=input_tokens,
        typical_usd=estimate_cost(input_tokens, config.typical_output, pricing),
        worst_usd=(VALIDATION_RETRIES + 1) * estimate_cost(
            math.ceil(input_tokens * WORST_CASE_INPUT_SAFETY), config.max_tokens, pricing),
    )
