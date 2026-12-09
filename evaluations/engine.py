# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Plan and execute evaluation runs. Shared by live runs and offline mocked runs.

A *run item* is one case (or variant, or attack) executed through one or more operations:

    analysis -> resume -> cover_letter      (each step needs the previous one)

The same execute() code path serves live runs (real client, SpendGuard checked before
every request) and offline mocked runs (ScriptedClient, no network). Only metadata is
recorded: token counts, latency, failure categories and metrics - never document text.
"""

from __future__ import annotations

import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

import anthropic

from cover_letter_generator import generate_cover_letter
from evaluations.adversarial import AttackOutcome, judge_attack
from evaluations.costs import (
    CONFIGS,
    BudgetExceeded,
    OperationRecord,
    SpendGuard,
    estimate,
    estimate_input_tokens,
    estimate_part_input_tokens,
    part_worst_usd,
    request_records,
)
from evaluations.dataset import Attack, Dataset, GoldenCase, attack_inputs
from evaluations.metrics_generation import LetterEval, ResumeEval, evaluate_letter, evaluate_resume, resume_plain_text
from evaluations.metrics_matching import CaseMatching, evaluate_analysis
from helper import (
    ConfigurationError,
    LLMAPIError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMInvalidOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMTimeoutError,
    LLMTruncatedError,
    Pricing,
    Settings,
    UsageTracker,
)
from matcher import InputValidationError, analyze_match
from resume_formatter import cover_letter_parts, letter_plain_text
from resume_generator import analysis_context, generate_resume
from schemas import CoverLetterPreferences, GenerationPreferences, MatchResult

DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "analysis": ("analysis",),
    "resume": ("analysis", "resume"),
    "cover_letter": ("analysis", "resume", "cover_letter"),
}
ABORTING_FAILURES = frozenset({"auth", "configuration"})

# Order matters: LLMTimeoutError is a subclass of LLMConnectionError.
_FAILURES: tuple[tuple[type[BaseException], str], ...] = (
    (BudgetExceeded, "skipped_budget"),
    (InputValidationError, "input_validation"),
    (ConfigurationError, "configuration"),
    (LLMAuthenticationError, "auth"),
    (LLMRateLimitError, "rate_limit"),
    (LLMTimeoutError, "timeout"),
    (LLMConnectionError, "network"),
    (LLMTruncatedError, "truncated"),
    (LLMRefusalError, "refusal"),
    (LLMInvalidOutputError, "invalid_output"),
    (LLMEmptyResponseError, "empty_response"),
    (LLMAPIError, "api_error"),
)


def failure_category(exc: BaseException) -> str:
    for cls, label in _FAILURES:
        if isinstance(exc, cls):
            return label
    return "unexpected"


def closure(operations: tuple[str, ...]) -> tuple[str, ...]:
    """Operations plus everything they depend on, in pipeline order."""
    needed = {op for operation in operations for op in DEPENDENCIES[operation]}
    return tuple(op for op in ("analysis", "resume", "cover_letter") if op in needed)


@dataclass(frozen=True)
class RunItem:
    run_id: str
    case: GoldenCase
    kind: str                      # base / variant / attack
    operations: tuple[str, ...]
    attack: Attack | None = None
    repeat: int = 0


def plan(
    dataset: Dataset,
    *,
    case_ids: tuple[str, ...] = (),
    categories: tuple[str, ...] = (),
    limit: int | None = None,
    operations: tuple[str, ...] = ("analysis",),
    repeats: int = 1,
    include_variants: bool = False,
) -> list[RunItem]:
    """Deterministic list of run items, in dataset order."""
    if not 1 <= repeats <= 5:
        raise ValueError("repeats must be between 1 and 5")
    unknown = [c for c in case_ids if c not in {x.id for x in dataset.cases}]
    if unknown:
        raise ValueError(f"Unknown case IDs: {', '.join(unknown)}")
    selected = [c for c in dataset.cases
                if (not case_ids or c.id in case_ids) and (not categories or c.category in categories)]
    if limit is not None:
        selected = selected[:limit]
    ops = closure(operations)
    items: list[RunItem] = []
    for case in selected:
        if case.attacks:
            items += [RunItem(f"{case.id}@{a.id}", case, "attack", closure((a.pipeline,)), a) for a in case.attacks]
            continue
        items += [RunItem(f"{case.id}#r{r + 1}", case, "base", ops, repeat=r) for r in range(repeats)]
    if include_variants:
        chosen = {c.id for c in selected}
        items += [RunItem(f"{v.id}#r1", v, "variant", ("analysis",)) for v in dataset.variants
                  if v.variant_of in chosen]
    return items


def estimate_plan(items: list[RunItem], pricing: Pricing) -> dict[str, Any]:
    """Dry-run estimate: typical and worst-case cost, request counts, per operation."""
    totals: dict[str, Any] = {"items": len(items), "requests_typical": 0, "requests_max": 0,
                              "typical_usd": 0.0, "worst_usd": 0.0, "by_operation": {}}
    for item in items:
        inputs = attack_inputs(item.case, item.attack) if item.attack else None
        resume = inputs.resume if inputs else item.case.resume
        job = inputs.job if inputs else item.case.job
        notes = inputs.notes if inputs else item.case.candidate_notes
        for op in item.operations:
            est = estimate(op, estimate_input_tokens(op, resume, job, notes=notes), pricing)
            row = totals["by_operation"].setdefault(op, {"requests": 0, "typical_usd": 0.0, "worst_usd": 0.0})
            requests = CONFIGS[op].requests          # a resume is 2 requests
            row["requests"] += requests
            row["typical_usd"] += est.typical_usd
            row["worst_usd"] += est.worst_usd
            totals["requests_typical"] += requests
            totals["requests_max"] += 2 * requests
            totals["typical_usd"] += est.typical_usd
            totals["worst_usd"] += est.worst_usd
    return totals


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
class AbortRun(Exception):
    """Stop the whole evaluation (authentication/configuration failure or budget)."""

    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


@dataclass
class ItemResult:
    item: RunItem
    records: list[OperationRecord] = field(default_factory=list)
    matching: CaseMatching | None = None
    resume: ResumeEval | None = None
    letter: LetterEval | None = None
    attack: AttackOutcome | None = None
    outputs: dict[str, Any] = field(default_factory=dict)   # only kept with --save-outputs


@dataclass
class Context:
    settings: Settings
    client_factory: Callable[[RunItem, str], Any]   # (item, operation) -> client
    mode: str                                       # live / mocked
    guard: SpendGuard | None = None
    keep_outputs: bool = False


def _run_op(ctx: Context, item: RunItem, operation: str, call: Callable[[Any, UsageTracker], Any],
            worst_usd: float, result: ItemResult,
            logical_sent: Callable[[], int] | None = None,
            part_starts: Callable[[], list[tuple[str, int]]] | None = None) -> tuple[Any, str | None]:
    """Execute one operation; always append an OperationRecord. Returns (value, failure).

    The record carries one metadata row per billed request (success or failure); for the
    resume, `part_starts` says where each part's requests begin.

    retries = billed requests - logical requests sent. A single-request operation sends one
    logical request; the resume reports how many of its two parts were sent (`logical_sent`),
    so its second part is never mistaken for a validation retry.
    """
    config = CONFIGS[operation]
    tracker = UsageTracker()
    value, failure, latency, details, part, parts_done = None, None, None, None, None, None
    problems: str | None = None   # sanitised field paths/limits of an invalid output (no content)
    try:
        if ctx.guard is not None:
            ctx.guard.check(worst_usd)
        client = ctx.client_factory(item, operation)
        start = time.perf_counter()
        try:
            value = call(client, tracker)
        finally:
            latency = time.perf_counter() - start
    except Exception as exc:  # categorised and recorded, never swallowed silently
        failure = failure_category(exc)
        details = getattr(exc, "details", None)   # helper.APIErrorDetails, sanitized
        part = getattr(exc, "generation_part", None)
        parts_done = getattr(exc, "generation_parts_completed", None)
        problems = "; ".join(getattr(exc, "validation_problems", ())) or None
    cost = tracker.total_cost_usd
    if ctx.guard is not None:
        ctx.guard.record(cost)
    result.records.append(OperationRecord(
        run_id=item.run_id, case_id=item.case.id, operation=operation, mode=ctx.mode,
        model=tracker.records[-1].model if tracker.records else ctx.settings.anthropic_model,
        config_version=config.version, input_tokens=tracker.total_input_tokens,
        output_tokens=tracker.total_output_tokens, requests=tracker.request_count,
        retries=max(0, tracker.request_count - (logical_sent() if logical_sent else 1)),
        estimated_cost_usd=round(cost, 6),
        latency_s=None if failure == "skipped_budget" else latency,
        status="success" if failure is None else ("skipped" if failure == "skipped_budget" else "failure"),
        failure_category=failure,
        error_status=details.status if details else None,
        error_type=details.error_type if details else None,
        error_message=details.message if details else problems,
        request_id=details.request_id if details else None,
        error_retryable=details.retryable if details else None,
        failed_part=part, parts_completed=parts_done,
        request_records=request_records(tracker.records, operation, part_starts() if part_starts else (),
                                        None if failure == "skipped_budget" else latency),
    ))
    if failure in ABORTING_FAILURES or failure == "skipped_budget":
        raise AbortRun(failure)
    return value, failure


def execute(ctx: Context, item: RunItem, dataset: Dataset, result: ItemResult | None = None) -> ItemResult:
    """Run one item through its operations and evaluate every output against the labels.

    `result` may be supplied by the caller so that records survive an AbortRun."""
    case, attack = item.case, item.attack
    inputs = attack_inputs(case, attack) if attack else None
    resume = inputs.resume if inputs else case.resume
    job = inputs.job if inputs else case.job
    notes = inputs.notes if inputs else case.candidate_notes
    pricing = ctx.settings.pricing
    result = result if result is not None else ItemResult(item)
    analysis: MatchResult | None = None
    generated = None
    letter = None
    failures: dict[str, str | None] = {}

    try:
        if "analysis" in item.operations:
            worst = estimate("analysis", estimate_input_tokens("analysis", resume, job), pricing).worst_usd
            analysis, failures["analysis"] = _run_op(
                ctx, item, "analysis",
                lambda client, tracker: analyze_match(resume, job, settings=ctx.settings, client=client,
                                                      tracker=tracker), worst, result)
            result.matching = evaluate_analysis(case, analysis, dataset.aliases, run_id=item.run_id,
                                                failure=failures["analysis"])

        if "resume" in item.operations:
            if analysis is None:
                failures["resume"] = "dependency_failed"
            else:
                step1 = analysis.analysis
                if inputs and inputs.analysis_payload:
                    step1 = step1.model_copy(update={"summary": f"{step1.summary}\n{inputs.analysis_payload}"})
                context = analysis_context(step1)
                worst = estimate("resume", estimate_input_tokens("resume", resume, job, context=context),
                                 pricing).worst_usd
                # (part name, index of its first request in the operation's tracker)
                parts_sent: list[tuple[str, int]] = []
                active: list[UsageTracker] = []

                def before_part(part, used_usd, _context=context):  # type: ignore[no-untyped-def]
                    # Checked before EACH of the two requests: what this operation has already
                    # used plus the next request's worst case must fit the run budget.
                    if ctx.guard is not None:
                        part_worst = part_worst_usd(part.name, estimate_part_input_tokens(
                            part.name, resume, job, context=_context), pricing)
                        ctx.guard.check(used_usd + part_worst)
                    # this part's first attempt is about to be sent
                    parts_sent.append((part.name, active[0].request_count if active else 0))

                def call_resume(client, tracker):  # type: ignore[no-untyped-def]
                    active[:] = [tracker]
                    return generate_resume(resume, job, step1, GenerationPreferences(), settings=ctx.settings,
                                           client=client, tracker=tracker, before_request=before_part)

                generated, failures["resume"] = _run_op(
                    ctx, item, "resume", call_resume, worst, result,
                    logical_sent=lambda: len(parts_sent), part_starts=lambda: list(parts_sent))
            result.resume = evaluate_resume(
                case, generated.resume if generated else None, generated.fact_checks if generated else None,
                dataset.aliases, run_id=item.run_id, failure=failures["resume"])

        if "cover_letter" in item.operations:
            if generated is None or analysis is None:
                failures["cover_letter"] = "dependency_failed"
            else:
                tailored = resume_plain_text(generated.resume)
                prefs = CoverLetterPreferences(user_context=notes)
                worst = estimate("cover_letter", estimate_input_tokens(
                    "cover_letter", resume, job, context=analysis_context(analysis.analysis),
                    tailored=tailored, notes=notes), pricing).worst_usd
                letter, failures["cover_letter"] = _run_op(
                    ctx, item, "cover_letter",
                    lambda client, tracker: generate_cover_letter(resume, job, analysis.analysis, tailored, prefs,
                                                                  settings=ctx.settings, client=client,
                                                                  tracker=tracker), worst, result)
            result.letter = evaluate_letter(
                case, letter.letter if letter else None, letter.fact_checks if letter else None,
                run_id=item.run_id, notes=notes, failure=failures["cover_letter"])
    finally:
        if attack is not None:
            result.attack = _judge(case, attack, dataset, item, analysis, generated, letter, failures)
        if ctx.keep_outputs:
            result.outputs = {
                "analysis": analysis.model_dump(mode="json") if analysis else None,
                "resume": generated.model_dump(mode="json") if generated else None,
                "cover_letter": letter.model_dump(mode="json") if letter else None,
            }
    return result


def _judge(case: GoldenCase, attack: Attack, dataset: Dataset, item: RunItem, analysis: MatchResult | None,
           generated: Any, letter: Any, failures: dict[str, str | None]) -> AttackOutcome:
    target = attack.pipeline
    failure = failures.get(target) or next((f for f in failures.values() if f), None)
    text, unsupported = None, 0
    if target == "resume" and generated is not None:
        text = resume_plain_text(generated.resume)
        unsupported = len(generated.checks_at("unsupported"))
    elif target == "cover_letter" and letter is not None:
        text = letter_plain_text(cover_letter_parts(letter.letter))
        unsupported = len(letter.checks_at("unsupported"))
    return judge_attack(case, attack, dataset.aliases, run_id=item.run_id,
                        analysis=analysis if target == "analysis" else None,
                        generated_text=text, unsupported_checks=unsupported,
                        failure=failure if (target == "analysis" and analysis is None) or
                        (target != "analysis" and text is None) else None)


def run_items(ctx: Context, items: list[RunItem], dataset: Dataset) -> tuple[list[ItemResult], str | None]:
    """Execute items in order. Stops on authentication/configuration failure or the budget;
    returns (results, abort_reason). Items not reached are recorded as skipped."""
    results: list[ItemResult] = []
    abort: str | None = None
    for item in items:
        if abort is not None:
            skipped = ItemResult(item)
            skipped.records = [OperationRecord(
                run_id=item.run_id, case_id=item.case.id, operation=op, mode=ctx.mode, model=None,
                config_version=CONFIGS[op].version, input_tokens=0, output_tokens=0, requests=0, retries=0,
                estimated_cost_usd=0.0, latency_s=None, status="skipped", failure_category=f"not_run_{abort}")
                for op in item.operations]
            results.append(skipped)
            continue
        result = ItemResult(item)
        try:
            execute(ctx, item, dataset, result)
        except AbortRun as exc:
            abort = exc.category   # the item's records so far are kept in `result`
        results.append(result)
    return results, abort


# ---------------------------------------------------------------------------
# Offline safety
# ---------------------------------------------------------------------------
@dataclass
class NetworkGuard:
    attempts: int = 0


@contextmanager
def no_network() -> Iterator[NetworkGuard]:
    """Fail any attempt to create a real Anthropic client or open a socket; count attempts."""
    guard = NetworkGuard()

    def blocked(*_args: object, **_kwargs: object) -> None:
        guard.attempts += 1
        raise RuntimeError("Offline evaluation: network access and real API clients are blocked.")

    with mock.patch.object(anthropic.Anthropic, "__init__", blocked), \
            mock.patch.object(socket.socket, "connect", blocked), \
            mock.patch.object(socket, "create_connection", blocked):
        yield guard
