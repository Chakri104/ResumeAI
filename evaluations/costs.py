# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Cost estimates, the spending guard, and per-operation latency/token records.

Estimates (before a request)
    input tokens  ~ (system prompt + user message + JSON schema characters) / 4 x 1.6
                  (1.6 calibrated on the one live measurement: the sample analysis used
                  5,257 input tokens where chars/4 gives ~3,330 - JSON schemas tokenise densely)
    typical cost  = input estimate + a typical output size (analysis output measured live
                    on 2026-12-07: 2,455 tokens; resume and letter sizes are dry-run guesses)
    worst case    = (input estimate x 1.25 safety + max_tokens output) x (validation_retries + 1)
Prices come from Settings.pricing (the same .env configuration the app uses).

Spending guard
    Before EVERY paid request the runner asks SpendGuard whether
        spent so far (from the API's reported usage) + worst case of the next operation
    fits within --max-usd. If not, it stops and records the rest as skipped_budget.
    This is a client-side estimate: it cannot cap spending at the provider. Set a spend
    limit in the Anthropic Console as the real backstop.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from statistics import mean, median
from typing import Any

# The estimates live in the core module so the app's session spending limit uses exactly
# the same numbers; re-exported here for the runner and existing imports.
from cost_estimates import (  # noqa: F401
    ANALYSIS_CONTEXT_PROXY_CHARS,
    CHARS_PER_TOKEN,
    CONFIGS,
    INPUT_CALIBRATION,
    OPERATIONS,
    VALIDATION_RETRIES,
    WORST_CASE_INPUT_SAFETY,
    Estimate,
    OperationConfig,
    estimate,
    estimate_input_tokens,
    estimate_part_input_tokens,
    part_worst_usd,
)



class BudgetExceeded(Exception):
    """The next paid request could push estimated spending past --max-usd."""


class SpendGuard:
    """Client-side spending limit, checked before every paid request."""

    def __init__(self, max_usd: float) -> None:
        if max_usd <= 0:
            raise ValueError("max_usd must be positive")
        self.max_usd = max_usd
        self.spent_usd = 0.0
        self.checks = 0
        self.refusals = 0

    def check(self, worst_usd: float) -> None:
        self.checks += 1
        if self.spent_usd + worst_usd > self.max_usd:
            self.refusals += 1
            raise BudgetExceeded(
                f"Next request could cost up to ${worst_usd:.3f}; ${self.spent_usd:.3f} of "
                f"${self.max_usd:.2f} already spent."
            )

    def record(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd

    @property
    def remaining_usd(self) -> float:
        return self.max_usd - self.spent_usd


# ---------------------------------------------------------------------------
# Per-operation records (metadata only: no prompts, documents or outputs)
# ---------------------------------------------------------------------------
@dataclass
class OperationRecord:
    run_id: str
    case_id: str
    operation: str
    mode: str                 # live / mocked
    model: str | None
    config_version: str
    input_tokens: int
    output_tokens: int
    requests: int
    retries: int              # validation retries (SDK transport retries are not visible)
    estimated_cost_usd: float
    latency_s: float | None
    status: str               # success / failure / skipped
    failure_category: str | None
    # API diagnostics for failed requests (helper.APIErrorDetails; sanitized, no document text)
    error_status: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    request_id: str | None = None
    error_retryable: bool | None = None
    # Multi-request operations (resume = 2 requests): where a failure happened
    failed_part: str | None = None          # e.g. "profile", "history", "merge"
    parts_completed: int | None = None      # requests that returned valid output before the failure
    # One entry per billed request, successes included (Q5): metadata only, see request_records()
    request_records: list[dict[str, Any]] = field(default_factory=list)

    @property
    def rejected(self) -> bool:
        """The API refused the request permanently (a 4xx such as 400), so no output exists."""
        return self.status == "failure" and self.error_status is not None and self.error_retryable is False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def request_records(usage: Iterable[Any], operation: str, part_starts: Iterable[tuple[str, int]] = (),
                    latency_s: float | None = None) -> list[dict[str, Any]]:
    """Per-request metadata from a UsageTracker's records: part, attempt, tokens, estimated
    cost, stop reason and request ID. Never prompts, documents or model output.

    `part_starts` lists (part name, index of its first request) for multi-request operations
    (the resume's two parts); any further request of a part is its validation retry
    (attempt 2). Latency is only measured per operation, so it is filled in only when the
    operation sent exactly one request; otherwise it is None (not measured).
    """
    usage = list(usage)
    starts = sorted(part_starts, key=lambda pair: pair[1])
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(usage):
        part, first = operation, 0
        for name, start in starts:
            if start <= index:
                part, first = name, start
        rows.append({
            "part": part, "attempt": index - first + 1,
            "input_tokens": record.input_tokens, "output_tokens": record.output_tokens,
            "estimated_cost_usd": round(record.estimated_cost_usd, 6),
            "latency_s": latency_s if len(usage) == 1 else None,
            "stop_reason": record.stop_reason, "request_id": record.request_id,
        })
    return rows


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile (p95 of 5 values is the maximum). None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarise_operations(records: Iterable[OperationRecord]) -> dict[str, Any]:
    """Totals and per-operation statistics, with sample sizes."""
    records = list(records)
    summary: dict[str, Any] = {
        "total_cost_usd": round(sum(r.estimated_cost_usd for r in records), 6),
        "total_requests": sum(r.requests for r in records),
        "total_input_tokens": sum(r.input_tokens for r in records),
        "total_output_tokens": sum(r.output_tokens for r in records),
        "by_operation": {},
    }
    for operation in OPERATIONS:
        rows = [r for r in records if r.operation == operation]
        attempted = [r for r in rows if r.status != "skipped"]
        if not rows:
            continue
        latencies = [r.latency_s for r in attempted if r.latency_s is not None]
        successes = [r for r in attempted if r.status == "success"]
        rejected = [r for r in attempted if r.rejected]
        summary["by_operation"][operation] = {
            "n_attempted": len(attempted), "n_skipped": len(rows) - len(attempted),
            "n_completed": len(successes), "n_rejected": len(rejected),
            "n_failed_other": len(attempted) - len(successes) - len(rejected),
            "success_rate": len(successes) / len(attempted) if attempted else None,
            "failure_rate": (len(attempted) - len(successes)) / len(attempted) if attempted else None,
            "retry_rate": sum(r.retries > 0 for r in attempted) / len(attempted) if attempted else None,
            "mean_cost_usd": mean(r.estimated_cost_usd for r in attempted) if attempted else None,
            "mean_input_tokens": mean(r.input_tokens for r in attempted) if attempted else None,
            "mean_output_tokens": mean(r.output_tokens for r in attempted) if attempted else None,
            "median_latency_s": median(latencies) if latencies else None,
            "p95_latency_s": percentile(latencies, 95),
            "n_latency": len(latencies),
            "failures": sorted({r.failure_category for r in attempted if r.failure_category}),
            "errors": [{"run_id": r.run_id, "status": r.error_status, "type": r.error_type,
                        "message": r.error_message, "request_id": r.request_id,
                        "retryable": r.error_retryable, "part": r.failed_part,
                        "parts_completed": r.parts_completed}
                       for r in attempted
                       if r.status == "failure" and (r.error_status is not None or r.error_type is not None
                                                     or r.failed_part is not None)],
        }
    return summary
