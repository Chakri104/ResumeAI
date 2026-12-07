# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Evaluation CLI. Offline and free by default.

    python -m evaluations.runner                         # offline: free, no network
    python -m evaluations.runner --live --limit 5        # dry run: plan + cost estimate, free
    python -m evaluations.runner --live --yes --limit 5 --max-usd 0.50   # PAID

Paid requests need BOTH --live and --yes. Before every paid request the spending guard
checks (spent so far + worst case of the next request) <= --max-usd and stops the run if
not. This is a client-side estimate and cannot cap spending at the provider: also set a
spend limit in the Anthropic Console.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from evaluations.costs import OPERATIONS, SpendGuard
from evaluations.dataset import CATEGORY_MINIMUMS, DEFAULT_DATASET, DatasetError, load_dataset
from evaluations.engine import Context, estimate_plan, plan, run_items
from evaluations.offline import run_offline
from evaluations.report import build_report, write_report
from helper import LLMError, Pricing, get_client, load_settings, validate_settings

PROJECT_BUDGET_USD = 5.00
DEFAULT_MAX_USD = 1.00


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evaluations.runner", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--cases", nargs="+", default=[], metavar="ID", help="Case IDs to include.")
    parser.add_argument("--categories", nargs="+", default=[], choices=sorted(CATEGORY_MINIMUMS))
    parser.add_argument("--limit", type=int, default=None, help="At most this many cases (dataset order).")
    parser.add_argument("--operations", nargs="+", default=["analysis"], choices=OPERATIONS,
                        help="Operations to run; later steps include earlier ones.")
    parser.add_argument("--repeats", type=int, default=1, help="Runs per non-adversarial case (1-5).")
    parser.add_argument("--variants", action="store_true", help="Include fairness/robustness variants (analysis).")
    parser.add_argument("--live", action="store_true", help="Plan a live evaluation (dry run unless --yes).")
    parser.add_argument("--yes", action="store_true", help="Confirm paid API requests (requires --live).")
    parser.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD,
                        help=f"Client-side spending limit for this run (max {PROJECT_BUDGET_USD:.2f}).")
    parser.add_argument("--save-outputs", action="store_true",
                        help="Save model outputs (fictional data) for human review.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.yes and not args.live:
        parser.error("--yes only applies with --live")
    if not 0 < args.max_usd <= PROJECT_BUDGET_USD:
        parser.error(f"--max-usd must be greater than 0 and at most {PROJECT_BUDGET_USD:.2f}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def _pricing() -> Pricing:
    """Configured prices (from .env if present). Never reads or prints the key for display."""
    try:
        return load_settings().pricing
    except LLMError:
        return Pricing()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"[dataset] {exc}")
        return 1
    try:
        items = plan(dataset, case_ids=tuple(args.cases), categories=tuple(args.categories), limit=args.limit,
                     operations=tuple(args.operations), repeats=args.repeats, include_variants=args.variants)
    except ValueError as exc:
        print(f"[plan] {exc}")
        return 1
    plan_args = {"cases": args.cases, "categories": args.categories, "limit": args.limit,
                 "operations": args.operations, "repeats": args.repeats, "variants": args.variants,
                 "max_usd": args.max_usd}
    estimate = estimate_plan(items, _pricing())
    print(f"Dataset {dataset.version} ({len(dataset.cases)} cases, sha256 {dataset.sha256})")
    print(f"Plan: {estimate['items']} run items, {estimate['requests_typical']} requests "
          f"(up to {estimate['requests_max']} with validation retries)")
    print(f"Estimated cost if run live: ~${estimate['typical_usd']:.3f} typical, "
          f"~${estimate['worst_usd']:.3f} worst case")

    if not args.live:
        print("\nOffline evaluation: deterministic checks + MOCKED scenarios. No API requests.")
        offline = run_offline(dataset)
        report = build_report(mode="offline", dataset=dataset, plan_args=plan_args, estimate=estimate,
                              offline=offline, model=None)
        path = write_report(report, args.output_dir)
        detected = sum(r["evaluator_detected"] for k in ("mocked_analysis", "mocked_generation", "mocked_reliability")
                       for r in offline[k])
        total = sum(len(offline[k]) for k in ("mocked_analysis", "mocked_generation", "mocked_reliability"))
        print(f"Mocked scenarios handled as expected: {detected}/{total}; PDF scenarios: "
              f"{offline['pdf']['passed']}/{offline['pdf']['total']}; network attempts: {offline['network_attempts']}")
        print(f"Report: {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
        # Exit 1 (fails CI) on any network attempt or any offline check that did not pass.
        ok = (offline["network_attempts"] == 0 and detected == total
              and offline["pdf"]["passed"] == offline["pdf"]["total"])
        if not ok:
            print("OFFLINE EVALUATION FAILED: see the report for the scenarios that did not pass.")
        return 0 if ok else 1

    settings = load_settings()
    problems = validate_settings(settings)
    print(f"Model:   {settings.anthropic_model or 'NOT SET'}")
    print(f"API key: {'set' if settings.anthropic_api_key else 'NOT SET'} (value never shown)")
    print(f"Budget:  ${args.max_usd:.2f} for this run (client-side; checked before every request)")
    if estimate["worst_usd"] > args.max_usd:
        print("Note: the worst case exceeds the budget; the run stops before any request that could cross it.")
    if problems:
        for problem in problems:
            print(f"[config] {problem}")
        return 1
    if not args.yes:
        print("\nDry run only - no API request was made. Add --yes to run the paid evaluation.")
        return 0

    guard = SpendGuard(args.max_usd)
    client = get_client(settings)
    ctx = Context(settings=settings, client_factory=lambda _item, _op: client, mode="live", guard=guard,
                  keep_outputs=args.save_outputs)
    print(f"\nRunning {len(items)} items...")
    results, abort = run_items(ctx, items, dataset)
    report = build_report(mode="live", dataset=dataset, plan_args=plan_args, estimate=estimate, results=results,
                          abort_reason=abort, model=settings.anthropic_model,
                          guard={"max_usd": args.max_usd, "spent_usd": round(guard.spent_usd, 6),
                                 "checks": guard.checks, "refusals": guard.refusals})
    outputs = {r.item.run_id: r.outputs for r in results if r.outputs} if args.save_outputs else None
    path = write_report(report, args.output_dir, outputs)
    print(f"Spent (estimated): ${guard.spent_usd:.4f} of ${args.max_usd:.2f}")
    if abort:
        print(f"Stopped early: {abort}")
    print(f"Report: {path}")
    return 0 if abort is None else 2


if __name__ == "__main__":
    sys.exit(main())
