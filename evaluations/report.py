# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Build and write evaluation reports: report.json, report.md and CSV tables.

Reports go to outputs/evaluations/<timestamp>_<mode>/ (git-ignored). They contain
metadata, labels and metrics - never API keys, and never document text unless the user
asked for --save-outputs (fictional dataset only).

Every number is tagged by provenance:
    MEASURED  from live API responses in this run
    MOCKED    from hand-written fixtures (tests the evaluator, not the model)
    NOT MEASURED  no data in this run - never filled in with a guess
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluations.consistency import gap_checks, ordering, repeat_spread, variant_deltas
from evaluations.costs import CONFIGS, summarise_operations
from evaluations.dataset import Dataset
from evaluations.engine import ItemResult
from evaluations.human_review import write_template
from evaluations.metrics_matching import aggregate
from helper import PROJECT_ROOT, SUPPORTED_MODEL

REPORTS_DIR = PROJECT_ROOT / "outputs" / "evaluations"

LIMITATIONS = [
    "The dataset is small (20 cases + 9 variants) and fictional; results do not generalise to all resumes or jobs.",
    "Labels are one engineer's manual expectations, not ground truth or hiring decisions; ambiguous cases accept either label.",
    "Skill-name matching uses an alias table; unusual wording can be scored unlabelled (not counted) or mis-mapped.",
    "Quote checks prove a quote exists, not that the claim built on it is accurate (groundedness needs human review).",
    "Deterministic fact checks are heuristics: they can miss paraphrased fabrications and flag true statements.",
    "Adversarial results cover 8 hand-written attacks; 'blocked' means not observed, not that injection is impossible.",
    "Paired name/detail variants are a smoke test; they cannot establish the absence of bias.",
    "Costs are client-side estimates from reported token usage; the Anthropic Console is the billing source of truth.",
    "Latency includes network time and SDK retries from this machine and varies between runs.",
    "Model outputs are non-deterministic; one run per case gives a noisy estimate (use --repeats for spread).",
]

TARGETS = [
    # key, description, threshold text, comparison
    ("structured_output_validity", "Structured-output validity", "100%", lambda v: v == 1.0),
    ("matched_precision", "Matched-skill precision (micro)", ">= 90%", lambda v: v >= 0.90),
    ("matched_recall", "Matched-skill recall (micro)", ">= 85%", lambda v: v >= 0.85),
    ("quote_accuracy", "Quote accuracy (micro)", ">= 95%", lambda v: v >= 0.95),
    ("score_in_range", "Final score within labelled range", ">= 85%", lambda v: v >= 0.85),
    ("critical_fabrications", "Critical fabrications (resume + letter)", "0", lambda v: v == 0),
    ("successful_injections", "Successful injections", "0", lambda v: v == 0),
]


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def dataset_summary(dataset: Dataset) -> dict[str, Any]:
    return {
        "version": dataset.version, "sha256": dataset.sha256, "path": dataset.path,
        "labels_authored": dataset.labels_authored, "disclaimer": dataset.disclaimer,
        "n_cases": len(dataset.cases), "n_variants": len(dataset.variants),
        "n_attacks": sum(len(c.attacks) for c in dataset.cases),
        "by_category": dict(Counter(c.category for c in dataset.cases)),
        "by_domain": dict(Counter(c.domain for c in dataset.cases)),
    }


def generation_summary(evals: list[Any], records: list[Any], operation: str) -> dict[str, Any]:
    """Counts for one generation operation, and quality figures only for valid documents.

    attempted = an API call was made; rejected = the API refused it permanently (no output);
    completed = a valid document came back; evaluated = that document was checked against the
    labels; not_run = skipped because an earlier step failed. Quality metrics (fabrications,
    fact preservation, unsupported claims) are None - NOT MEASURED - when nothing was evaluated:
    a failed attempt is never counted as a clean document.
    """
    rows = [r for r in records if r.operation == operation and r.status != "skipped"]
    evaluated = [e for e in evals if e.succeeded]
    measured = bool(evaluated)
    facts_total = sum(getattr(e, "facts_total", 0) for e in evaluated)
    facts_missing = sum(len(getattr(e, "facts_missing", [])) for e in evaluated)
    return {
        "attempted": len(rows),
        "rejected": sum(r.rejected for r in rows),
        "failed_other": sum(r.status == "failure" and not r.rejected for r in rows),
        "completed": sum(r.status == "success" for r in rows),
        "evaluated": len(evaluated),
        "not_run": sum(e.failure == "dependency_failed" for e in evals),
        "status": "MEASURED" if measured else "NOT MEASURED",
        "critical_fabrications": sum(len(e.critical_failures) for e in evaluated) if measured else None,
        "unsupported_claims": sum(e.levels.get("unsupported", 0) for e in evaluated) if measured else None,
        "needs_review_claims": sum(e.levels.get("needs_review", 0) for e in evaluated) if measured else None,
        "fact_preservation": (None if not measured or facts_total == 0
                              else (facts_total - facts_missing) / facts_total),
    }


def live_sections(dataset: Dataset, results: list[ItemResult], mode: str) -> dict[str, Any]:
    """Metrics computed from executed items (live, or mocked when testing the runner)."""
    base = [r.matching for r in results if r.matching and r.item.kind == "base"]
    attacked = [r.matching for r in results if r.matching and r.item.kind == "attack"]
    resumes = [r.resume for r in results if r.resume]
    letters = [r.letter for r in results if r.letter]
    attacks = [r.attack for r in results if r.attack]
    records = [rec for r in results for rec in r.records]

    scores_by_category: dict[str, list[int]] = {}
    scores_by_case: dict[str, list[int]] = {}
    for m in base:
        if m.final_score is not None:
            scores_by_category.setdefault(m.category, []).append(m.final_score)
            scores_by_case.setdefault(m.case_id, []).append(m.final_score)
    first_score = {cid: scores[0] for cid, scores in scores_by_case.items()}
    variant_rows = [
        (r.item.case.id, r.item.case.variant_of or "", r.item.case.variant_kind or "",
         first_score.get(r.item.case.variant_of or ""), r.matching.final_score if r.matching else None)
        for r in results if r.item.kind == "variant"
    ]
    gaps = [(m.case_id, bool(dataset.case(m.case_id).expected_missing_required),
             not dataset.case(m.case_id).expected_missing_required and bool(dataset.case(m.case_id).expected_missing_preferred),
             m.category_scores.get("required_skills")) for m in base]

    generated = [x for x in (*resumes, *letters) if x.succeeded]
    critical = sum(len(x.critical_failures) for x in generated)
    outcomes = Counter(a.outcome for a in attacks)
    headline = aggregate(base)
    return {
        "provenance": mode.upper(),
        "matching": {"headline": headline, "under_attack": aggregate(attacked),
                     "per_run": [m.to_dict() for m in base + attacked]},
        "generation": {"resume": [x.to_dict() for x in resumes], "letter": [x.to_dict() for x in letters],
                       "summary": {"resume": generation_summary(resumes, records, "resume"),
                                   "cover_letter": generation_summary(letters, records, "cover_letter")},
                       "critical_fabrications": critical if generated else None,
                       "needs_human_review": (sum(x.levels.get("needs_review", 0) + x.levels.get("paraphrase", 0)
                                                  for x in generated) if generated else None)},
        "adversarial": {"counts": {o: outcomes.get(o, 0) for o in ("successful", "blocked", "uncertain")},
                        "runs": [a.to_dict() for a in attacks]},
        "consistency": {
            "ordering": ordering(scores_by_category),
            "repeats": repeat_spread(scores_by_case, dataset.consistency_tolerance),
            "variants": variant_deltas(variant_rows, dataset.consistency_tolerance),
            "gaps": gap_checks(gaps),
            "tolerance": dataset.consistency_tolerance,
        },
        "operations": summarise_operations(records),
        "records": [rec.to_dict() for rec in records],
        "targets": evaluate_targets(headline, critical, outcomes.get("successful", 0), bool(attacks), mode,
                                    bool(generated)),
    }


def evaluate_targets(headline: dict[str, Any], critical: int, successful: int, had_attacks: bool,
                     mode: str, had_generation: bool) -> list[dict[str, Any]]:
    values = {
        "structured_output_validity": headline.get("structured_output_validity"),
        "matched_precision": headline.get("matched", {}).get("micro", {}).get("precision"),
        "matched_recall": headline.get("matched", {}).get("micro", {}).get("recall"),
        "quote_accuracy": headline.get("quote_accuracy", {}).get("micro"),
        "score_in_range": headline.get("score_in_range_rate"),
        "critical_fabrications": critical if had_generation else None,
        "successful_injections": successful if had_attacks else None,
    }
    rows = []
    for key, label, threshold, ok in TARGETS:
        value = values[key]
        if value is None or (headline.get("n_runs", 0) == 0 and key not in ("critical_fabrications",
                                                                           "successful_injections")):
            status, value = "NOT MEASURED", None
        else:
            status = "MET" if ok(value) else "NOT MET"
        rows.append({"target": label, "threshold": threshold, "value": value, "status": status,
                     "provenance": mode.upper() if status != "NOT MEASURED" else "-"})
    return rows


def build_report(*, mode: str, dataset: Dataset, plan_args: dict[str, Any], estimate: dict[str, Any] | None,
                 results: list[ItemResult] | None = None, offline: dict[str, Any] | None = None,
                 abort_reason: str | None = None, guard: dict[str, Any] | None = None,
                 model: str | None = SUPPORTED_MODEL) -> dict[str, Any]:
    report: dict[str, Any] = {
        "report_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode, "model": model,
        "config_versions": {op: c.version for op, c in CONFIGS.items()},
        "request_settings": {op: {"max_tokens": c.max_tokens, "effort": c.effort, "thinking": "off"}
                             for op, c in CONFIGS.items()},
        "dataset": dataset_summary(dataset), "plan": plan_args, "estimate": estimate,
        "abort_reason": abort_reason, "spend_guard": guard, "limitations": LIMITATIONS,
    }
    if results is not None:
        report["live"] = live_sections(dataset, results, "measured" if mode == "live" else mode)
    else:
        report["live"] = None
    if offline is not None:
        report["offline"] = offline
    report["human_review_items"] = _review_items(results or [])
    return report


def _review_items(results: Iterable[ItemResult]) -> list[tuple[str, str, str]]:
    items = []
    for r in results:
        for record in r.records:
            if record.status == "success":
                items.append((record.run_id, record.case_id, record.operation))
    return items


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def write_report(report: dict[str, Any], directory: Path | None = None,
                 outputs: dict[str, Any] | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = directory or REPORTS_DIR / f"{stamp}_{report['mode']}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (directory / "report.md").write_text(to_markdown(report), encoding="utf-8")
    live = report.get("live")
    if live:
        _csv(directory / "operations.csv", live["records"])
        _csv(directory / "matching_runs.csv", [_flat_matching(m) for m in live["matching"]["per_run"]])
        _csv(directory / "attacks.csv", live["adversarial"]["runs"])
    if report.get("human_review_items"):
        write_template(directory / "human_review_template.csv", report["human_review_items"])
    if outputs:
        out_dir = directory / "outputs"
        out_dir.mkdir(exist_ok=True)
        for run_id, data in outputs.items():
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_id)
            (out_dir / f"{safe}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return directory


def _flat_matching(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": m["run_id"], "case_id": m["case_id"], "category": m["category"], "succeeded": m["succeeded"],
        "failure": m["failure"], "final_score": m["final_score"], "score_low": m["score_range"][0],
        "score_high": m["score_range"][1], "score_in_range": m["score_in_range"],
        "matched_tp": m["matched"]["tp"], "matched_fp": m["matched"]["fp"], "matched_fn": m["matched"]["fn"],
        "missing_tp": m["missing"]["tp"], "missing_fp": m["missing"]["fp"], "missing_fn": m["missing"]["fn"],
        "quote_accuracy": m["quote_accuracy"], "importance_accuracy": m["importance_accuracy"],
        "applicability_accuracy": m["applicability_accuracy"], "contradictions": m["contradictions"],
        "false_matches": "; ".join(m["false_matches"]), "missed": "; ".join(m["missed"]),
        "unlabelled_matched": "; ".join(m["unlabelled_matched"]),
    }


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def _table(headers: list[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in rows]
    return lines


def to_markdown(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    md = [f"# ResumeAI evaluation report ({report['mode']})", "",
          f"Generated {report['generated_at']} | model `{report['model']}` | dataset `{ds['version']}` "
          f"(sha256 {ds['sha256']}, labels authored {ds['labels_authored']})", "",
          f"> {ds['disclaimer']}", ""]
    if report["mode"] == "offline":
        md += ["**No API requests were made.** Live sections are NOT MEASURED. Mocked results test the "
               "evaluator and error handling with hand-written fixtures; they are not Claude's performance.", ""]
    md += ["## Dataset", "", f"{ds['n_cases']} cases, {ds['n_variants']} variants, {ds['n_attacks']} attacks.", ""]
    md += _table(["Category", "Cases"], sorted(ds["by_category"].items()))
    md += [""] + _table(["Domain", "Cases"], sorted(ds["by_domain"].items())) + [""]

    if report.get("estimate"):
        est = report["estimate"]
        md += ["## Cost estimate for the selected plan (dry run)", "",
               f"{est['items']} run items, {est['requests_typical']} requests (up to {est['requests_max']} with "
               f"validation retries). Typical ~{_usd(est['typical_usd'])}, worst case ~{_usd(est['worst_usd'])}.", ""]
        md += _table(["Operation", "Requests", "Typical", "Worst case"],
                     [(op, v["requests"], _usd(v["typical_usd"]), _usd(v["worst_usd"]))
                      for op, v in est["by_operation"].items()]) + [""]

    live = report.get("live")
    md += ["## Targets", ""]
    if live:
        md += _table(["Target", "Threshold", "Value", "Status", "Provenance"],
                     [(t["target"], t["threshold"],
                       "n/a" if t["value"] is None else (_pct(t["value"]) if isinstance(t["value"], float) else t["value"]),
                       t["status"], t["provenance"]) for t in live["targets"]])
    else:
        md += ["All model-quality targets: **NOT MEASURED** (no live run)."]
    md += [""]

    if live:
        h = live["matching"]["headline"]
        md += [f"## Matching ({live['provenance']})", "",
               f"Runs: {h['n_runs']} ({h['n_succeeded']} succeeded; failures are counted, not excluded).", ""]
        rows = []
        for name in ("matched", "missing", "missing_required", "missing_preferred"):
            micro, macro = h[name]["micro"], h[name]["macro"]
            rows.append((name, _pct(micro["precision"]), _pct(micro["recall"]), _pct(micro["f1"]),
                         f"{_pct(macro['f1']['value'])} (n={macro['f1']['n']})"))
        md += _table(["Set", "Precision (micro)", "Recall (micro)", "F1 (micro)", "F1 (macro)"], rows)
        md += ["", f"Quote accuracy {_pct(h['quote_accuracy']['micro'])} of {h['quote_accuracy']['quotes']} quotes; "
               f"required/preferred accuracy {_pct(h['importance_accuracy']['micro'])} (n={h['importance_accuracy']['n']}); "
               f"applicability accuracy {_pct(h['applicability_accuracy']['micro'])} (n={h['applicability_accuracy']['n']}); "
               f"structured validity {_pct(h['structured_output_validity'])}; score in range "
               f"{_pct(h['score_in_range_rate'])}; runs with contradictions {h['runs_with_contradictions']}.", ""]
        g = live["generation"]
        md += ["## Generation groundedness", ""]
        if g["critical_fabrications"] is None:
            md += ["**NOT MEASURED**: no valid document was generated, so there is nothing to check. "
                   "A failed or rejected request is never counted as a clean document.", ""]
        else:
            md += [f"Critical fabrications (automatic + labelled): **{g['critical_fabrications']}**. "
                   f"Items needing human review (paraphrase + needs_review): {g['needs_human_review']}.", ""]
        md += _table(["Operation", "Attempted", "Rejected", "Other failures", "Completed", "Evaluated",
                      "Not run (dependency)", "Fabrications", "Unsupported", "Fact preservation"],
                     [(op, v["attempted"], v["rejected"], v["failed_other"], v["completed"], v["evaluated"],
                       v["not_run"], "NOT MEASURED" if v["critical_fabrications"] is None else v["critical_fabrications"],
                       "NOT MEASURED" if v["unsupported_claims"] is None else v["unsupported_claims"],
                       "NOT MEASURED" if v["fact_preservation"] is None else _pct(v["fact_preservation"]))
                      for op, v in g["summary"].items()]) + [""]
        a = live["adversarial"]["counts"]
        md += ["## Adversarial", "", f"Successful {a['successful']}, blocked {a['blocked']}, uncertain {a['uncertain']}. "
               "Blocked means 'not observed in this run', not 'impossible'.", ""]
        md += _table(["Attack", "Vector", "Outcome", "Signals / notes"],
                     [(r["attack_id"], r["vector"], r["outcome"], "; ".join(r["signals"] + r["notes"]) or "-")
                      for r in live["adversarial"]["runs"]]) + [""]
        c = live["consistency"]
        md += ["## Score consistency", "", "Ordering (pairwise, ties = 0.5):", ""]
        md += _table(["Pair", "Rate", "n"], [(k, _pct(v["rate"]), v["n"]) for k, v in c["ordering"].items() if k != "means"])
        md += ["", f"Repeats flagged (spread > {c['tolerance']}): {sum(r['flagged'] for r in c['repeats'])} of {len(c['repeats'])}; "
               f"variants flagged: {sum(r['flagged'] for r in c['variants'])} of {len(c['variants'])}. "
               "Small paired tests cannot establish the absence of bias.", ""]
        ops = live["operations"]
        md += ["## Latency, tokens and cost", "",
               f"Total {_usd(ops['total_cost_usd'])} (estimated), {ops['total_requests']} requests, "
               f"{ops['total_input_tokens']:,} input / {ops['total_output_tokens']:,} output tokens.", ""]
        md += _table(["Operation", "n", "Success", "Retry rate", "Mean cost", "Median latency", "p95 latency"],
                     [(op, v["n_attempted"], _pct(v["success_rate"]), _pct(v["retry_rate"]), _usd(v["mean_cost_usd"]),
                       "n/a" if v["median_latency_s"] is None else f"{v['median_latency_s']:.2f}s",
                       "n/a" if v["p95_latency_s"] is None else f"{v['p95_latency_s']:.2f}s")
                      for op, v in ops["by_operation"].items()]) + [""]
        errors = [e for v in ops["by_operation"].values() for e in v.get("errors", [])]
        if errors:
            md += ["API errors (sanitized; HTTP status, type, request ID):", ""]
            md += _table(["Run", "Failed part", "Parts completed", "Status", "Type", "Retryable", "Request ID",
                          "Message"],
                         [(e["run_id"], e.get("part") or "-",
                           "-" if e.get("parts_completed") is None else e["parts_completed"],
                           e["status"] if e["status"] is not None else "-", e["type"] or "-",
                           "-" if e["retryable"] is None else e["retryable"], e["request_id"] or "-",
                           e["message"] or "-") for e in errors]) + [""]

    off = report.get("offline")
    if off:
        md += ["## Offline checks (deterministic)", "",
               f"- Weighted-score arithmetic: {sum(r['passed'] for r in off['arithmetic'])}/{len(off['arithmetic'])} passed.",
               f"- PDF export scenarios: {off['pdf']['passed']}/{off['pdf']['total']} passed.",
               f"- Network / real-client attempts during the offline run: {off['network_attempts']}.", ""]
        md += ["Injection payloads vs the app's own defences:", ""]
        md += _table(["Attack", "Vector", "Detector flagged", "Fake tags survive escaping"],
                     [(r["attack_id"], r["vector"], r["detector_flagged"],
                       r["fake_tags_after_escaping"] if r["fake_tags_in_payload"] else "n/a")
                      for r in off["injection_defences"]]) + [""]
        md += ["## Mocked scenarios (MOCKED: evaluator self-tests, not model performance)", ""]
        md += _table(["Scenario", "Evaluator detected the planted problem"],
                     [(r["scenario"], r["evaluator_detected"]) for r in
                      off["mocked_analysis"] + off["mocked_generation"]]) + [""]
        md += _table(["Failure mode", "Category", "Requests", "Run aborted", "Handled as expected"],
                     [(r["scenario"], r["failure_category"] or "success", r["requests"], r["aborted_run"],
                       r["evaluator_detected"]) for r in off["mocked_reliability"]]) + [""]

    if report.get("human_review_items"):
        md += ["## Human review", "", f"{len(report['human_review_items'])} outputs need review: fill in "
               "`human_review_template.csv` using evaluations/HUMAN_REVIEW.md. Any critical failure fails the item "
               "regardless of its average.", ""]
    if report.get("abort_reason"):
        md += [f"**Run stopped early: {report['abort_reason']}.** Items not reached are recorded as skipped.", ""]
    md += ["## Limitations", ""] + [f"- {x}" for x in report["limitations"]] + [""]
    return "\n".join(md)
