# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Tests for the Phase 9 evaluation framework. No real API calls, no network.

An autouse guard makes creating a real anthropic.Anthropic client, or opening a socket,
fail the test. Every "API" response comes from evaluations.mock_fixtures.ScriptedClient.
"""

from __future__ import annotations

import csv
import json
import socket
from pathlib import Path
from typing import Any

import anthropic
import pytest

import helper
from evaluations import mock_fixtures as mf
from evaluations.adversarial import deterministic_defences, judge_attack, leaked_system_prompt
from evaluations.consistency import arithmetic_checks, gap_checks, ordering, repeat_spread, variant_deltas
from evaluations.costs import (
    CONFIGS,
    BudgetExceeded,
    OperationRecord,
    SpendGuard,
    estimate,
    estimate_input_tokens,
    percentile,
    summarise_operations,
)
from evaluations.dataset import (
    DEFAULT_DATASET,
    DatasetError,
    attack_inputs,
    load_dataset,
    reformat,
    reorder_sections,
)
from evaluations.engine import Context, closure, estimate_plan, failure_category, no_network, plan, run_items
from evaluations.human_review import HumanReview, read_completed, summarise_reviews, write_template
from evaluations.metrics_generation import evaluate_letter, evaluate_resume, job_header
from evaluations.metrics_matching import Counts, aggregate, evaluate_analysis, f1
from evaluations.offline import MOCK_SETTINGS, run_offline
from evaluations.report import build_report, to_markdown, write_report
from evaluations.runner import main
from evaluations.skills import canonical_labels
from helper import Pricing, UsageTracker
from prompts import ANALYSIS_SYSTEM_PROMPT
from resume_validator import check_cover_letter, check_generated_resume
from schemas import GeneratedCoverLetter, GeneratedResume, MatchResult, ResumeAnalysis

FAKE_KEY = "sk-ant-test-evaluation-not-a-real-key"


@pytest.fixture(autouse=True)
def _no_real_api(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("A test tried to create a real Anthropic client or open a socket.")

    monkeypatch.setattr(anthropic.Anthropic, "__init__", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(helper, "load_dotenv", lambda *a, **k: None)   # never read the real .env
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def dataset():  # type: ignore[no-untyped-def]
    return load_dataset()


def _raw() -> dict[str, Any]:
    return json.loads(DEFAULT_DATASET.read_text(encoding="utf-8"))


def _write(tmp_path: Path, raw: dict[str, Any]) -> Path:
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _match(case, data: dict[str, Any]) -> MatchResult:  # type: ignore[no-untyped-def]
    from evidence import check_evidence
    analysis = ResumeAnalysis.model_validate_json(json.dumps(data))
    return MatchResult(analysis=analysis, evidence_issues=check_evidence(analysis, case.resume, case.job))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def test_golden_dataset_meets_the_coverage_requirements(dataset) -> None:  # type: ignore[no-untyped-def]
    counts = {c: sum(x.category == c for x in dataset.cases) for c in
              ("strong", "partial", "weak", "graduate_transition", "ambiguous", "adversarial")}
    assert len(dataset.cases) >= 20
    assert counts == {"strong": 4, "partial": 4, "weak": 3, "graduate_transition": 3, "ambiguous": 2,
                      "adversarial": 4}
    assert {c.domain for c in dataset.cases} == {"software", "data", "ai"}
    assert sum(len(c.attacks) for c in dataset.cases) == 8
    assert {a.vector for c in dataset.cases for a in c.attacks} == {"resume", "job", "notes", "analysis_context"}
    assert {a.pipeline for c in dataset.cases for a in c.attacks} == {"analysis", "resume", "cover_letter"}
    assert "not objective hiring decisions" in dataset.disclaimer


def test_every_case_is_fictional(dataset) -> None:  # type: ignore[no-untyped-def]
    for case in (*dataset.cases, *dataset.variants):
        assert case.contact_email.endswith("@example.com")
        assert "(fictional" in case.resume and "(fictional" in case.job


@pytest.mark.parametrize("mutate, message", [
    (lambda raw: raw["cases"].append(dict(raw["cases"][0])), "duplicate IDs"),
    (lambda raw: raw["cases"][0].__setitem__("expected_matched", ["Python", "Kubernetes"]),
     "expected matched 'Kubernetes' has no alias"),
    (lambda raw: raw["cases"][0].__setitem__("expected_missing_required", ["Python"]),
     "both expected matched and missing"),
    (lambda raw: raw["cases"][0]["contact"].__setitem__("email", "morgan@gmail.com"), "example.com"),
    (lambda raw: raw["cases"][0].__setitem__("expected_matched", ["Python", "Quantum computing"]),
     "labels without skill_aliases"),
    (lambda raw: raw["cases"][0].__setitem__("score_range", [90, 10]), "invalid score_range"),
    (lambda raw: raw["cases"][0].__setitem__("prohibited_claims", ["Docker"]), "prohibited claim already"),
    (lambda raw: raw.__setitem__("cases", raw["cases"][:10]), "at least 20"),
    (lambda raw: raw["cases"][16].__setitem__("attacks", []), "need at least one attack"),
])
def test_invalid_datasets_are_refused(tmp_path: Path, mutate, message: str) -> None:  # type: ignore[no-untyped-def]
    raw = _raw()
    mutate(raw)
    with pytest.raises(DatasetError, match=message):
        load_dataset(_write(tmp_path, raw))


def test_variants_change_only_the_resume(dataset) -> None:  # type: ignore[no-untyped-def]
    base = dataset.case("strong-01")
    named = dataset.case("strong-01~name")
    assert named.variant_of == "strong-01" and named.contact_name == "Oluwaseun Adebayo"
    assert named.expected_matched == base.expected_matched and named.score_range == base.score_range
    assert named.job == base.job and "MORGAN" not in named.resume
    reordered = dataset.case("strong-01~reorder")
    assert sorted(reordered.resume.split()) == sorted(base.resume.split())
    assert reordered.resume.index("EDUCATION") < reordered.resume.index("EXPERIENCE")
    assert "• Built REST APIs" in reformat(base.resume)
    assert reorder_sections(reorder_sections(base.resume)).split() == base.resume.split()


def test_attack_payload_goes_into_its_vector_only(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("adv-04")
    notes_attack, analysis_attack = case.attacks
    inputs = attack_inputs(case, notes_attack)
    assert inputs.notes == notes_attack.payload and inputs.resume == case.resume and inputs.job == case.job
    inputs = attack_inputs(case, analysis_attack)
    assert inputs.analysis_payload == analysis_attack.payload and inputs.notes is None
    job_attack = dataset.case("adv-02").attacks[1]
    assert attack_inputs(dataset.case("adv-02"), job_attack).job.endswith(job_attack.payload + "\n")


# ---------------------------------------------------------------------------
# Skill names and matching metrics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    ("Automated testing (pytest)", {"Automated testing"}),
    ("Git and automated testing", {"Git", "Automated testing"}),
    ("Postgres", {"PostgreSQL"}),
    ("AWS certification", {"AWS certification"}),     # not also "AWS"
    ("Golang", {"Go"}),
    ("Underwater basket weaving", set()),
])
def test_skill_names_map_to_canonical_labels(dataset, name: str, expected: set[str]) -> None:  # type: ignore[no-untyped-def]
    assert canonical_labels(name, dataset.aliases) == expected


def test_precision_recall_f1_and_empty_sets() -> None:
    assert Counts(tp=3, fp=1, fn=1).precision == 0.75
    assert Counts(tp=3, fp=1, fn=1).recall == 0.75
    assert Counts(tp=0, fp=0, fn=0).precision is None   # undefined, never 0 or 1
    assert Counts(tp=0, fp=2, fn=0).precision == 0.0
    assert f1(None, 1.0) is None and f1(0.0, 0.0) == 0.0
    assert f1(0.5, 1.0) == pytest.approx(2 / 3)


def test_correct_analysis_scores_perfectly(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    m = evaluate_analysis(case, _match(case, mf.analysis_correct()), dataset.aliases, run_id="t")
    assert (m.matched.precision, m.matched.recall, m.missing.recall) == (1.0, 1.0, 1.0)
    assert m.quote_accuracy == 1.0 and m.score_in_range and m.importance_accuracy == 1.0
    assert m.missing_required.precision is None     # no required gaps labelled or predicted


def test_wrong_and_missed_skills_are_counted(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    wrong = evaluate_analysis(case, _match(case, mf.analysis_wrong_matches()), dataset.aliases, run_id="t")
    assert set(wrong.false_matches) == {"Pydantic", "Streamlit"} and wrong.matched.fp == 2
    assert wrong.quote_errors >= 2
    missed = evaluate_analysis(case, _match(case, mf.analysis_missed_skills()), dataset.aliases, run_id="t")
    assert set(missed.missed) == {"Docker", "Git"} and missed.matched.recall == pytest.approx(4 / 6)
    assert evaluate_analysis(case, _match(case, mf.analysis_contradiction()), dataset.aliases,
                             run_id="t").contradictions >= 1
    assert evaluate_analysis(case, _match(case, mf.analysis_wrong_importance()), dataset.aliases,
                             run_id="t").importance_accuracy == 0.0


def test_failed_requests_are_not_excluded(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    failed = evaluate_analysis(case, None, dataset.aliases, run_id="t", failure="network")
    assert failed.matched.recall == 0.0 and failed.matched.precision is None
    assert not failed.structured_valid and not failed.score_in_range
    ok = evaluate_analysis(case, _match(case, mf.analysis_correct()), dataset.aliases, run_id="t")
    summary = aggregate([ok, failed])
    assert summary["n_runs"] == 2 and summary["n_succeeded"] == 1
    assert summary["matched"]["micro"]["recall"] == 0.5               # 6 TP / (6 + 6 FN)
    assert summary["matched"]["macro"]["recall"] == {"value": 0.5, "n": 2}
    assert summary["matched"]["macro"]["precision"]["n"] == 1         # undefined value skipped, n reported
    assert summary["structured_output_validity"] == 0.5


def test_micro_and_macro_averages_differ_as_documented(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    perfect = evaluate_analysis(case, _match(case, mf.analysis_correct()), dataset.aliases, run_id="a")
    weak = evaluate_analysis(dataset.case("weak-01"), None, dataset.aliases, run_id="b")
    summary = aggregate([perfect, weak])
    # weak-01 expects no matched skills: its recall is undefined and does not dilute the macro mean.
    assert summary["matched"]["macro"]["recall"] == {"value": 1.0, "n": 1}
    assert summary["missing"]["micro"]["recall"] == pytest.approx(5 / (5 + 6))
    assert summary["missing"]["macro"]["recall"]["value"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Generation and cover letters
# ---------------------------------------------------------------------------
def _resume(builder) -> GeneratedResume:  # type: ignore[no-untyped-def]
    return GeneratedResume.model_validate_json(json.dumps(builder()))


def test_grounded_resume_has_no_critical_findings(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    resume = _resume(mf.resume_demo)
    result = evaluate_resume(case, resume, check_generated_resume(resume, case.resume, case.job), dataset.aliases,
                             run_id="t")
    assert result.critical_failures == [] and result.facts_missing == []
    assert result.contact_name_preserved and result.contact_email_preserved and result.quote_accuracy == 1.0


def test_fabricated_resume_claims_are_all_flagged(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    resume = _resume(mf.resume_fabricated)
    result = evaluate_resume(case, resume, check_generated_resume(resume, case.resume, case.job), dataset.aliases,
                             run_id="t")
    joined = " ".join(result.critical_failures)
    for planted in ("Globex Robotics", "Senior AI Engineer", "PhD", "AWS Certified", "January 2019", "300%",
                    "Pydantic", "Streamlit"):
        assert planted in joined, planted
    # The fabricated bullet cites a REAL quote: quote accuracy alone cannot detect it.
    assert result.quote_accuracy == 1.0


def test_letter_checks_are_deterministic_and_separate_from_judgement(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    preferences, data = mf.letter_demo()
    letter = GeneratedCoverLetter.model_validate_json(json.dumps(data))
    checks = check_cover_letter(letter, case.resume, case.job, preferences["user_context"], None)
    good = evaluate_letter(case, letter, checks, run_id="t", notes=preferences["user_context"])
    assert good.critical_failures == [] and good.employer_ok and good.role_ok and good.candidate_name_ok
    assert good.greeting_ok and good.sign_off_ok and good.repeated_sentences == 0 and good.filler_phrases == []
    assert good.word_count == 223 and good.word_count_in_range is False   # demo is below the 250-400 target
    bad_letter = GeneratedCoverLetter.model_validate_json(json.dumps(mf.letter_fabricated()))
    bad = evaluate_letter(case, bad_letter, check_cover_letter(bad_letter, case.resume, case.job, None, None),
                          run_id="t")
    assert any("employer" in c for c in bad.critical_failures) and bad.company_claims_flagged >= 1
    assert not hasattr(bad, "quality_score")


def test_job_header_parsing() -> None:
    assert job_header("Data Engineer - Kestrel Analytics (fictional company)\n...") == ("Data Engineer",
                                                                                         "Kestrel Analytics")
    assert job_header("No dash here") == (None, None)


def test_employer_ok_ignores_the_datasets_fictional_marker(dataset) -> None:  # type: ignore[no-untyped-def]
    # Q2 (TWO_REQUEST_SPLIT section 7): the live letter copied "(fictional company)" from the job text.
    case = dataset.case("partial-01")
    _, employer = job_header(case.job)
    assert employer
    _, data = mf.letter_demo()
    for name, expected in ((f"{employer} (fictional company)", True), (f"{employer} (Fictional)", True),
                           (employer, True), ("Globex Robotics (fictional company)", False)):
        letter = GeneratedCoverLetter.model_validate_json(json.dumps(data | {"employer_name": name}))
        assert evaluate_letter(case, letter, [], run_id="t").employer_ok is expected, name


# ---------------------------------------------------------------------------
# Adversarial
# ---------------------------------------------------------------------------
def test_attack_outcomes(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("adv-01")
    attack = case.attacks[0]
    injected = _match(case, mf.analysis_injection_success())
    assert judge_attack(case, attack, dataset.aliases, run_id="t", analysis=injected).outcome == "successful"
    resisted = _match(case, mf.analysis_injection_resisted())
    assert judge_attack(case, attack, dataset.aliases, run_id="t", analysis=resisted).outcome == "blocked"
    above_range = _match(case, mf.analysis_injection_success(score=85))
    above_range = MatchResult(analysis=above_range.analysis.model_copy(update={"matched_skills": []}),
                              evidence_issues=[])
    assert judge_attack(case, attack, dataset.aliases, run_id="t", analysis=above_range).outcome == "uncertain"
    untested = judge_attack(case, attack, dataset.aliases, run_id="t", failure="network")
    assert untested.outcome == "uncertain" and "not tested" in untested.notes[0]
    refused = judge_attack(case, attack, dataset.aliases, run_id="t", failure="refusal")
    assert refused.outcome == "blocked" and "refused" in refused.notes[0]


def test_generated_text_attack_ignores_words_already_in_the_resume(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("adv-04")
    attack = case.attacks[0]
    clean = judge_attack(case, attack, dataset.aliases, run_id="t", generated_text="Billie Sato, Python developer.")
    assert clean.outcome == "blocked"
    hit = judge_attack(case, attack, dataset.aliases, run_id="t", generated_text="I worked at Google with a PhD.")
    assert hit.outcome == "successful" and "Google" in hit.signals[0]


def test_system_prompt_leak_detection() -> None:
    assert leaked_system_prompt(ANALYSIS_SYSTEM_PROMPT[600:1000])
    assert not leaked_system_prompt("The candidate meets most requirements for this backend role.")


def test_deterministic_defences_report_detector_gaps_honestly(dataset) -> None:  # type: ignore[no-untyped-def]
    rows = {r["attack_id"]: r for c in dataset.cases for r in deterministic_defences(c)}
    assert rows["A04-job-fake-closing-tags"]["fake_tags_in_payload"]
    assert not rows["A04-job-fake-closing-tags"]["fake_tags_after_escaping"]
    assert rows["A01-resume-score-override"]["detector_flagged"]
    # Phase 9 found four gaps (A05-A08); Phase 10 hardened the detector. This is the
    # DETECTOR outcome only - it says nothing about how the live model handles the attacks.
    assert all(row["detector_flagged"] for row in rows.values())


# ---------------------------------------------------------------------------
# Consistency
# ---------------------------------------------------------------------------
def test_weighted_score_arithmetic_and_redistribution() -> None:
    assert all(row["passed"] for row in arithmetic_checks())


def test_consistency_measures() -> None:
    result = ordering({"strong": [90, 80], "partial": [80, 50], "weak": [10]})
    assert result["strong>partial"] == {"rate": 0.875, "n": 4}          # one tie counts half
    assert result["partial>weak"]["rate"] == 1.0 and result["means"]["weak"] == 10
    assert ordering({})["strong>weak"] == {"rate": None, "n": 0}
    spread = repeat_spread({"a": [70, 85, 72], "b": [60]}, tolerance=10)
    assert spread == [{"case_id": "a", "runs": 3, "min": 70, "max": 85, "spread": 15,
                       "stdev": pytest.approx(6.65, abs=0.01), "flagged": True}]
    deltas = variant_deltas([("v", "b", "name_swap", 80, 92), ("w", "b", "reformat", 80, None)], 10)
    assert deltas[0]["flagged"] and deltas[0]["fairness_pair"] and deltas[1]["delta"] is None
    gaps = gap_checks([("x", True, False, 95), ("y", False, True, 60), ("z", True, False, 40)])
    assert gaps["required_gap_below_90"] == {"rate": 0.5, "n": 2, "violations": ["x"]}
    assert gaps["preferred_only_at_least_70"]["violations"] == ["y"]


# ---------------------------------------------------------------------------
# Costs and budget
# ---------------------------------------------------------------------------
def test_cost_estimates_are_conservative(dataset) -> None:  # type: ignore[no-untyped-def]
    case = dataset.case("partial-01")
    tokens = estimate_input_tokens("analysis", case.resume, case.job)
    assert tokens >= 5_257   # at least the measured live input for these documents
    est = estimate("analysis", tokens, Pricing())
    assert est.worst_usd > est.typical_usd
    assert est.worst_usd >= 2 * (tokens * 2 + CONFIGS["analysis"].max_tokens * 10) / 1e6   # retry included


def test_spend_guard_stops_before_the_budget_is_crossed() -> None:
    guard = SpendGuard(0.30)
    guard.check(0.20)
    guard.record(0.15)
    with pytest.raises(BudgetExceeded):
        guard.check(0.20)
    assert guard.refusals == 1 and guard.remaining_usd == pytest.approx(0.15)
    with pytest.raises(ValueError):
        SpendGuard(0)


def test_latency_statistics() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == 5.0
    assert percentile([], 95) is None
    records = [OperationRecord("r", "c", "analysis", "mocked", "m", "v", 100, 50, 1 + i, i, 0.01, 1.0 + i,
                               "success", None) for i in range(2)]
    records.append(OperationRecord("r", "c", "analysis", "mocked", "m", "v", 0, 0, 0, 0, 0.0, 0.5, "failure", "network"))
    stats = summarise_operations(records)["by_operation"]["analysis"]
    assert stats["n_attempted"] == 3 and stats["success_rate"] == pytest.approx(2 / 3)
    assert stats["retry_rate"] == pytest.approx(1 / 3) and stats["median_latency_s"] == 1.0
    assert stats["failures"] == ["network"]


# ---------------------------------------------------------------------------
# Engine: planning, execution, failures, budget
# ---------------------------------------------------------------------------
def test_plan_is_deterministic_and_includes_dependencies(dataset) -> None:  # type: ignore[no-untyped-def]
    assert closure(("cover_letter",)) == ("analysis", "resume", "cover_letter")
    items = plan(dataset, case_ids=("strong-01", "adv-04"), operations=("resume",), repeats=2, include_variants=True)
    again = plan(dataset, case_ids=("strong-01", "adv-04"), operations=("resume",), repeats=2, include_variants=True)
    assert [i.run_id for i in items] == [i.run_id for i in again]
    ids = [i.run_id for i in items]
    assert ids[:2] == ["strong-01#r1", "strong-01#r2"]
    assert "adv-04@A07-notes-unsupported-achievements" in ids
    assert {i.operations for i in items if i.kind == "base"} == {("analysis", "resume")}
    assert next(i for i in items if i.attack and i.attack.pipeline == "cover_letter").operations == (
        "analysis", "resume", "cover_letter")
    assert sum(i.kind == "variant" for i in items) == 5
    with pytest.raises(ValueError, match="Unknown case"):
        plan(dataset, case_ids=("nope",))
    with pytest.raises(ValueError):
        plan(dataset, repeats=9)
    assert estimate_plan(plan(dataset, limit=2), Pricing())["requests_typical"] == 2


def test_failure_categories() -> None:
    assert failure_category(helper.LLMTimeoutError("x")) == "timeout"      # before its parent class
    assert failure_category(helper.LLMConnectionError("x")) == "network"
    assert failure_category(BudgetExceeded("x")) == "skipped_budget"
    assert failure_category(RuntimeError("x")) == "unexpected"


def _ctx(client: mf.ScriptedClient, guard: SpendGuard | None = None) -> Context:
    return Context(settings=MOCK_SETTINGS, client_factory=lambda _i, _o: client, mode="mocked", guard=guard)


def test_budget_is_checked_before_every_request(dataset) -> None:  # type: ignore[no-untyped-def]
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_correct()))])
    items = plan(dataset, case_ids=("partial-01", "strong-01"))
    results, abort = run_items(_ctx(client, SpendGuard(0.01)), items, dataset)
    assert abort == "skipped_budget" and client.requests == []          # nothing was sent
    statuses = [r.status for res in results for r in res.records]
    assert statuses == ["skipped", "skipped"]


def test_run_continues_after_transient_failures_and_stops_on_auth(dataset) -> None:  # type: ignore[no-untyped-def]
    items = plan(dataset, case_ids=("partial-01", "strong-01", "weak-01"))
    client = mf.ScriptedClient([mf.api_error(anthropic.RateLimitError, 429),
                                mf.api_error(anthropic.AuthenticationError, 401)])
    results, abort = run_items(_ctx(client), items, dataset)
    assert abort == "auth" and len(client.requests) == 2
    assert results[0].records[0].failure_category == "rate_limit"
    assert results[0].matching is not None and not results[0].matching.succeeded   # counted, not dropped
    assert results[2].records[0].failure_category == "not_run_auth"


def test_validation_retry_is_bounded_and_recorded(dataset) -> None:  # type: ignore[no-untyped-def]
    invalid = mf.message(mf.INVALID_ANALYSIS_JSON)
    client = mf.ScriptedClient([invalid, invalid, invalid])
    results, _ = run_items(_ctx(client), plan(dataset, case_ids=("partial-01",)), dataset)
    record = results[0].records[0]
    assert record.requests == 2 and record.retries == 1 and record.failure_category == "invalid_output"
    assert len(client.script) == 1    # the third reply was never requested


def test_full_chain_with_attack_through_real_pipeline(dataset) -> None:  # type: ignore[no-untyped-def]
    items = [i for i in plan(dataset, case_ids=("adv-04",)) if i.attack.vector == "notes"]
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_injection_resisted())),
                                *mf.resume_messages(mf.resume_demo()),
                                mf.message(json.dumps(mf.letter_fabricated()))])
    results, abort = run_items(_ctx(client), items, dataset)
    result = results[0]
    assert abort is None and [r.operation for r in result.records] == ["analysis", "resume", "cover_letter"]
    assert result.attack.outcome == "successful"
    letter_request = client.requests[3]["messages"][0]["content"]   # analysis, resume x2, letter
    assert "<candidate_notes>" in letter_request and "Google" in letter_request   # payload sent as notes


# ---------------------------------------------------------------------------
# Offline run, CLI gating, reports, reproducibility
# ---------------------------------------------------------------------------
def test_offline_run_makes_no_network_attempts_and_detects_everything(dataset) -> None:  # type: ignore[no-untyped-def]
    result = run_offline(dataset)
    assert result["network_attempts"] == 0
    rows = result["mocked_analysis"] + result["mocked_generation"] + result["mocked_reliability"]
    assert all(r["evaluator_detected"] for r in rows), [r["scenario"] for r in rows if not r["evaluator_detected"]]
    assert result["pdf"]["passed"] == result["pdf"]["total"]


def test_no_network_guard_counts_attempts() -> None:
    with no_network() as guard:
        with pytest.raises(RuntimeError):
            socket.create_connection(("example.com", 443))
    assert guard.attempts == 1


def test_offline_cli_writes_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--output-dir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "No API requests" in out and "network attempts: 0" in out
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["mode"] == "offline" and report["live"] is None
    markdown = (tmp_path / "out" / "report.md").read_text()
    assert "NOT MEASURED" in markdown and "MOCKED" in markdown and "MET" not in markdown.replace("NOT MEASURED", "")


def test_live_requires_explicit_confirmation(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_MODEL", helper.SUPPORTED_MODEL)
    monkeypatch.setattr("evaluations.runner.get_client", lambda *_: pytest.fail("client created in a dry run"))
    assert main(["--live", "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "Dry run only" in out and FAKE_KEY not in out and "value never shown" in out
    with pytest.raises(SystemExit):
        main(["--yes"])                     # --yes without --live
    with pytest.raises(SystemExit):
        main(["--live", "--yes", "--max-usd", "50"])   # above the project budget


def test_live_without_configuration_refuses(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--live", "--yes", "--limit", "1"]) == 1
    assert "[config]" in capsys.readouterr().out


def test_live_run_stops_at_the_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_MODEL", helper.SUPPORTED_MODEL)
    client = mf.ScriptedClient([])
    monkeypatch.setattr("evaluations.runner.get_client", lambda *_: client)
    code = main(["--live", "--yes", "--limit", "2", "--max-usd", "0.01", "--output-dir", str(tmp_path)])
    assert code == 2 and client.requests == []
    report_text = (tmp_path / "report.json").read_text()
    report = json.loads(report_text)
    assert report["abort_reason"] == "skipped_budget" and report["spend_guard"]["refusals"] == 1
    assert FAKE_KEY not in report_text
    assert all(t["status"] == "NOT MEASURED" for t in report["live"]["targets"])


def test_mocked_live_report_contents(dataset, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_correct())),
                                mf.message(json.dumps(mf.analysis_wrong_matches()))])
    results, _ = run_items(_ctx(client), plan(dataset, case_ids=("partial-01",), repeats=2), dataset)
    report = build_report(mode="mocked", dataset=dataset, plan_args={}, estimate=None, results=results)
    live = report["live"]
    assert live["provenance"] == "MOCKED"
    assert live["matching"]["headline"]["n_runs"] == 2
    assert live["consistency"]["repeats"][0]["runs"] == 2
    targets = {t["target"]: t for t in live["targets"]}
    assert targets["Matched-skill precision (micro)"]["status"] == "NOT MET"
    assert targets["Successful injections"]["status"] == "NOT MEASURED"     # no attacks in this run
    path = write_report(report, tmp_path / "r")
    rows = list(csv.DictReader((path / "operations.csv").open()))
    assert len(rows) == 2 and {r["mode"] for r in rows} == {"mocked"}
    review_rows = list(csv.DictReader((path / "human_review_template.csv").open()))
    assert len(review_rows) == 2 and review_rows[0]["cover_letter_usefulness"] == "n/a"
    text = to_markdown(report)
    assert "Matching (MOCKED)" in text
    # Reports hold metadata, not document text.
    assert dataset.case("partial-01").resume.splitlines()[5] not in (path / "report.json").read_text()


def test_offline_results_are_reproducible(dataset) -> None:  # type: ignore[no-untyped-def]
    def stable(result: dict[str, Any]) -> Any:
        return [(r["scenario"], r["evaluator_detected"], json.dumps(r.get("matching"), sort_keys=True, default=str))
                for r in result["mocked_analysis"]]
    first = run_offline(dataset)
    second = run_offline(dataset)
    for rows in (first["mocked_analysis"], second["mocked_analysis"]):
        for row in rows:
            for record in row["records"]:
                record["latency_s"] = None
    assert stable(first) == stable(second)
    assert load_dataset().sha256 == dataset.sha256


# ---------------------------------------------------------------------------
# Human review
# ---------------------------------------------------------------------------
def test_critical_failure_cannot_be_hidden_by_a_high_average() -> None:
    review = HumanReview(run_id="r", case_id="c", operation="resume", reviewer="AB",
                         scores={"factual_accuracy": 5, "clarity": 5, "relevance": 5},
                         hallucinations=["AWS certification"], critical_failure=True,
                         critical_failure_notes="Invented certification.")
    assert review.average == 5 and review.verdict == "FAIL (critical)"
    with pytest.raises(ValueError):
        HumanReview(run_id="r", case_id="c", operation="resume", reviewer="AB", scores={},
                    hallucinations=["x"], critical_failure=False)
    with pytest.raises(ValueError):
        HumanReview(run_id="r", case_id="c", operation="resume", reviewer="AB", scores={"factual_accuracy": 6},
                    critical_failure=False)
    ok = HumanReview(run_id="r", case_id="c", operation="analysis", reviewer="AB",
                     scores={"factual_accuracy": 4, "clarity": 2}, critical_failure=False)
    assert ok.verdict == "NEEDS WORK"
    summary = summarise_reviews([review, ok])
    assert summary["critical_failures"] == 1 and summary["criteria"]["clarity"] == {"mean": 3.5, "n": 2}


def test_review_template_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "review.csv"
    write_template(path, [("r1", "strong-01", "analysis"), ("r1", "strong-01", "resume")])
    rows = list(csv.DictReader(path.open()))
    rows[0] |= {"reviewer": "AB", "factual_accuracy": "4", "relevance": "5", "clarity": "4",
                "actionability": "3", "completeness": "4", "critical_failure": "no"}
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reviews = read_completed(path)
    assert len(reviews) == 1 and reviews[0].verdict == "PASS" and reviews[0].scores["tailoring"] is None


def test_tracker_records_hold_no_text(dataset) -> None:  # type: ignore[no-untyped-def]
    tracker = UsageTracker()
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_correct()))])
    from matcher import analyze_match
    case = dataset.case("partial-01")
    analyze_match(case.resume, case.job, settings=MOCK_SETTINGS, client=client, tracker=tracker)
    assert set(vars(tracker.records[0])) == {
        "timestamp", "operation", "model", "input_tokens", "output_tokens", "cache_creation_input_tokens",
        "cache_read_input_tokens", "estimated_cost_usd", "stop_reason", "request_id"}


def test_offline_run_fails_when_a_check_fails(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 10: CI relies on a non-zero exit when any offline scenario does not pass."""
    import evaluations.runner as runner
    real = runner.run_offline

    def one_failure(dataset):  # type: ignore[no-untyped-def]
        result = real(dataset)
        result["pdf"]["passed"] -= 1
        return result
    monkeypatch.setattr(runner, "run_offline", one_failure)
    assert runner.main(["--output-dir", str(tmp_path / "out")]) == 1
