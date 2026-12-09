# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Two-request resume generation (2026-12-07): partition, merge, partial failures, spending,
UI, exports, demo restrictions and evaluation reporting.

All offline: mocked clients only. No network, no paid calls.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import anthropic
import pytest

import helper
import ui_service as svc
from evaluations import mock_fixtures as mf
from evaluations.dataset import load_dataset
from evaluations.engine import Context, plan, run_items
from evaluations.offline import MOCK_SETTINGS
from evaluations.report import build_report, to_markdown
from helper import EXAMPLES_DIR, LLMAPIError, LLMInvalidOutputError, LLMTruncatedError, UsageTracker, load_example
from pdf_exporter import render_resume_pdf
from resume_formatter import build_sections, section_headings, to_plain_text
from resume_generator import (
    RESUME_PARTS,
    ResumeMergeError,
    generate_resume,
    merge_checks,
    merge_resume_parts,
    split_resume,
)
from schemas import (
    RESUME_PART_SECTIONS,
    RESUME_SHARED_LISTS,
    GeneratedResume,
    GenerationPreferences,
    ResumeAnalysis,
    ResumePartHistory,
    ResumePartProfile,
)
from tests.test_app import (
    analysed,
    approve_resume,
    generate,
    generation_replies,
    install_client,
    keys_of,
    new_app,
    offline,  # noqa: F401  (autouse: fake key, no real client)
    pdf_text_of,
)
from tests.test_helper import make_message

RESUME = load_example("sample_resume.txt")
JOB = load_example("sample_job.txt")
ANALYSIS = ResumeAnalysis.model_validate_json((EXAMPLES_DIR / "sample_analysis.json").read_text())
FULL: dict[str, Any] = json.loads((EXAMPLES_DIR / "sample_generated_resume.json").read_text())["resume"]
SETTINGS = helper.Settings(anthropic_api_key="sk-ant-test-not-real", anthropic_model="claude-sonnet-5-5")


def halves(data: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    return split_resume(copy.deepcopy(data or FULL))  # type: ignore[return-value]


def msg(data: dict[str, Any], **kw: int) -> anthropic.types.Message:
    return make_message(json.dumps(data), input_tokens=kw.get("input_tokens", 4_000),
                        output_tokens=kw.get("output_tokens", 1_500))


def run(*responses: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
    client = mf.ScriptedClient(responses)
    tracker = kwargs.pop("tracker", UsageTracker())
    return client, tracker, generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client,
                                            tracker=tracker, **kwargs)


def rejected() -> anthropic.BadRequestError:
    import httpx2
    body = {"type": "error", "error": {"type": "invalid_request_error",
                                       "message": "The compiled grammar is too large."}}
    response = httpx2.Response(400, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"),
                               headers={"request-id": "req_mock_part2"}, json=body)
    return anthropic.BadRequestError("Error code: 400", response=response, body=body)


# --- Partition -------------------------------------------------------------------------
def test_partition_covers_every_field_exactly_once() -> None:
    sections = [f for part in RESUME_PART_SECTIONS.values() for f in part]
    assert len(sections) == len(set(sections))
    assert set(sections) | set(RESUME_SHARED_LISTS) == set(GeneratedResume.model_fields)
    assert set(ResumePartProfile.model_fields) & set(ResumePartHistory.model_fields) == set(RESUME_SHARED_LISTS)


def test_shared_list_limits_always_fit_the_merged_resume() -> None:
    def limit(model: type, name: str) -> int:
        return next(m.max_length for m in model.model_fields[name].metadata if hasattr(m, "max_length"))
    for name in RESUME_SHARED_LISTS:
        assert limit(ResumePartProfile, name) + limit(ResumePartHistory, name) <= limit(GeneratedResume, name)


def test_evidence_requirements_are_unchanged_in_the_parts() -> None:
    """Each part reuses GeneratedResume's own field definitions (same types and evidence fields)."""
    for model in (ResumePartProfile, ResumePartHistory):
        for name, info in model.model_fields.items():
            if name not in RESUME_SHARED_LISTS:
                assert info.annotation == GeneratedResume.model_fields[name].annotation, name
                assert info.description == GeneratedResume.model_fields[name].description, name


# --- Both requests succeed ---------------------------------------------------------------
def test_both_requests_succeed_and_merge_is_lossless() -> None:
    profile, history = halves()
    client, tracker, result = run(msg(profile), msg(history))
    assert len(client.requests) == 2 and tracker.request_count == 2
    assert result.resume == GeneratedResume.model_validate(FULL)          # merge(split(x)) == x
    assert [r["output_config"]["format"]["schema"]["title"] for r in client.requests] == [
        "ResumePartProfile", "ResumePartHistory"]
    assert result.checks_at("unsupported") == [] and merge_checks(result.resume) == []


def test_fact_checks_run_on_the_complete_merged_resume() -> None:
    profile, history = halves()
    history["experience"][0]["employer"] = "Globex Robotics"               # invented, in part 2
    profile["headline"] = "Python developer with 12 years of experience"   # invented number, in part 1
    _, _, result = run(msg(profile), msg(history))
    locations = {c.location for c in result.needs_attention}
    assert "experience[0].employer" in locations and "headline" in locations


def test_unknown_optional_information_stays_unknown() -> None:
    profile, history = halves()
    profile["contact"].update(email="", phone="")
    profile["headline"] = ""
    history["experience"][0].update(location="", end_date="")
    _, _, result = run(msg(profile), msg(history))
    assert result.resume.contact.email is None and result.resume.headline is None
    assert result.resume.experience[0].end_date is None
    text = to_plain_text(build_sections(result.resume), section_headings(result.resume, "ats"), "ats")
    assert "None" not in text and "null" not in text


def test_missing_source_evidence_is_flagged_not_accepted() -> None:
    profile, history = halves()
    history["experience"][0]["bullets"][0]["source_quotes"] = []
    _, _, result = run(msg(profile), msg(history))
    check = next(c for c in result.fact_checks if c.location == "experience[0].bullets[0]")
    assert check.level == "needs_review" and "No source quote" in check.message


# --- Partial failures -----------------------------------------------------------------------
def test_first_request_failure_never_sends_the_second() -> None:
    client = mf.ScriptedClient([rejected()])
    tracker = UsageTracker()
    with pytest.raises(LLMAPIError) as info:
        generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client, tracker=tracker)
    assert len(client.requests) == 1 and tracker.request_count == 0
    assert info.value.generation_part == "profile" and info.value.generation_parts_completed == 0


def test_second_request_failure_returns_no_resume_and_keeps_billed_usage() -> None:
    profile, _ = halves()
    client = mf.ScriptedClient([msg(profile), rejected()])
    tracker = UsageTracker()
    with pytest.raises(LLMAPIError) as info:
        generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client, tracker=tracker)
    assert len(client.requests) == 2
    assert tracker.request_count == 1 and tracker.total_cost_usd > 0       # part 1 was billed
    assert info.value.generation_part == "history" and info.value.generation_parts_completed == 1
    assert info.value.details.request_id == "req_mock_part2"


def test_invalid_second_half_is_retried_once_then_fails() -> None:
    profile, history = halves()
    broken = dict(history)
    del broken["experience"]                                               # incomplete output
    client = mf.ScriptedClient([msg(profile), msg(broken), msg(broken)])
    tracker = UsageTracker()
    with pytest.raises(LLMInvalidOutputError) as info:
        generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client, tracker=tracker)
    assert len(client.requests) == 3 and tracker.request_count == 3       # 1 + (1 + 1 bounded retry)
    assert info.value.generation_part == "history"


def test_invalid_first_half_then_valid_retry_continues() -> None:
    profile, history = halves()
    client, tracker, result = run(make_message("{not json", input_tokens=4_000, output_tokens=10),
                                  msg(profile), msg(history))
    assert len(client.requests) == 3 and tracker.request_count == 3
    assert result.resume == GeneratedResume.model_validate(FULL)


def test_truncated_second_half_is_not_retried() -> None:
    profile, _ = halves()
    client = mf.ScriptedClient([msg(profile), mf.message('{"experience": [', stop_reason="max_tokens")])
    with pytest.raises(LLMTruncatedError):
        generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client, tracker=UsageTracker())
    assert len(client.requests) == 2


def test_successful_first_request_is_never_repeated() -> None:
    profile, _ = halves()
    client = mf.ScriptedClient([msg(profile), rejected()])
    with pytest.raises(LLMAPIError):
        generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client, tracker=UsageTracker())
    titles = [r["output_config"]["format"]["schema"]["title"] for r in client.requests]
    assert titles == ["ResumePartProfile", "ResumePartHistory"]


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings:UserWarning")  # model_construct bypasses validation on purpose
def test_merge_validation_failure_is_reported_without_content() -> None:
    profile, history = halves()
    bad = ResumePartProfile.model_construct(**{**profile, "skill_groups": [{"category": "", "skills": []}]})
    with pytest.raises(ResumeMergeError) as info:
        merge_resume_parts(bad, ResumePartHistory.model_validate(history))
    assert "could not be combined" in str(info.value) and "Python" not in str(info.value)


def test_repeated_warnings_from_both_parts_are_shown_once_and_changes_are_kept() -> None:
    # Q4 (TWO_REQUEST_SPLIT section 7): each request added the same healthcare caution.
    profile, history = halves()
    profile["warnings"] = ["The resume shows no healthcare experience; none was added.",
                           "Kept the original job titles."]
    history["warnings"] = ["the resume shows NO healthcare experience -- none was added",
                           "Scheduling experience is not in the resume."]
    change = {"section": "Skills", "change": "Reordered skills.", "reason": "Fictional."}
    profile["changes"] = [change]
    history["changes"] = [dict(change)]                 # identical changes are never filtered
    merged = merge_resume_parts(ResumePartProfile.model_validate(profile),
                                ResumePartHistory.model_validate(history))
    assert merged.warnings == ["The resume shows no healthcare experience; none was added.",
                               "Kept the original job titles.",
                               "Scheduling experience is not in the resume."]
    assert [c.change for c in merged.changes] == ["Reordered skills.", "Reordered skills."]


def test_different_warnings_are_never_merged() -> None:
    profile, history = halves()
    profile["warnings"] = ["No healthcare experience in the resume."]
    history["warnings"] = ["No healthcare experience in the job description."]
    merged = merge_resume_parts(ResumePartProfile.model_validate(profile),
                                ResumePartHistory.model_validate(history))
    assert len(merged.warnings) == 2


# --- Duplicates and contradictions ------------------------------------------------------------
def test_duplicate_and_conflicting_content_is_flagged_never_edited() -> None:
    data = copy.deepcopy(FULL)
    bullet = data["experience"][0]["bullets"][0]
    data["achievements"] = [copy.deepcopy(bullet)]                                 # same text twice
    data["additional_sections"] = [{"heading": "Experience", "items": [
        {"text": "Mentored new interns.", "source_quotes": []}]}]                  # duplicate section
    second = copy.deepcopy(data["experience"][0])
    second["start_date"] = "January 2020"                                          # same role, other dates
    data["experience"].append(second)
    resume = GeneratedResume.model_validate(data)
    before = resume.model_dump()
    checks = merge_checks(resume)
    messages = " ".join(c.message for c in checks)
    assert all(c.category == "merge" and c.level == "needs_review" for c in checks)
    assert "also appears at experience[0].bullets[0]" in messages
    assert "repeats a standard resume section" in messages
    assert "different dates" in messages
    assert resume.model_dump() == before


def test_merge_checks_reach_the_generation_result() -> None:
    profile, history = halves()
    history["achievements"] = [copy.deepcopy(history["experience"][0]["bullets"][0])]
    _, _, result = run(msg(profile), msg(history))
    assert any(c.category == "merge" for c in result.needs_attention)


# --- Spending ------------------------------------------------------------------------------
def test_budget_is_checked_before_each_request_and_stops_between_them() -> None:
    profile, history = halves()
    seen: list[tuple[str, float]] = []

    class Stop(Exception):
        pass

    def before(part, used: float) -> None:  # type: ignore[no-untyped-def]
        seen.append((part.name, used))
        if part.name == "history":
            raise Stop

    client = mf.ScriptedClient([msg(profile), msg(history)])
    tracker = UsageTracker()
    with pytest.raises(Stop) as info:
        generate_resume(RESUME, JOB, ANALYSIS, settings=SETTINGS, client=client, tracker=tracker,
                        before_request=before)
    assert [name for name, _ in seen] == ["profile", "history"]
    assert seen[0][1] == 0 and seen[1][1] == pytest.approx(tracker.total_cost_usd) and seen[1][1] > 0
    assert len(client.requests) == 1                                     # nothing sent after the stop
    assert info.value.generation_parts_completed == 1


def test_service_stops_between_requests_when_the_session_limit_would_be_crossed(
        monkeypatch: pytest.MonkeyPatch) -> None:
    profile, _ = halves()
    client = install_client(msg(profile))
    monkeypatch.setattr(svc, "part_worst_usd", lambda name, *_: 0.01 if name == "profile" else 50.0)
    monkeypatch.setattr(svc, "estimate_generation", lambda *_: svc.Estimate("resume", 1, 0.01, 0.02))
    outcome = svc.run_live_generation(RESUME, JOB, _analysis_run(), GenerationPreferences(), SETTINGS)
    assert outcome.run is None and outcome.error.title == "Session spending limit reached"
    assert "first of the two generation requests had completed" in outcome.error.message
    assert client.messages.create.call_count == 1 and len(outcome.usage) == 1


def test_service_partial_failure_returns_usage_and_no_resume() -> None:
    profile, _ = halves()
    install_client(msg(profile), rejected())
    outcome = svc.run_live_generation(RESUME, JOB, _analysis_run(), GenerationPreferences(), SETTINGS)
    assert outcome.run is None and len(outcome.usage) == 1
    assert "compiled grammar is too large" in outcome.error.message
    assert "no resume is shown" in outcome.error.message


def _analysis_run() -> svc.AnalysisRun:
    from datetime import datetime, timezone

    from schemas import MatchResult
    result = MatchResult(analysis=ANALYSIS, evidence_issues=[])
    return svc.AnalysisRun(result=result, fingerprint=svc.fingerprint(RESUME, JOB), is_demo=False, usage=(),
                           model="claude-sonnet-5-5", completed_at=datetime.now(timezone.utc))


# --- Streamlit: reruns, sessions, approval, exports, demo -------------------------------------
def test_reruns_never_resend_either_request() -> None:
    at, client = analysed(*generation_replies())
    at = generate(at)
    for _ in range(3):
        at.run()
    assert client.messages.create.call_count == 3           # analysis + profile + history, once
    assert len(at.session_state["generation_usage"]) == 2


def test_partial_failure_keeps_the_previous_approved_resume() -> None:
    profile, _ = halves()
    at, client = analysed(*generation_replies(), msg(profile), rejected())
    at = approve_resume(generate(at))
    approved = at.session_state["gen_approved_hash"]
    previous = at.session_state["generation_run"]
    at.checkbox(key="gen_confirm_regenerate").check().run()
    at = generate(at)
    assert not at.exception and client.messages.create.call_count == 5
    assert at.session_state["generation_run"] is previous                # no incomplete resume shown
    assert at.session_state["gen_approved_hash"] == approved             # approval untouched
    assert at.session_state["gen_error"] is not None
    assert len(at.session_state["generation_usage"]) == 3                # 2 + the billed profile half


def test_partial_failure_usage_stays_in_its_own_session() -> None:
    profile, _ = halves()
    at, _ = analysed(msg(profile), rejected())
    at = generate(at)
    other = new_app()
    assert len(at.session_state["generation_usage"]) == 1
    assert other.session_state["generation_usage"] == [] and other.session_state["gen_error"] is None


def test_edit_after_two_request_generation_invalidates_approval() -> None:
    at, _ = analysed(*generation_replies())
    at = approve_resume(generate(at))
    assert at.session_state["gen_approved_hash"] is not None
    at.text_area(key="gen_edit_summary").set_value("Edited summary.").run()
    assert at.session_state["gen_approved_hash"] is None


def test_merged_resume_exports_exactly_like_the_one_request_resume() -> None:
    profile, history = halves()
    _, _, result = run(msg(profile), msg(history))
    original = GeneratedResume.model_validate(FULL)
    for style in ("ats", "modern", "graduate"):
        merged_sections, original_sections = build_sections(result.resume), build_sections(original)
        assert merged_sections == original_sections
        headings = section_headings(result.resume, style)
        assert to_plain_text(merged_sections, headings, style) == to_plain_text(
            original_sections, section_headings(original, style), style)
        assert pdf_text_of(render_resume_pdf(merged_sections, headings, style).data) == pdf_text_of(
            render_resume_pdf(original_sections, headings, style).data)


def test_live_two_request_resume_can_be_approved_and_downloaded() -> None:
    at, _ = analysed(*generation_replies())
    at = approve_resume(generate(at))
    assert keys_of(at, "download_button") == ["download_resume_txt"]
    at = at.button(key="prepare_resume_pdf").click().run()
    assert not at.exception and at.session_state["resume_pdf"].data.startswith(b"%PDF-")
    assert "download_resume_pdf" in keys_of(at, "download_button")


def test_demo_mode_never_starts_either_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESUMEAI_MODE", "demo")
    called: list[str] = []
    monkeypatch.setattr(svc, "generate_resume", lambda *a, **k: called.append("x"))
    outcome = svc.run_live_generation(RESUME, JOB, _analysis_run(), GenerationPreferences(), SETTINGS)
    assert outcome.run is None and outcome.error.title == "Live AI is switched off"
    assert called == [] and outcome.usage == ()


# --- Estimates and evaluation reporting --------------------------------------------------------
def test_estimates_count_two_requests() -> None:
    from cost_estimates import CONFIGS, estimate, estimate_input_tokens, estimate_part_input_tokens
    assert CONFIGS["resume"].requests == 2 and CONFIGS["analysis"].requests == 1
    total = estimate_input_tokens("resume", RESUME, JOB)
    parts = sum(estimate_part_input_tokens(p.name, RESUME, JOB) for p in RESUME_PARTS)
    assert abs(total - parts) <= len(RESUME_PARTS)                       # rounding only
    assert estimate("resume", total, helper.Pricing()).worst_usd > 0


def test_dry_run_plan_counts_four_requests_for_the_full_workflow() -> None:
    from evaluations.engine import estimate_plan
    dataset = load_dataset()
    totals = estimate_plan(plan(dataset, case_ids=("strong-01",), operations=("cover_letter",)), helper.Pricing())
    assert totals["requests_typical"] == 4 and totals["requests_max"] == 8
    assert totals["by_operation"]["resume"]["requests"] == 2


def test_report_when_only_the_first_subrequest_succeeds() -> None:
    dataset = load_dataset()
    profile, _ = split_resume(mf.resume_demo())
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_correct())),
                                mf.message(json.dumps(profile)), rejected()])
    ctx = Context(settings=MOCK_SETTINGS, client_factory=lambda _i, _o: client, mode="mocked")
    results, abort = run_items(ctx, plan(dataset, case_ids=("partial-01",), operations=("cover_letter",)), dataset)
    assert abort is None and len(client.requests) == 3                   # letter never sent
    record = next(r for r in results[0].records if r.operation == "resume")
    assert (record.status, record.failed_part, record.parts_completed, record.requests) == (
        "failure", "history", 1, 1)
    assert record.estimated_cost_usd > 0 and record.rejected
    report = build_report(mode="mocked", dataset=dataset, plan_args={}, estimate=None, results=results)
    resume = report["live"]["generation"]["summary"]["resume"]
    assert (resume["attempted"], resume["rejected"], resume["evaluated"], resume["status"]) == (
        1, 1, 0, "NOT MEASURED")
    assert report["live"]["generation"]["summary"]["cover_letter"]["not_run"] == 1
    markdown = to_markdown(report)
    assert "| history | 1 |" in markdown and "req_mock_part2" in markdown


def test_evaluation_budget_guard_stops_between_the_two_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluations import engine
    from evaluations.costs import SpendGuard
    dataset = load_dataset()
    profile, _ = split_resume(mf.resume_demo())
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_correct())), mf.message(json.dumps(profile))])
    monkeypatch.setattr(engine, "part_worst_usd", lambda name, *_: 0.0 if name == "profile" else 99.0)
    ctx = Context(settings=MOCK_SETTINGS, client_factory=lambda _i, _o: client, mode="mocked",
                  guard=SpendGuard(5.0))
    results, abort = run_items(ctx, plan(dataset, case_ids=("partial-01",), operations=("resume",)), dataset)
    assert abort == "skipped_budget" and len(client.requests) == 2      # analysis + profile only
    record = next(r for r in results[0].records if r.operation == "resume")
    assert (record.failed_part, record.parts_completed, record.requests) == ("history", 1, 1)
    assert record.estimated_cost_usd > 0                                  # billed part 1 still counted


# --- Retry accounting (live run 2026-12-07 found "retries=1" for a clean two-part resume) ---------
def _resume_record(responses: list[Any]):  # type: ignore[no-untyped-def]
    dataset = load_dataset()
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_correct())), *responses])
    ctx = Context(settings=MOCK_SETTINGS, client_factory=lambda _i, _o: client, mode="mocked")
    results, _ = run_items(ctx, plan(dataset, case_ids=("partial-01",), operations=("resume",)), dataset)
    return next(r for r in results[0].records if r.operation == "resume")


def test_two_part_resume_without_retries_reports_zero_retries() -> None:
    record = _resume_record(mf.resume_messages(mf.resume_demo()))
    assert (record.status, record.requests, record.retries) == ("success", 2, 0)


def test_a_real_validation_retry_is_still_counted() -> None:
    profile, history = mf.resume_messages(mf.resume_demo())
    record = _resume_record([mf.message("{not json"), profile, history])
    assert (record.status, record.requests, record.retries) == ("success", 3, 1)


def test_partial_failure_is_not_counted_as_a_retry() -> None:
    profile, _ = mf.resume_messages(mf.resume_demo())
    record = _resume_record([profile, rejected()])
    assert (record.requests, record.retries, record.failed_part) == (1, 0, "history")


# --- Per-request records for successful runs too (Q5, TWO_REQUEST_SPLIT section 7) ---------------
def _with_request_id(message: anthropic.types.Message, request_id: str) -> anthropic.types.Message:
    message._request_id = request_id  # what the SDK sets from the response header
    return message


def test_successful_resume_keeps_one_metadata_row_per_request() -> None:
    profile, history = mf.resume_messages(mf.resume_demo())
    record = _resume_record([_with_request_id(profile, "req_mock_1"), _with_request_id(history, "req_mock_2")])
    rows = record.request_records
    assert [(r["part"], r["attempt"], r["request_id"], r["stop_reason"]) for r in rows] == [
        ("profile", 1, "req_mock_1", "end_turn"), ("history", 1, "req_mock_2", "end_turn")]
    assert sum(r["input_tokens"] for r in rows) == record.input_tokens
    assert sum(r["output_tokens"] for r in rows) == record.output_tokens
    assert round(sum(r["estimated_cost_usd"] for r in rows), 6) == record.estimated_cost_usd
    assert all(r["latency_s"] is None for r in rows)        # only measured per operation
    assert set(rows[0]) == {"part", "attempt", "input_tokens", "output_tokens", "estimated_cost_usd",
                            "latency_s", "stop_reason", "request_id"}   # metadata only, no text


def test_validation_retry_row_is_attempt_two_of_its_part() -> None:
    profile, history = mf.resume_messages(mf.resume_demo())
    record = _resume_record([mf.message("{not json"), profile, history])
    assert [(r["part"], r["attempt"]) for r in record.request_records] == [
        ("profile", 1), ("profile", 2), ("history", 1)]


def test_single_request_operation_row_and_report_contain_no_document_text() -> None:
    dataset = load_dataset()
    client = mf.ScriptedClient([mf.message(json.dumps(mf.analysis_correct()))])
    ctx = Context(settings=MOCK_SETTINGS, client_factory=lambda _i, _o: client, mode="mocked")
    results, _ = run_items(ctx, plan(dataset, case_ids=("partial-01",), operations=("analysis",)), dataset)
    record = results[0].records[0]
    assert record.status == "success" and len(record.request_records) == 1
    row = record.request_records[0]
    assert row["part"] == "analysis" and row["attempt"] == 1 and row["latency_s"] == record.latency_s
    report = build_report(mode="mocked", dataset=dataset, plan_args={}, estimate=None, results=results)
    dumped = json.dumps(report, default=str)
    assert '"request_records"' in dumped
    case = dataset.case("partial-01")
    for line in (case.resume.splitlines()[0], case.job.splitlines()[0], mf.analysis_correct()["summary"]):
        assert line not in dumped
