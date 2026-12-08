# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""The workflow assistant answers only from session data and never invents numbers."""

from __future__ import annotations

import re

import pytest

import ui_assistant as ua
import ui_service as svc


def demo_context(**overrides: object) -> ua.AssistantContext:
    values: dict[str, object] = {"live": False, "configured": False, "has_documents": True,
                                 "result": svc.load_demo_run().result}
    values.update(overrides)
    return ua.AssistantContext(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("action", list(ua.ACTIONS))
def test_no_scores_or_counts_before_an_analysis(action: str) -> None:
    ctx = ua.AssistantContext(live=False, configured=False, has_documents=False, result=None)
    text = ua.reply(action, ctx) + ua.welcome(ctx)
    assert not re.search(r"\d+ / 100", text)


def test_score_explanation_matches_the_python_score() -> None:
    ctx = demo_context()
    text = ua.reply("score", ctx)
    assert f"**{ctx.result.final_score} / 100**" in text  # type: ignore[union-attr]
    assert "not an employer's ATS score" in text


def test_missing_skills_are_listed_and_escaped() -> None:
    ctx = demo_context()
    text = ua.reply("missing", ctx)
    for item in ctx.result.analysis.missing_skills:  # type: ignore[union-attr]
        assert svc.escape_markdown(item.skill) in text
    assert "not that you lack it" in text


def test_workflow_steps_follow_session_state() -> None:
    empty = ua.AssistantContext(live=True, configured=True, has_documents=False, result=None)
    assert [done for *_, done in ua.workflow_steps(empty)] == [False] * 5
    assert ua.next_step(empty) == ("Add documents", "job-match")
    approved = demo_context(resume=ua.DocStatus(exists=True, approved=True))
    assert ua.next_step(approved) == ("Approve cover letter", "letter")


def test_every_action_opens_a_known_view() -> None:
    assert all(view in ua.VIEWS for *_, view in ua.ACTIONS.values())
