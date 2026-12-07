# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Application mode (Phase 10): public demo (default) or private live mode.

    RESUMEAI_MODE unset / empty / "demo"  -> public demo: no AI requests, no PDF uploads
    RESUMEAI_MODE = "live"                -> private live mode (API key still required)
    anything else                         -> public demo, plus a configuration problem

The mode is read from the server's environment (or the local, git-ignored .env file)
on every call. Nothing a browser sends - widgets, URL parameters, cookies - can change
it, so a visitor of a public deployment cannot switch paid requests on.

Private live mode also has a per-browser-session spending limit, estimated client-side:

    RESUMEAI_SESSION_BUDGET_USD   default 1.00, must be > 0 and <= 5.00

That limit is checked before every paid request. It is an estimate, not a billing cap:
set a spend limit in the Anthropic Console as the real backstop.

Source-code link (AGPL-3.0 section 13), shown on every page in both modes:

    RESUMEAI_SOURCE_URL   an https:// URL of the public repository; overrides DEFAULT_SOURCE_URL
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

from dotenv import dotenv_values

import helper

AppMode = Literal["demo", "live"]
MODE_VARIABLE = "RESUMEAI_MODE"
BUDGET_VARIABLE = "RESUMEAI_SESSION_BUDGET_USD"
DEFAULT_SESSION_BUDGET_USD = 1.00
MAX_SESSION_BUDGET_USD = 5.00
PDF_ISOLATION_VARIABLE = "RESUMEAI_PDF_ISOLATION"   # "off" disables the worker (not recommended)
SOURCE_URL_VARIABLE = "RESUMEAI_SOURCE_URL"
# The public repository (AGPL section 13 "Source code" link). RESUMEAI_SOURCE_URL overrides it.
DEFAULT_SOURCE_URL = "https://github.com/Chakri104/ResumeAI"
LICENCE_NAME = "AGPL-3.0-or-later"
COPYRIGHT_NOTICE = "Copyright (C) 2026 the ResumeAI author"
# Strict on purpose: the URL is rendered as a Markdown link, so only plain URL characters pass.
_SOURCE_URL_PATTERN = re.compile(r"https://[A-Za-z0-9.-]+(?::\d+)?(?:/[A-Za-z0-9._~/-]*)?")


@dataclass(frozen=True)
class ModeConfig:
    mode: AppMode
    session_budget_usd: float
    problems: tuple[str, ...]      # names variables only, never values of secrets
    pdf_isolation: bool = True
    source_url: str | None = None  # validated public repository URL, or None if not configured

    @property
    def is_live(self) -> bool:
        return self.mode == "live" and not self.problems

    @property
    def is_demo(self) -> bool:
        return self.mode == "demo"


def _env_file_values() -> dict[str, str | None]:
    """Values from the local, git-ignored .env (absent when hosted).

    Read WITHOUT exporting them (dotenv_values, not load_dotenv): only the RESUMEAI_* settings
    below are used, so in demo mode the API key in .env never enters the process
    environment. Live mode loads it later through helper.load_settings().
    """
    return dotenv_values(helper.PROJECT_ROOT / ".env")


def _setting(name: str, file_values: dict[str, str | None]) -> str:
    """The real environment wins over .env (the same precedence as load_dotenv)."""
    value = os.getenv(name)
    if value is None:
        value = file_values.get(name)
    return value or ""


def load_mode_config() -> ModeConfig:
    """Read the mode from the environment. Fails safe: any doubt means demo mode."""
    file_values = _env_file_values()
    raw = _setting(MODE_VARIABLE, file_values).strip().casefold()
    problems: list[str] = []
    if raw in ("", "demo"):
        mode: AppMode = "demo"
    elif raw == "live":
        mode = "live"
    else:
        mode = "demo"
        problems.append(f"{MODE_VARIABLE} must be 'demo' or 'live'; using the public demo.")

    budget = DEFAULT_SESSION_BUDGET_USD
    budget_problems: list[str] = []
    raw_budget = _setting(BUDGET_VARIABLE, file_values).strip()
    if raw_budget:
        try:
            budget = float(raw_budget)
        except ValueError:
            budget = 0.0
        if not 0 < budget <= MAX_SESSION_BUDGET_USD:
            budget_problems.append(f"{BUDGET_VARIABLE} must be a number above 0 and at most "
                            f"{MAX_SESSION_BUDGET_USD:.2f}.")
            budget = DEFAULT_SESSION_BUDGET_USD
    isolation = (_setting(PDF_ISOLATION_VARIABLE, file_values) or "on").strip().casefold() != "off"
    # A bad budget blocks live mode (fail safe); in demo mode it changes nothing.
    if mode == "live":
        problems += budget_problems
    return ModeConfig(mode=mode, session_budget_usd=budget, problems=tuple(problems),
                      pdf_isolation=isolation, source_url=source_url(file_values))


def source_url(file_values: dict[str, str | None] | None = None) -> str | None:
    """The repository URL to show, or None. Invalid values are ignored, never rendered."""
    raw = (_setting(SOURCE_URL_VARIABLE, file_values or {}) or DEFAULT_SOURCE_URL).strip()
    return raw if _SOURCE_URL_PATTERN.fullmatch(raw) else None


DEMO_REASON = (
    "Live AI is switched off in this public demo, so nothing is sent to Anthropic and no cost "
    "is incurred. Run ResumeAI privately with RESUMEAI_MODE=live and your own API key to use it."
)
