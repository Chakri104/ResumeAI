# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Shared test configuration (Phase 10).

* The real .env (and any API key in it) is never read: helper.load_dotenv is disabled.
* Tests written in Phases 1-9 exercise the PRIVATE LIVE mode (with mocked clients), so it
  is enabled here by default. Mode tests (tests/test_modes.py) remove or override this to
  prove that the PUBLIC DEMO default never sends a request.
"""

from __future__ import annotations

import pytest

import app_mode
import helper


@pytest.fixture(autouse=True)
def _private_live_mode_and_no_real_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helper, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_mode, "_env_file_values", lambda: {})   # never read the real .env
    monkeypatch.setenv("RESUMEAI_MODE", "live")
    monkeypatch.delenv("RESUMEAI_SESSION_BUDGET_USD", raising=False)
    monkeypatch.delenv("RESUMEAI_PDF_ISOLATION", raising=False)
    monkeypatch.delenv("RESUMEAI_SOURCE_URL", raising=False)
    # Phase 11 step 2: no test may reach a real usage-ledger database by accident.
    monkeypatch.delenv("RESUMEAI_DATABASE_URL", raising=False)
    monkeypatch.delenv("RESUMEAI_USER_HASH_KEY", raising=False)
    monkeypatch.delenv("RESUMEAI_USER_DAILY_LIMIT_USD", raising=False)
    monkeypatch.delenv("RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD", raising=False)
    # Phase 11 step 3: privacy notice settings come only from each test.
    monkeypatch.delenv("RESUMEAI_PRIVACY_CONTACT", raising=False)
    monkeypatch.delenv("RESUMEAI_DATA_REGION", raising=False)
