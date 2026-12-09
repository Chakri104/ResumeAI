# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Application mode: public demo (default), private live mode, or invite-only beta.

    RESUMEAI_MODE unset / empty / "demo"  -> public demo: no AI requests, no PDF uploads
    RESUMEAI_MODE = "live"                -> private live mode (API key still required)
    RESUMEAI_MODE = "beta"                -> invite-only beta (Phase 11): everyone gets the public
                                             demo, except a signed-in visitor whose VERIFIED email
                                             is on the invite list, who gets live mode
    anything else                         -> public demo, plus a configuration problem

Invite list (beta only), from the server environment like everything else here:

    RESUMEAI_BETA_EMAILS   comma- or whitespace-separated email addresses (case-insensitive)

The visitor's identity comes from Streamlit's OpenID Connect sign-in (st.user), which the app
turns into a `Viewer` and passes to `effective_config`. A browser cannot forge it: the identity
cookie is signed with the server's cookie secret.

The mode is read from the server's environment (or the local, git-ignored .env file)
on every call. Nothing a browser sends - widgets, URL parameters, cookies - can change
it, so a visitor of a public deployment cannot switch paid requests on.

Private live mode also has a per-browser-session spending limit, estimated client-side:

    RESUMEAI_SESSION_BUDGET_USD   default 1.00, must be > 0 and <= 5.00

That limit is checked before every paid request. It is an estimate, not a billing cap:
set a spend limit in the Anthropic Console as the real backstop.

Persistent spending limits (beta only, Phase 11 step 2; enforced in Postgres by usage_limits.py):

    RESUMEAI_USER_DAILY_LIMIT_USD       default 1.00, per invited user per UTC day, > 0 and <= 100
    RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD   default 8.00, all users together per UTC month, > 0 and <= 100
    RESUMEAI_DATABASE_URL               Postgres connection string (required for beta; a secret)
    RESUMEAI_USER_HASH_KEY              HMAC key for pseudonymising emails (required for beta, >= 32
                                        characters; a secret)

The two secrets are only checked for presence here; they are never stored in ModeConfig or
named with their values in any problem text. usage_limits reads them at use time.

Privacy notice (beta only, Phase 11 step 3; shown by privacy_notice.py):

    RESUMEAI_PRIVACY_CONTACT   the operator's email for privacy requests and grievances (required for
                               beta). Published in the notice, so unlike the secrets it IS kept in
                               ModeConfig.
    RESUMEAI_DATA_REGION       optional label for where the database is hosted, e.g.
                               "AWS US East (Ohio)" (letters, digits, spaces and ().,- only; max 60)

Source-code link (AGPL-3.0 section 13), shown on every page in both modes:

    RESUMEAI_SOURCE_URL   an https:// URL of the public repository; overrides DEFAULT_SOURCE_URL
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from typing import Literal

from dotenv import dotenv_values

import helper

AppMode = Literal["demo", "live"]
Deployment = Literal["demo", "live", "beta"]
MODE_VARIABLE = "RESUMEAI_MODE"
BETA_EMAILS_VARIABLE = "RESUMEAI_BETA_EMAILS"
BUDGET_VARIABLE = "RESUMEAI_SESSION_BUDGET_USD"
DEFAULT_SESSION_BUDGET_USD = 1.00
MAX_SESSION_BUDGET_USD = 5.00
PDF_ISOLATION_VARIABLE = "RESUMEAI_PDF_ISOLATION"   # "off" disables the worker (not recommended)
SOURCE_URL_VARIABLE = "RESUMEAI_SOURCE_URL"
# The public repository (AGPL section 13 "Source code" link). RESUMEAI_SOURCE_URL overrides it.
USER_DAILY_LIMIT_VARIABLE = "RESUMEAI_USER_DAILY_LIMIT_USD"
GLOBAL_MONTHLY_LIMIT_VARIABLE = "RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD"
DEFAULT_USER_DAILY_LIMIT_USD = 1.00
DEFAULT_GLOBAL_MONTHLY_LIMIT_USD = 8.00
MAX_PERSISTENT_LIMIT_USD = 100.00
DATABASE_URL_VARIABLE = "RESUMEAI_DATABASE_URL"     # secret: never stored or shown
USER_HASH_KEY_VARIABLE = "RESUMEAI_USER_HASH_KEY"   # secret: never stored or shown
MIN_USER_HASH_KEY_CHARS = 32
PRIVACY_CONTACT_VARIABLE = "RESUMEAI_PRIVACY_CONTACT"   # published in the privacy notice
DATA_REGION_VARIABLE = "RESUMEAI_DATA_REGION"           # optional, published in the privacy notice
MAX_CONTACT_CHARS = 254
DEFAULT_SOURCE_URL = "https://github.com/Chakri104/ResumeAI"
LICENCE_NAME = "AGPL-3.0-or-later"
COPYRIGHT_NOTICE = "Copyright (C) 2026 the ResumeAI author"
# Strict on purpose: the URL is rendered as a Markdown link, so only plain URL characters pass.
_EMAIL_PATTERN = re.compile(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+")
# Stricter than the invite-list pattern: the contact is published, so only plain address characters.
_CONTACT_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_DATA_REGION_PATTERN = re.compile(r"[A-Za-z0-9 ().,-]{1,60}")
_SOURCE_URL_PATTERN = re.compile(r"https://[A-Za-z0-9.-]+(?::\d+)?(?:/[A-Za-z0-9._~/-]*)?")


@dataclass(frozen=True)
class Viewer:
    """Who is using this browser session, as reported by the sign-in provider."""
    email: str | None = None
    email_verified: bool = False

    @property
    def signed_in(self) -> bool:
        return self.email is not None


ANONYMOUS = Viewer()


@dataclass(frozen=True)
class ModeConfig:
    mode: AppMode                  # what THIS session gets: "demo" or "live"
    session_budget_usd: float
    problems: tuple[str, ...]      # names variables only, never values of secrets
    pdf_isolation: bool = True
    source_url: str | None = None  # validated public repository URL, or None if not configured
    deployment: Deployment = "demo"            # the server's RESUMEAI_MODE
    beta_emails: frozenset[str] = frozenset()  # invite list (beta only); never shown to visitors
    viewer: Viewer = ANONYMOUS
    user_daily_limit_usd: float = DEFAULT_USER_DAILY_LIMIT_USD        # beta, persistent (Postgres)
    global_monthly_limit_usd: float = DEFAULT_GLOBAL_MONTHLY_LIMIT_USD  # beta, persistent (Postgres)
    privacy_contact: str | None = None   # beta: the operator's published privacy contact (validated)
    data_region: str | None = None       # beta: optional published database region label (validated)

    @property
    def is_beta(self) -> bool:
        return self.deployment == "beta"

    @property
    def invited(self) -> bool:
        """True when this session's viewer may use live AI in the beta."""
        return self.is_beta and is_invited(self.viewer, self.beta_emails)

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
        mode: Deployment = "demo"
    elif raw == "live":
        mode = "live"
    elif raw == "beta":
        mode = "beta"
    else:
        mode = "demo"
        problems.append(f"{MODE_VARIABLE} must be 'demo', 'live' or 'beta'; using the public demo.")

    budget_problems: list[str] = []
    budget = _money_setting(BUDGET_VARIABLE, DEFAULT_SESSION_BUDGET_USD, MAX_SESSION_BUDGET_USD,
                            file_values, budget_problems)
    limit_problems: list[str] = []
    daily = _money_setting(USER_DAILY_LIMIT_VARIABLE, DEFAULT_USER_DAILY_LIMIT_USD,
                           MAX_PERSISTENT_LIMIT_USD, file_values, limit_problems)
    monthly = _money_setting(GLOBAL_MONTHLY_LIMIT_VARIABLE, DEFAULT_GLOBAL_MONTHLY_LIMIT_USD,
                             MAX_PERSISTENT_LIMIT_USD, file_values, limit_problems)
    isolation = (_setting(PDF_ISOLATION_VARIABLE, file_values) or "on").strip().casefold() != "off"
    # A bad budget blocks live mode (fail safe); in demo mode it changes nothing.
    if mode in ("live", "beta"):
        problems += budget_problems
    beta_emails = parse_emails(_setting(BETA_EMAILS_VARIABLE, file_values))
    if mode == "beta" and not beta_emails:
        problems.append(f"{BETA_EMAILS_VARIABLE} is empty: nobody is invited, so every visitor "
                        "gets the public demo.")
    if mode == "beta":
        # Persistent limits are required for a beta: without them invited users are blocked (fail closed).
        problems += limit_problems
        problems += beta_storage_problems(file_values)
    contact, region, privacy_problems = privacy_settings(file_values)
    if mode == "beta":
        # Without a privacy contact the notice is incomplete, so invited users are blocked.
        problems += privacy_problems
    # The base config is never live for a beta deployment: effective_config() decides per viewer.
    return ModeConfig(mode="live" if mode == "live" else "demo", session_budget_usd=budget,
                      problems=tuple(problems), pdf_isolation=isolation,
                      source_url=source_url(file_values), deployment=mode,
                      beta_emails=beta_emails if mode == "beta" else frozenset(),
                      user_daily_limit_usd=daily, global_monthly_limit_usd=monthly,
                      privacy_contact=contact if mode == "beta" else None,
                      data_region=region if mode == "beta" else None)


def _money_setting(name: str, default: float, maximum: float, file_values: dict[str, str | None],
                   problems: list[str]) -> float:
    """A USD amount in (0, maximum]; an invalid value adds a problem and keeps the default."""
    raw = _setting(name, file_values).strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not 0 < value <= maximum:   # also rejects nan and inf
        problems.append(f"{name} must be a number above 0 and at most {maximum:.2f}.")
        return default
    return value


def beta_storage_problems(file_values: dict[str, str | None] | None = None) -> list[str]:
    """Missing/invalid secrets for the persistent limits. Names variables only, never values."""
    values = _env_file_values() if file_values is None else file_values
    problems: list[str] = []
    if not _setting(DATABASE_URL_VARIABLE, values).strip():
        problems.append(f"{DATABASE_URL_VARIABLE} is not set: the persistent spending limits cannot "
                        "be checked, so live AI stays off.")
    if len(_setting(USER_HASH_KEY_VARIABLE, values).strip()) < MIN_USER_HASH_KEY_CHARS:
        problems.append(f"{USER_HASH_KEY_VARIABLE} must be at least {MIN_USER_HASH_KEY_CHARS} characters: "
                        "the persistent spending limits cannot be checked, so live AI stays off.")
    return problems


def privacy_settings(file_values: dict[str, str | None]) -> tuple[str | None, str | None, list[str]]:
    """(contact, data_region, problems). Invalid values are dropped, never shown, and named in a problem."""
    problems: list[str] = []
    raw_contact = _setting(PRIVACY_CONTACT_VARIABLE, file_values).strip()
    contact: str | None = raw_contact
    if not raw_contact:
        contact = None
        problems.append(f"{PRIVACY_CONTACT_VARIABLE} is not set: the privacy notice needs a contact "
                        "address, so live AI stays off.")
    elif len(raw_contact) > MAX_CONTACT_CHARS or not _CONTACT_PATTERN.fullmatch(raw_contact):
        contact = None
        problems.append(f"{PRIVACY_CONTACT_VARIABLE} must be one email address: the privacy notice needs "
                        "a contact address, so live AI stays off.")
    raw_region = _setting(DATA_REGION_VARIABLE, file_values).strip()
    region: str | None = raw_region or None
    if raw_region and not _DATA_REGION_PATTERN.fullmatch(raw_region):
        region = None
        problems.append(f"{DATA_REGION_VARIABLE} may contain only letters, digits, spaces and ( ) . , - "
                        "(at most 60 characters).")
    return contact, region, problems


def database_url() -> str:
    """The Postgres connection string, read at use time. A secret: never store, log or show it."""
    return _setting(DATABASE_URL_VARIABLE, _env_file_values()).strip()


def user_hash_key() -> bytes:
    """The HMAC key for pseudonymising emails, read at use time. A secret: never store or show it."""
    return _setting(USER_HASH_KEY_VARIABLE, _env_file_values()).strip().encode("utf-8")


def is_single_email(raw: str) -> bool:
    """True if `raw` (already stripped) is exactly one plausible email address."""
    return bool(_EMAIL_PATTERN.fullmatch(raw))


def parse_emails(raw: str) -> frozenset[str]:
    """The invite list: addresses split on commas/whitespace, case-folded; junk is dropped."""
    parts = re.split(r"[\s,;]+", raw or "")
    return frozenset(p.strip().casefold() for p in parts if _EMAIL_PATTERN.fullmatch(p.strip()))


def is_invited(viewer: Viewer, beta_emails: frozenset[str]) -> bool:
    """Signed in, with a provider-VERIFIED email that is on the invite list."""
    return (viewer.email is not None and viewer.email_verified is True
            and viewer.email.strip().casefold() in beta_emails)


def effective_config(config: ModeConfig, viewer: Viewer = ANONYMOUS) -> ModeConfig:
    """What this browser session gets. Only a beta deployment depends on the viewer.

    In beta, an invited viewer gets live mode (with the deployment's problems, so a
    misconfiguration still blocks requests); everyone else gets the public demo. The demo
    never carries beta problems, so visitors are not shown server configuration details.
    """
    if not config.is_beta:
        return replace(config, viewer=viewer)
    if is_invited(viewer, config.beta_emails):
        return replace(config, mode="live", viewer=viewer)
    return replace(config, mode="demo", problems=(), viewer=viewer)


def source_url(file_values: dict[str, str | None] | None = None) -> str | None:
    """The repository URL to show, or None. Invalid values are ignored, never rendered."""
    raw = (_setting(SOURCE_URL_VARIABLE, file_values or {}) or DEFAULT_SOURCE_URL).strip()
    return raw if _SOURCE_URL_PATTERN.fullmatch(raw) else None


DEMO_REASON = (
    "Live AI is switched off in this public demo, so nothing is sent to Anthropic and no cost "
    "is incurred. Run ResumeAI privately with RESUMEAI_MODE=live and your own API key to use it."
)
BETA_DEMO_REASON = (
    "Live AI in this beta is for invited users only. Sign in with the Google account you were "
    "invited with; everyone else can explore the hand-written demo for free."
)
