# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""The invite-only beta's privacy notice (Phase 11 step 3). Pure Python, no Streamlit.

This module is the single source of the notice text: the app shows it before asking for
consent and from the footer / Account menu at any time. Consent is recorded against
NOTICE_VERSION, so changing the text in a way that matters means bumping the version, which
asks every user for consent again.

Only two configured values are inserted (both escaped): the operator's published privacy
contact and an optional database-region label. The spending limits come from ModeConfig.
Everything else is fixed text; keep it accurate to what the code does. It is not legal advice.
"""

from __future__ import annotations

import re

NOTICE_VERSION = "2026-12-09"
REGION_FALLBACK = "a cloud region chosen by the operator"
CONTACT_FALLBACK = "the operator (contact address not configured yet)"
DEFAULT_DAILY_LIMIT_USD = 1.00      # same defaults as app_mode; the app passes the configured values
DEFAULT_MONTHLY_LIMIT_USD = 8.00

# The same escaping as ui_service.escape_markdown (kept local: ui_service imports this module).
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def _escape(text: str) -> str:
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def _usd(amount: float) -> str:
    """A dollar amount for Markdown ('$' escaped so Streamlit does not start LaTeX)."""
    return f"\\${amount:.2f}"


def summary_sentence() -> str:
    """One plain sentence shown above the consent checkbox."""
    return ("To use live AI in this beta, please read the privacy notice: the text you submit is sent "
            "to Anthropic in the USA to produce your results, and the app keeps only a pseudonymous "
            "spending record and your consent record.")


def notice_markdown(contact: str | None, data_region: str | None, *,
                    daily_limit_usd: float = DEFAULT_DAILY_LIMIT_USD,
                    monthly_limit_usd: float = DEFAULT_MONTHLY_LIMIT_USD) -> str:
    """The full notice as Markdown. `contact` and `data_region` are escaped; None uses fallbacks."""
    who = _escape(contact) if contact else CONTACT_FALLBACK
    region = _escape(data_region) if data_region else REGION_FALLBACK
    return f"""**ResumeAI beta privacy notice** (version {_escape(NOTICE_VERSION)})

**1. Who we are**
ResumeAI invite-only beta, run by an individual developer as a free, non-commercial test.
Contact for privacy requests and grievances: {who}.

**2. What we process and why**
- **Google sign-in:** your email address and whether Google has verified it, to check the invite
  list. Streamlit keeps them in a sign-in cookie for the session; the app does not store them.
- **Resume, job description, notes and AI results:** processed only to provide the analysis,
  tailored resume and cover letter you ask for. They are held in your browser session's server
  memory only and are never written to a database or log by the app. They are cleared when you sign
  out, delete your data, or the session ends. They are sent to Anthropic only when you click a paid
  action (Analyse resume, Generate tailored resume, Generate cover letter). An uploaded PDF is read
  on the server; the file stays in your session's memory while it is shown in the uploader and is
  cleared with everything else, and only its extracted text is used.
- **Spending ledger:** a keyed-hash pseudonym of your email (not the email itself), the UTC date and
  the estimated cost of each AI request, to enforce the beta's limits of {_usd(daily_limit_usd)} per
  user per day and {_usd(monthly_limit_usd)} per month for all users together. Rows older than about
  3 months are deleted automatically the next time the beta is used, and the operator also runs this
  clean-up regularly. The database provider's own backups may keep deleted rows for a short time.
- **Consent record:** the same pseudonym, the notice version and the time you agreed or withdrew.
  Kept, to show that you agreed, until you delete your data or the beta ends.

**3. Legal basis**
Your consent (UK GDPR Art. 6(1)(a); India DPDP Act 2023 s.6) for processing your documents.
Legitimate interests (UK GDPR Art. 6(1)(f)) / a legitimate use for keeping the free beta's spending
limits. Please do not upload special-category data (for example about health or religion) that you
do not want processed; you can remove it from your resume text before analysis.

**4. Who receives data**
- **Anthropic PBC (USA):** the text of your request and the AI output. Per Anthropic's
  documentation (checked 2026-12-08), API inputs and outputs are deleted within 30 days by default,
  may be kept up to 2 years if flagged by its trust-and-safety systems or longer where required by
  law, and are not used to train models without permission.
- **Google** (sign-in), **Streamlit Community Cloud / Snowflake Inc.** (hosting, USA) and **Neon**
  (database, {region}).

Data may be processed outside your country (in the USA).

**5. Your rights**
You can ask for access, correction or deletion, and you can withdraw consent at any time (Account
menu). "Delete my data" in the Account menu removes your consent record, unlinks your spending-ledger
rows from you, clears your session and signs you out. Copies held by Anthropic, Google or Streamlit
follow their own policies. You can complain to: UK - the Information Commissioner's Office
(ico.org.uk); India - the Data Protection Board of India, after contacting us first; USA - your
rights depend on your state.

**6. Other**
Not for anyone under 18. Security: HTTPS, an invite list, and no storage of your documents.
Changes: a new version of this notice asks for your consent again.
"""
