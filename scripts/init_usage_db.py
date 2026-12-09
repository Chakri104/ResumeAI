# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Create the beta usage ledger (Phase 11 step 2) and consent log (step 3) in the Postgres database.

Usage:
    python scripts/init_usage_db.py          # dry run: shows what would be created, connects to nothing
    python scripts/init_usage_db.py --yes    # creates the table and indexes (idempotent)

The connection string comes from RESUMEAI_DATABASE_URL: the environment first, then the local,
git-ignored .env, then a top-level key in .streamlit/secrets.toml. It is never printed.
No Anthropic API calls. Safe to run more than once.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app_mode  # noqa: E402
import helper  # noqa: E402  (load_dotenv; disabled in tests by conftest)
from usage_limits import CONSENT_TABLE, TABLE, PostgresLimitStore, StoreUnavailable  # noqa: E402

SECRETS_FILE = PROJECT_ROOT / ".streamlit" / "secrets.toml"


def database_url() -> str:
    """RESUMEAI_DATABASE_URL from the environment / .env, else from Streamlit secrets."""
    url = app_mode.database_url()
    if url or not SECRETS_FILE.is_file():
        return url
    try:
        value = tomllib.loads(SECRETS_FILE.read_text(encoding="utf-8")).get(app_mode.DATABASE_URL_VARIABLE)
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    return value.strip() if isinstance(value, str) else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create the ResumeAI beta usage ledger.")
    parser.add_argument("--yes", action="store_true", help="really connect and create the table")
    parser.add_argument("--purge", action="store_true",
                        help="also delete ledger rows older than the retention period (about 3 months)")
    args = parser.parse_args(argv)
    helper.load_dotenv(PROJECT_ROOT / ".env")   # like the app: .env fills unset variables only

    print(f"{'Creating' if args.yes else 'Would create'} (if missing): table public.{TABLE} with columns id, user_hash (HMAC pseudonym), "
          "usage_day, usage_month, reserved_usd, actual_usd, created_at, settled_at, and indexes on "
          f"(user_hash, usage_day) and (usage_month); and table public.{CONSENT_TABLE} with columns id, user_hash, "
          "notice_version, granted_at, withdrawn_at, and an index on (user_hash). Existing tables are left "
          "unchanged. No emails or document text are stored.")
    if not args.yes:
        print("Dry run: nothing was changed. Re-run with --yes to create it"
              f"{' and purge old rows' if args.purge else ''}.")
        return 0
    url = database_url()
    if not url:
        print(f"{app_mode.DATABASE_URL_VARIABLE} is not set.", file=sys.stderr)
        return 2
    try:
        store = PostgresLimitStore(url)
        store.ensure_schema()
        purged = store.purge() if args.purge else None
    except StoreUnavailable as exc:
        print(f"Failed: {exc}", file=sys.stderr)   # fixed message: never the connection string
        return 1
    print("Done: the usage ledger and consent log exist.")
    if purged is not None:
        print(f"Purged {purged} ledger row(s) older than the retention period.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
