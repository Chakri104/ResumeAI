# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Delete one beta user's stored data on request (Phase 11 step 3), e.g. after an emailed request.

Usage:
    python scripts/delete_user_data.py EMAIL          # dry run: explains what would happen, connects to nothing
    python scripts/delete_user_data.py EMAIL --yes    # deletes (one transaction)

What it does (the same as "Delete my data" in the app's Account menu, minus the sign-out):
the user's consent records are deleted and their spending-ledger rows are unlinked (their
pseudonym is replaced by a constant, so the amounts still count toward the global monthly limit).

The email is turned into the same keyed pseudonym the app uses (RESUMEAI_USER_HASH_KEY) and never
printed, logged or stored; neither is the pseudonym or the connection string. Settings are read like
scripts/init_usage_db.py: the environment, then the local git-ignored .env, then top-level keys in
.streamlit/secrets.toml. No Anthropic API calls. Running it twice is harmless.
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
from usage_limits import PostgresLimitStore, StoreUnavailable, pseudonymise  # noqa: E402

SECRETS_FILE = PROJECT_ROOT / ".streamlit" / "secrets.toml"


def _secret(name: str, from_env: str) -> str:
    """`from_env` (environment / .env) if set, else a top-level key in Streamlit secrets."""
    if from_env or not SECRETS_FILE.is_file():
        return from_env
    try:
        value = tomllib.loads(SECRETS_FILE.read_text(encoding="utf-8")).get(name)
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    return value.strip() if isinstance(value, str) else ""


def database_url() -> str:
    return _secret(app_mode.DATABASE_URL_VARIABLE, app_mode.database_url())


def hash_key() -> bytes:
    return _secret(app_mode.USER_HASH_KEY_VARIABLE, app_mode.user_hash_key().decode("utf-8")).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Delete one ResumeAI beta user's stored data.")
    parser.add_argument("email", help="the user's email address (never printed)")
    parser.add_argument("--yes", action="store_true", help="really connect and delete")
    args = parser.parse_args(argv)
    helper.load_dotenv(PROJECT_ROOT / ".env")   # like the app: .env fills unset variables only

    email = args.email.strip()
    if not app_mode.is_single_email(email):   # exactly one address: never hash a list or junk
        print("Give exactly one email address. Nothing was changed.", file=sys.stderr)
        return 2
    print(f"{'Deleting' if args.yes else 'Would delete'}: the account's consent records, and unlink its "
          "spending-ledger rows (amounts kept for the global monthly limit, no longer linked to the account).")
    if not args.yes:
        print("Dry run: nothing was changed. Re-run with --yes to delete.")
        return 0
    url, key = database_url(), hash_key()
    if not url:
        print(f"{app_mode.DATABASE_URL_VARIABLE} is not set.", file=sys.stderr)
        return 2
    if len(key) < app_mode.MIN_USER_HASH_KEY_CHARS:
        print(f"{app_mode.USER_HASH_KEY_VARIABLE} must be the app's key (at least "
              f"{app_mode.MIN_USER_HASH_KEY_CHARS} characters).", file=sys.stderr)
        return 2
    try:
        consents, ledger = PostgresLimitStore(url).delete_user_data(pseudonymise(email, key))
    except StoreUnavailable as exc:
        print(f"Failed: {exc}", file=sys.stderr)   # fixed message: never the connection string
        return 1
    if consents == 0 and ledger == 0:
        print("No records matched. Check the address, and that RESUMEAI_USER_HASH_KEY is the key the "
              "deployed app uses. Do not confirm erasure to the user until records match or you are sure "
              "none were ever stored.")
        return 3
    print(f"Done: {consents} consent record(s) deleted, {ledger} ledger row(s) unlinked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
