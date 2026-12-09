# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 11 step 2: usage_limits.py - pseudonyms and the Postgres usage ledger.

The Postgres tests run only when RESUMEAI_TEST_DATABASE_URL points at a THROWAWAY database
(they are skipped otherwise, e.g. in CI). Each test creates its own uniquely named schema and
drops it afterwards, so tests never see each other's rows or any real ledger.

The claims checked here:
* pseudonymise() is deterministic, keyed, case-insensitive and contains no email.
* The per-user daily and the global monthly limits hold; unsettled reservations count at their
  worst case; settle() lowers the counted amount to the actual cost; UTC days/months reset.
* Concurrent reservations never exceed a limit (the advisory lock serialises them).
* An unreachable database becomes StoreUnavailable quickly, without the DSN in the message.
* The ledger holds only the allowed columns: no email.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

import usage_limits
from usage_limits import Limits, LimitExceeded, PostgresLimitStore, StoreUnavailable, pseudonymise

KEY = b"test-only-key-0123456789abcdef-0123456789"
EMAIL = "Invited.User@Example.com"
TEST_DSN = os.environ.get("RESUMEAI_TEST_DATABASE_URL", "")
LIMITS = Limits(user_daily_usd=1.00, global_monthly_usd=8.00)
NOON = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
ALLOWED_COLUMNS = {"id", "user_hash", "usage_day", "usage_month", "reserved_usd", "actual_usd",
                   "created_at", "settled_at"}


# --- Pseudonyms (no database) ----------------------------------------------------------------
def test_pseudonym_is_deterministic_keyed_and_case_insensitive() -> None:
    first = pseudonymise(EMAIL, KEY)
    assert len(first) == 64 and all(c in "0123456789abcdef" for c in first)
    assert pseudonymise(EMAIL, KEY) == first
    assert pseudonymise("  invited.user@EXAMPLE.com ", KEY) == first
    assert pseudonymise(EMAIL, KEY + b"x") != first
    assert pseudonymise("other@example.com", KEY) != first
    assert "invited" not in first and "example" not in first


def test_pseudonym_requires_a_key() -> None:
    with pytest.raises(ValueError):
        pseudonymise(EMAIL, b"")


def test_store_repr_never_shows_the_dsn() -> None:
    store = PostgresLimitStore("postgresql://user:s3cret-password@db.example.com/x")
    assert "s3cret" not in repr(store) and "example.com" not in repr(store)


def test_unreachable_database_is_store_unavailable_quickly() -> None:
    dsn = "postgresql://someone:s3cret-password@127.0.0.1:1/nothing"
    store = PostgresLimitStore(dsn, connect_timeout=2)
    started = time.monotonic()
    for action in (store.ensure_schema,
                   lambda: store.reserve("a" * 64, 0.1, LIMITS),
                   lambda: store.settle(usage_limits.Reservation(1, 0.1), 0.05)):
        with pytest.raises(StoreUnavailable) as info:
            action()
        chain = f"{info.value} {info.value.__cause__}"
        assert "s3cret" not in chain and "someone" not in chain and "127.0.0.1" not in chain
    assert time.monotonic() - started < 10


# --- Postgres ledger (skipped unless RESUMEAI_TEST_DATABASE_URL is set) ------------------------
needs_postgres = pytest.mark.skipif(not TEST_DSN, reason="set RESUMEAI_TEST_DATABASE_URL to a throwaway Postgres")


@pytest.fixture
def store() -> Iterator[PostgresLimitStore]:
    import psycopg
    from psycopg import sql

    schema = f"test_ledger_{uuid.uuid4().hex[:12]}"
    ledger = PostgresLimitStore(TEST_DSN, schema=schema)
    ledger.ensure_schema()
    ledger.ensure_schema()   # idempotent
    try:
        yield ledger
    finally:
        with psycopg.connect(TEST_DSN) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def _rows(store: PostgresLimitStore) -> list[dict[str, object]]:
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row

    with psycopg.connect(TEST_DSN, row_factory=dict_row) as conn:
        return conn.execute(sql.SQL("SELECT * FROM {}.usage_ledger ORDER BY id").format(
            sql.Identifier(store._schema))).fetchall()


def _total(store: PostgresLimitStore) -> Decimal:
    return sum((Decimal(r["actual_usd"] if r["actual_usd"] is not None else r["reserved_usd"])  # type: ignore[arg-type]
                for r in _rows(store)), Decimal(0))


def _user(n: int = 0) -> str:
    return pseudonymise(f"user{n}@example.com", KEY)


@needs_postgres
def test_per_user_daily_limit(store: PostgresLimitStore) -> None:
    for _ in range(4):
        store.reserve(_user(), 0.25, LIMITS, NOON)
    with pytest.raises(LimitExceeded) as info:
        store.reserve(_user(), 0.01, LIMITS, NOON)
    assert info.value.scope == "user_daily" and info.value.used_usd == pytest.approx(1.0)
    assert info.value.limit_usd == 1.0
    assert len(_rows(store)) == 4                         # the refused reservation inserted nothing
    store.reserve(_user(1), 0.25, LIMITS, NOON)           # other users are unaffected


@needs_postgres
def test_global_monthly_limit_across_users(store: PostgresLimitStore) -> None:
    limits = Limits(user_daily_usd=1.00, global_monthly_usd=2.50)
    for n in range(5):
        store.reserve(_user(n), 0.50, limits, NOON)
    with pytest.raises(LimitExceeded) as info:
        store.reserve(_user(99), 0.10, limits, NOON)
    assert info.value.scope == "global_monthly" and info.value.used_usd == pytest.approx(2.5)
    # Other days of the same month count too.
    with pytest.raises(LimitExceeded):
        store.reserve(_user(99), 0.10, limits, NOON + timedelta(days=10))


@needs_postgres
def test_daily_limit_is_checked_before_monthly(store: PostgresLimitStore) -> None:
    limits = Limits(user_daily_usd=0.10, global_monthly_usd=0.10)
    store.reserve(_user(), 0.10, limits, NOON)
    with pytest.raises(LimitExceeded) as info:
        store.reserve(_user(), 0.05, limits, NOON)
    assert info.value.scope == "user_daily"


@needs_postgres
def test_unsettled_counts_at_worst_case_and_settle_lowers_it(store: PostgresLimitStore) -> None:
    first = store.reserve(_user(), 0.60, LIMITS, NOON)
    with pytest.raises(LimitExceeded):
        store.reserve(_user(), 0.60, LIMITS, NOON)        # 0.60 reserved + 0.60 > 1.00
    store.settle(first, 0.05)
    store.settle(first, 0.90)                             # settling twice changes nothing
    store.reserve(_user(), 0.60, LIMITS, NOON)            # 0.05 actual + 0.60 <= 1.00
    rows = _rows(store)
    assert rows[0]["actual_usd"] == Decimal("0.050000") and rows[0]["settled_at"] is not None
    assert rows[1]["actual_usd"] is None and rows[1]["settled_at"] is None


@needs_postgres
def test_next_utc_day_resets_the_user_but_the_month_accumulates(store: PostgresLimitStore) -> None:
    limits = Limits(user_daily_usd=1.00, global_monthly_usd=1.50)
    late = datetime(2026, 12, 8, 23, 59, tzinfo=timezone.utc)
    store.reserve(_user(), 1.00, limits, late)
    with pytest.raises(LimitExceeded):
        store.reserve(_user(), 0.10, limits, late)
    # 00:30 the next UTC day (written in another time zone: still the 9th in UTC).
    next_day = datetime(2026, 12, 9, 5, 0, tzinfo=timezone(timedelta(hours=4, minutes=30)))
    store.reserve(_user(), 0.50, limits, next_day)
    with pytest.raises(LimitExceeded) as info:
        store.reserve(_user(), 0.10, limits, next_day)
    assert info.value.scope == "global_monthly"
    assert {r["usage_day"].isoformat() for r in _rows(store)} == {"2026-12-08", "2026-12-09"}  # type: ignore[union-attr]


@needs_postgres
def test_new_month_resets_the_global_limit(store: PostgresLimitStore) -> None:
    limits = Limits(user_daily_usd=1.00, global_monthly_usd=1.00)
    store.reserve(_user(), 1.00, limits, datetime(2026, 12, 31, 23, 0, tzinfo=timezone.utc))
    with pytest.raises(LimitExceeded):
        store.reserve(_user(1), 0.10, limits, datetime(2026, 12, 31, 23, 30, tzinfo=timezone.utc))
    store.reserve(_user(1), 1.00, limits, datetime(2027, 1, 1, 0, 5, tzinfo=timezone.utc))
    months = {r["usage_month"].isoformat() for r in _rows(store)}  # type: ignore[union-attr]
    assert months == {"2026-12-01", "2027-01-01"}


def _race(store: PostgresLimitStore, users: list[str], limits: Limits) -> tuple[int, int]:
    barrier = threading.Barrier(len(users))
    results: list[str] = []
    lock = threading.Lock()

    def attempt(user: str) -> None:
        barrier.wait()
        try:
            store.reserve(user, 0.10, limits, NOON)
            outcome = "ok"
        except LimitExceeded:
            outcome = "limit"
        except StoreUnavailable:
            outcome = "error"
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=attempt, args=(u,)) for u in users]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert "error" not in results and len(results) == len(users)
    return results.count("ok"), results.count("limit")


@needs_postgres
def test_concurrent_reservations_never_exceed_the_user_limit(store: PostgresLimitStore) -> None:
    ok, refused = _race(store, [_user()] * 20, LIMITS)
    assert (ok, refused) == (10, 10)
    assert _total(store) == Decimal("1.000000")


@needs_postgres
def test_concurrent_reservations_never_exceed_the_global_limit(store: PostgresLimitStore) -> None:
    ok, refused = _race(store, [_user(n) for n in range(20)], Limits(1.00, 1.00))
    assert (ok, refused) == (10, 10)
    assert _total(store) == Decimal("1.000000")


@needs_postgres
def test_ledger_holds_only_allowed_columns_and_no_email(store: PostgresLimitStore) -> None:
    reservation = store.reserve(pseudonymise(EMAIL, KEY), 0.10, LIMITS, NOON)
    store.settle(reservation, 0.04)
    rows = _rows(store)
    assert set(rows[0]) == ALLOWED_COLUMNS
    dump = " ".join(str(v) for row in rows for v in row.values()).casefold()
    assert "@" not in dump and "invited" not in dump and "example" not in dump
    assert rows[0]["user_hash"] == pseudonymise(EMAIL, KEY)


@needs_postgres
def test_negative_amounts_are_rejected(store: PostgresLimitStore) -> None:
    with pytest.raises(ValueError):
        store.reserve(_user(), -0.01, LIMITS, NOON)
    reservation = store.reserve(_user(), 0.10, LIMITS, NOON)
    with pytest.raises(ValueError):
        store.settle(reservation, -1.0)


# --- scripts/init_usage_db.py ----------------------------------------------------------------
def test_init_script_dry_run_connects_to_nothing(monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import init_usage_db

    monkeypatch.setenv("RESUMEAI_DATABASE_URL", "postgresql://u:s3cret@127.0.0.1:1/x")
    monkeypatch.setattr(init_usage_db.PostgresLimitStore, "ensure_schema", lambda self: pytest.fail("connected"))
    assert init_usage_db.main([]) == 0
    assert "Dry run" in capsys.readouterr().out


def test_init_script_failures_never_print_the_url(monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import init_usage_db

    monkeypatch.setattr(init_usage_db, "SECRETS_FILE", init_usage_db.PROJECT_ROOT / "no-such-secrets.toml")
    assert init_usage_db.main(["--yes"]) == 2          # conftest removed RESUMEAI_DATABASE_URL
    monkeypatch.setenv("RESUMEAI_DATABASE_URL", "postgresql://u:s3cret@127.0.0.1:1/x")
    assert init_usage_db.main(["--yes"]) == 1
    output = capsys.readouterr()
    assert "s3cret" not in output.out + output.err and "127.0.0.1" not in output.out + output.err


@needs_postgres
def test_race_is_safe_even_if_the_server_defaults_to_repeatable_read(store: PostgresLimitStore,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """The store forces READ COMMITTED itself; a server/role default must not make it fail open.

    The default is simulated with a startup option, which transaction poolers (e.g. Neon's) refuse.
    The option is removed again before the fixture drops the test schema.
    """
    import psycopg

    with monkeypatch.context() as patched:
        patched.setenv("PGOPTIONS", "-c default_transaction_isolation=repeatable\\ read")
        try:
            psycopg.connect(TEST_DSN, connect_timeout=5).close()
        except psycopg.OperationalError as exc:
            if "unsupported startup parameter" in str(exc):
                pytest.skip("this server (a pooler) refuses startup options; run against plain Postgres")
            raise
        ok, refused = _race(store, [_user()] * 20, LIMITS)
    assert (ok, refused) == (10, 10)
    assert _total(store) == Decimal("1.000000")


@needs_postgres
def test_transactions_have_bounded_waits(store: PostgresLimitStore) -> None:
    with store._connect() as conn:
        store._bounded(conn)
        lock = conn.execute("SHOW lock_timeout").fetchone()[0]
        statement = conn.execute("SHOW statement_timeout").fetchone()[0]
        level = conn.execute("SHOW transaction_isolation").fetchone()[0]
    assert (lock, statement, level) == ("5s", "10s", "read committed")


def test_store_errors_carry_no_driver_message() -> None:
    bad = PostgresLimitStore("postgresql://secret-user:secret-pass@127.0.0.1:1/db", connect_timeout=1)
    with pytest.raises(StoreUnavailable) as caught:
        bad.reserve(_user(), 0.10, LIMITS, NOON)
    error = caught.value
    assert error.__context__ is None and error.__suppress_context__
    chain = f"{error} {error.__cause__!r} {error.__cause__.__context__!r}"
    assert "secret" not in chain and "127.0.0.1" not in chain


# --- Phase 11 step 3: consent log, data deletion, retention ---------------------------------------
CONSENT_COLUMNS = {"id", "user_hash", "notice_version", "granted_at", "withdrawn_at"}
VERSION = "2026-12-08"


def _consent_rows(store: PostgresLimitStore) -> list[dict[str, object]]:
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row

    with psycopg.connect(TEST_DSN, row_factory=dict_row) as conn:
        return conn.execute(sql.SQL("SELECT * FROM {}.consent_log ORDER BY id").format(
            sql.Identifier(store._schema))).fetchall()


def test_privacy_methods_on_an_unreachable_database_are_store_unavailable() -> None:
    store = PostgresLimitStore("postgresql://someone:s3cret-password@127.0.0.1:1/nothing", connect_timeout=1)
    for action in (lambda: store.has_consent(_user(), VERSION), lambda: store.record_consent(_user(), VERSION),
                   lambda: store.withdraw_consent(_user()), lambda: store.delete_user_data(_user()),
                   store.purge):
        with pytest.raises(StoreUnavailable) as info:
            action()
        chain = f"{info.value} {info.value.__cause__}"
        assert info.value.__context__ is None
        assert "s3cret" not in chain and "someone" not in chain and "127.0.0.1" not in chain


def test_retention_cutoff_keeps_about_three_months() -> None:
    assert usage_limits.retention_cutoff(NOON).isoformat() == "2026-10-01"
    assert usage_limits.retention_cutoff(datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)).isoformat() == "2026-11-01"
    assert usage_limits.retention_cutoff(datetime(2027, 2, 28, tzinfo=timezone.utc)).isoformat() == "2026-12-01"


def test_the_anonymised_hash_is_never_a_valid_user() -> None:
    store = PostgresLimitStore("postgresql://unused.invalid/x")
    for action in (lambda: store.reserve(usage_limits.ANONYMISED_HASH, 0.1, LIMITS),
                   lambda: store.record_consent(usage_limits.ANONYMISED_HASH, VERSION),
                   lambda: store.delete_user_data("short")):
        with pytest.raises(ValueError):
            action()


@needs_postgres
def test_consent_lifecycle(store: PostgresLimitStore) -> None:
    assert not store.has_consent(_user(), VERSION)
    store.record_consent(_user(), VERSION)
    store.record_consent(_user(), VERSION)                 # idempotent: one open row
    assert store.has_consent(_user(), VERSION)
    assert not store.has_consent(_user(), "2000-01-01")    # another version does not count
    assert not store.has_consent(_user(1), VERSION)
    assert len(_consent_rows(store)) == 1
    store.withdraw_consent(_user())
    assert not store.has_consent(_user(), VERSION)
    store.record_consent(_user(), VERSION)                 # consent again: a new row, the old one kept
    assert store.has_consent(_user(), VERSION)
    rows = _consent_rows(store)
    assert len(rows) == 2 and rows[0]["withdrawn_at"] is not None and rows[1]["withdrawn_at"] is None
    assert rows[0]["granted_at"] is not None


@needs_postgres
def test_delete_removes_consent_and_anonymises_ledger_keeping_global_totals(store: PostgresLimitStore) -> None:
    limits = Limits(user_daily_usd=1.00, global_monthly_usd=1.00)
    store.record_consent(_user(), VERSION)
    store.record_consent(_user(1), VERSION)
    first = store.reserve(_user(), 0.40, limits, NOON)
    store.settle(first, 0.30)
    store.reserve(_user(), 0.20, limits, NOON)             # unsettled: counts at its worst case
    store.reserve(_user(1), 0.30, limits, NOON)
    total_before = _total(store)

    store.delete_user_data(_user())

    assert not store.has_consent(_user(), VERSION) and store.has_consent(_user(1), VERSION)
    assert {r["user_hash"] for r in _consent_rows(store)} == {_user(1)}
    hashes = [r["user_hash"] for r in _rows(store)]
    assert hashes == [usage_limits.ANONYMISED_HASH, usage_limits.ANONYMISED_HASH, _user(1)]
    assert _total(store) == total_before                   # amounts unchanged
    # The global monthly limit still counts the anonymised amounts (0.30 + 0.20 + 0.30 = 0.80).
    with pytest.raises(LimitExceeded) as info:
        store.reserve(_user(2), 0.25, limits, NOON)
    assert info.value.scope == "global_monthly"
    # The deleted user's daily allowance starts again (documented trade-off).
    store.reserve(_user(), 0.20, limits, NOON)


@needs_postgres
def test_delete_is_atomic(store: PostgresLimitStore) -> None:
    import psycopg
    from psycopg import sql

    store.record_consent(_user(), VERSION)
    store.reserve(_user(), 0.10, LIMITS, NOON)
    with psycopg.connect(TEST_DSN) as conn:   # make the second statement (ledger update) fail
        conn.execute(sql.SQL("ALTER TABLE {}.usage_ledger RENAME TO usage_ledger_moved").format(
            sql.Identifier(store._schema)))
    with pytest.raises(StoreUnavailable):
        store.delete_user_data(_user())
    assert store.has_consent(_user(), VERSION)            # the consent delete was rolled back
    with psycopg.connect(TEST_DSN) as conn:
        conn.execute(sql.SQL("ALTER TABLE {}.usage_ledger_moved RENAME TO usage_ledger").format(
            sql.Identifier(store._schema)))
    assert [r["user_hash"] for r in _rows(store)] == [_user()]


@needs_postgres
def test_reserve_purges_rows_older_than_the_retention_period(store: PostgresLimitStore) -> None:
    store.reserve(_user(), 0.10, LIMITS, datetime(2026, 9, 30, 23, 59, tzinfo=timezone.utc))   # purged
    store.reserve(_user(), 0.10, LIMITS, datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc))     # kept
    store.reserve(_user(), 0.10, LIMITS, datetime(2026, 11, 15, tzinfo=timezone.utc))          # kept
    assert len(_rows(store)) == 3                                         # nothing old yet in November
    store.reserve(_user(), 0.10, LIMITS, NOON)                            # December: cutoff 1 October
    assert [r["usage_month"].isoformat() for r in _rows(store)] == [      # type: ignore[union-attr]
        "2026-10-01", "2026-11-01", "2026-12-01"]


@needs_postgres
def test_purge_can_run_on_its_own(store: PostgresLimitStore) -> None:
    store.reserve(_user(), 0.10, LIMITS, datetime(2026, 8, 1, tzinfo=timezone.utc))
    store.reserve(_user(), 0.10, LIMITS, datetime(2026, 9, 1, tzinfo=timezone.utc))
    assert store.purge(datetime(2026, 11, 1, tzinfo=timezone.utc)) == 1
    assert store.purge(datetime(2026, 11, 1, tzinfo=timezone.utc)) == 0
    assert len(_rows(store)) == 1


@needs_postgres
def test_ensure_schema_keeps_existing_rows(store: PostgresLimitStore) -> None:
    store.record_consent(_user(), VERSION)
    store.reserve(_user(), 0.10, LIMITS, NOON)
    store.ensure_schema()
    assert len(_rows(store)) == 1 and store.has_consent(_user(), VERSION)


@needs_postgres
def test_consent_log_holds_only_allowed_columns_and_no_email(store: PostgresLimitStore) -> None:
    store.record_consent(pseudonymise(EMAIL, KEY), VERSION)
    store.withdraw_consent(pseudonymise(EMAIL, KEY))
    rows = _consent_rows(store)
    assert set(rows[0]) == CONSENT_COLUMNS
    dump = " ".join(str(v) for row in rows for v in row.values()).casefold()
    assert "@" not in dump and "invited" not in dump and "example" not in dump


# --- scripts/delete_user_data.py -------------------------------------------------------------------
def test_delete_script_dry_run_connects_to_nothing(monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import delete_user_data

    monkeypatch.setattr(delete_user_data.PostgresLimitStore, "delete_user_data",
                        lambda self, h: pytest.fail("connected"))
    assert delete_user_data.main([EMAIL]) == 0
    out = capsys.readouterr()
    assert "Dry run" in out.out and EMAIL.casefold() not in (out.out + out.err).casefold()


def test_delete_script_rejects_bad_input_and_never_prints_secrets(monkeypatch: pytest.MonkeyPatch,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import delete_user_data

    monkeypatch.setattr(delete_user_data, "SECRETS_FILE", delete_user_data.PROJECT_ROOT / "no-such-secrets.toml")
    assert delete_user_data.main(["not-an-email", "--yes"]) == 2
    for several in (f"{EMAIL} junk", f"{EMAIL},other@example.com", f"{EMAIL} other@example.com"):
        assert delete_user_data.main([several, "--yes"]) == 2       # exactly one address, never a list
    assert delete_user_data.main([EMAIL, "--yes"]) == 2               # no database URL
    monkeypatch.setenv("RESUMEAI_DATABASE_URL", "postgresql://u:s3cret@127.0.0.1:1/x")
    assert delete_user_data.main([EMAIL, "--yes"]) == 2               # no hash key
    monkeypatch.setenv("RESUMEAI_USER_HASH_KEY", KEY.decode())
    assert delete_user_data.main([EMAIL, "--yes"]) == 1               # unreachable
    output = capsys.readouterr()
    shown = (output.out + output.err).casefold()
    for secret in ("s3cret", "127.0.0.1", EMAIL.casefold(), pseudonymise(EMAIL, KEY), KEY.decode().casefold()):
        assert secret not in shown


@needs_postgres
def test_delete_script_deletes_one_account(store: PostgresLimitStore, monkeypatch: pytest.MonkeyPatch,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import delete_user_data

    user = pseudonymise(EMAIL, KEY)
    store.record_consent(user, VERSION)
    store.reserve(user, 0.10, LIMITS, NOON)
    monkeypatch.setenv("RESUMEAI_DATABASE_URL", TEST_DSN)
    monkeypatch.setenv("RESUMEAI_USER_HASH_KEY", KEY.decode())
    monkeypatch.setattr(delete_user_data, "PostgresLimitStore",
                        lambda url: PostgresLimitStore(url, schema=store._schema))
    assert delete_user_data.main(["  invited.user@EXAMPLE.com ", "--yes"]) == 0
    assert not store.has_consent(user, VERSION)
    assert [r["user_hash"] for r in _rows(store)] == [usage_limits.ANONYMISED_HASH]
    out = capsys.readouterr().out
    assert "1 consent record(s) deleted, 1 ledger row(s) unlinked" in out
    assert user not in out and "invited" not in out.casefold()


@needs_postgres
def test_delete_script_never_claims_success_when_nothing_matched(
        store: PostgresLimitStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A wrong address or a hash key that differs from the deployed app's must not look like an erasure."""
    from scripts import delete_user_data

    store.record_consent(pseudonymise(EMAIL, KEY), VERSION)
    monkeypatch.setenv("RESUMEAI_DATABASE_URL", TEST_DSN)
    monkeypatch.setenv("RESUMEAI_USER_HASH_KEY", "a-different-key-that-is-long-enough-1234")
    monkeypatch.setattr(delete_user_data, "PostgresLimitStore",
                        lambda url: PostgresLimitStore(url, schema=store._schema))
    assert delete_user_data.main([EMAIL, "--yes"]) == 3
    out = capsys.readouterr().out
    assert "No records matched" in out and "Done" not in out
    assert store.has_consent(pseudonymise(EMAIL, KEY), VERSION)      # nothing was touched


@needs_postgres
def test_delete_user_data_returns_row_counts(store: PostgresLimitStore) -> None:
    user = pseudonymise(EMAIL, KEY)
    assert store.delete_user_data(user) == (0, 0)
    store.record_consent(user, VERSION)
    store.reserve(user, 0.10, LIMITS, NOON)
    store.reserve(user, 0.10, LIMITS, NOON)
    assert store.delete_user_data(user) == (1, 2)


@needs_postgres
def test_init_script_can_purge_old_rows(store: PostgresLimitStore, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import init_usage_db

    store.reserve(_user(), 0.10, LIMITS, datetime(2020, 1, 15, tzinfo=timezone.utc))
    monkeypatch.setenv("RESUMEAI_DATABASE_URL", TEST_DSN)
    monkeypatch.setattr(init_usage_db, "PostgresLimitStore",
                        lambda url: PostgresLimitStore(url, schema=store._schema))
    assert init_usage_db.main(["--purge", "--yes"]) == 0
    assert "Purged 1 ledger row(s)" in capsys.readouterr().out
    assert _rows(store) == []


@pytest.mark.parametrize("script_name", ["init_usage_db", "delete_user_data"])
def test_scripts_load_the_project_env_file(script_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The setup guide puts RESUMEAI_DATABASE_URL in .env; the scripts must read it like the app does."""
    import importlib
    import helper

    script = importlib.import_module(f"scripts.{script_name}")
    loaded: list[object] = []
    monkeypatch.setattr(helper, "load_dotenv", lambda path, *a, **k: loaded.append(path))
    argv = [] if script_name == "init_usage_db" else [EMAIL]
    assert script.main(argv) == 0            # dry run: connects to nothing
    assert loaded == [script.PROJECT_ROOT / ".env"]
