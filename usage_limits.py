# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Persistent, server-side spending limits for the invite-only beta (Phase 11 step 2).

Two limits survive sessions, devices and restarts because they live in Postgres (Neon when hosted):

* per invited user per UTC day      (RESUMEAI_USER_DAILY_LIMIT_USD, default $1.00)
* all users together per UTC month  (RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD, default $8.00)

How a paid operation is accounted for
-------------------------------------
1. reserve(): BEFORE the request, in ONE transaction guarded by a fixed advisory lock, add up what
   is already used (settled rows at their actual cost, unsettled rows at their worst case) and
   insert a reservation for this operation's worst case - or raise LimitExceeded and insert
   nothing. The lock serialises concurrent reservations, so two sessions cannot both slip under
   the limit.
2. settle(): AFTER the request (success or failure), replace the worst case with the estimated
   actual cost. A reservation that is never settled keeps counting at its worst case (safe).

What is stored (table usage_ledger): an HMAC-SHA256 pseudonym of the email, the UTC day and
month, and amounts. Never the email, document text, prompts or model output. Errors become
StoreUnavailable with a fixed message: the connection string never appears in messages or logs.

No Streamlit, no Anthropic. psycopg 3, parameterised queries, one connection per operation.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Literal

import psycopg
from psycopg import sql

LimitScope = Literal["user_daily", "global_monthly"]
TABLE = "usage_ledger"
# Arbitrary fixed key for pg_advisory_xact_lock: every reservation takes the same lock.
ADVISORY_LOCK_KEY = 7_350_211_904
LOCK_TIMEOUT_MS = 5_000        # waiting for another reservation's lock
STATEMENT_TIMEOUT_MS = 10_000  # any single statement
_STORE_UNAVAILABLE = "The spending-limit database could not be reached or used."


def pseudonymise(email: str, key: bytes) -> str:
    """64-char hex HMAC-SHA256 of the case-folded email. Without the key it cannot be reversed."""
    if not key:
        raise ValueError("A non-empty key is required.")
    return hmac.new(key, email.strip().casefold().encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class Limits:
    user_daily_usd: float
    global_monthly_usd: float


@dataclass(frozen=True)
class Reservation:
    id: int
    worst_usd: float


class LimitExceeded(Exception):
    """This operation's worst case would take usage above a limit. Nothing was reserved."""

    def __init__(self, scope: LimitScope, used_usd: float, limit_usd: float) -> None:
        super().__init__(f"{scope} limit reached: ${used_usd:.2f} of ${limit_usd:.2f} used")
        self.scope: LimitScope = scope
        self.used_usd = used_usd
        self.limit_usd = limit_usd


class StoreUnavailable(Exception):
    """The ledger could not be used. The message never contains the connection string."""

    def __init__(self, message: str = _STORE_UNAVAILABLE) -> None:
        super().__init__(message)


def _money(value: float) -> Decimal:
    """Amounts as numeric(12,6) values (never binary floats in SQL arithmetic)."""
    return Decimal(str(round(float(value), 6)))


class PostgresLimitStore:
    """The usage ledger in `<schema>.usage_ledger`. Holds the DSN only; opens a connection per call."""

    def __init__(self, dsn: str, schema: str = "public", connect_timeout: int = 5) -> None:
        self._dsn = dsn
        self._schema = schema
        self._connect_timeout = connect_timeout

    def __repr__(self) -> str:   # never show the DSN (it contains the password)
        return f"PostgresLimitStore(schema={self._schema!r})"

    def _connect(self) -> psycopg.Connection:
        """A connection whose transactions are READ COMMITTED with bounded waits.

        READ COMMITTED is required, not just the default: the advisory lock only serialises
        reserve() if each statement after the lock sees rows committed while it waited. Under
        REPEATABLE READ the snapshot would predate them and the limit would fail OPEN. The
        isolation level is set per transaction (BEGIN ISOLATION LEVEL ...) and the timeouts with
        SET LOCAL, so both work through Neon's transaction pooler.
        """
        conn = psycopg.connect(self._dsn, connect_timeout=self._connect_timeout)
        conn.isolation_level = psycopg.IsolationLevel.READ_COMMITTED
        return conn

    @staticmethod
    def _bounded(conn: psycopg.Connection) -> None:
        """Fail closed quickly instead of waiting forever on a stalled lock holder."""
        conn.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT_MS}ms'")
        conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT_MS}ms'")

    def _table(self) -> sql.Composed:
        return sql.SQL("{}.{}").format(sql.Identifier(self._schema), sql.Identifier(TABLE))

    def ensure_schema(self) -> None:
        """Create the schema, table and indexes if missing (idempotent)."""
        table = self._table()
        statements = [
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self._schema)),
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {} ("
                " id bigserial PRIMARY KEY,"
                " user_hash char(64) NOT NULL,"
                " usage_day date NOT NULL,"
                " usage_month date NOT NULL,"
                " reserved_usd numeric(12,6) NOT NULL CHECK (reserved_usd >= 0),"
                " actual_usd numeric(12,6) NULL CHECK (actual_usd >= 0),"
                " created_at timestamptz NOT NULL DEFAULT now(),"
                " settled_at timestamptz NULL)").format(table),
            sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_hash, usage_day)").format(
                sql.Identifier(f"{TABLE}_user_day_idx"), table),
            sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (usage_month)").format(
                sql.Identifier(f"{TABLE}_month_idx"), table),
        ]
        cause: StoreUnavailable | None = None
        try:
            with self._connect() as conn:
                self._bounded(conn)
                # Same lock as reserve(): concurrent first-time setup cannot race.
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADVISORY_LOCK_KEY,))
                for statement in statements:
                    conn.execute(statement)
        except (psycopg.Error, OSError) as exc:
            cause = _without_details(exc)   # raised below, outside the except block
        if cause is not None:   # no __context__: the driver message never travels
            raise StoreUnavailable() from cause

    def reserve(self, user_hash: str, worst_usd: float, limits: Limits,
                now: datetime | None = None) -> Reservation:
        """Atomically check both limits and reserve `worst_usd`, or raise LimitExceeded."""
        if len(user_hash) != 64:
            raise ValueError("user_hash must be a 64-character pseudonym.")
        if not worst_usd >= 0:
            raise ValueError("worst_usd must be zero or more.")
        moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        day = moment.date()
        month = date(day.year, day.month, 1)
        worst = _money(worst_usd)
        table = self._table()
        cause: StoreUnavailable | None = None
        try:
            with self._connect() as conn:   # one transaction: commit on success, rollback on raise
                self._bounded(conn)
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADVISORY_LOCK_KEY,))
                user_used = _sum(conn, sql.SQL(
                    "SELECT COALESCE(sum(COALESCE(actual_usd, reserved_usd)), 0) FROM {} "
                    "WHERE user_hash = %s AND usage_day = %s").format(table), (user_hash, day))
                if user_used + worst > _money(limits.user_daily_usd):
                    raise LimitExceeded("user_daily", float(user_used), limits.user_daily_usd)
                month_used = _sum(conn, sql.SQL(
                    "SELECT COALESCE(sum(COALESCE(actual_usd, reserved_usd)), 0) FROM {} "
                    "WHERE usage_month = %s").format(table), (month,))
                if month_used + worst > _money(limits.global_monthly_usd):
                    raise LimitExceeded("global_monthly", float(month_used), limits.global_monthly_usd)
                row = conn.execute(sql.SQL(
                    "INSERT INTO {} (user_hash, usage_day, usage_month, reserved_usd) "
                    "VALUES (%s, %s, %s, %s) RETURNING id").format(table),
                    (user_hash, day, month, worst)).fetchone()
        except (psycopg.Error, OSError) as exc:
            cause = _without_details(exc)   # raised below, outside the except block
        if cause is not None:   # no __context__: the driver message never travels
            raise StoreUnavailable() from cause
        if row is None:
            raise StoreUnavailable()
        return Reservation(id=int(row[0]), worst_usd=float(worst))

    def settle(self, reservation: Reservation, actual_usd: float) -> None:
        """Record the actual cost once. Settling twice changes nothing."""
        if not actual_usd >= 0:
            raise ValueError("actual_usd must be zero or more.")
        cause: StoreUnavailable | None = None
        try:
            with self._connect() as conn:
                self._bounded(conn)
                conn.execute(sql.SQL(
                    "UPDATE {} SET actual_usd = %s, settled_at = now() "
                    "WHERE id = %s AND actual_usd IS NULL").format(self._table()),
                    (_money(actual_usd), reservation.id))
        except (psycopg.Error, OSError) as exc:
            cause = _without_details(exc)   # raised below, outside the except block
        if cause is not None:   # no __context__: the driver message never travels
            raise StoreUnavailable() from cause


def _sum(conn: psycopg.Connection, query: sql.Composed, params: tuple[object, ...]) -> Decimal:
    row = conn.execute(query, params).fetchone()
    return Decimal(row[0]) if row and row[0] is not None else Decimal(0)


def _without_details(exc: BaseException) -> StoreUnavailable:
    """A cause that names only the error type: driver messages can include host or user names."""
    return StoreUnavailable(f"{_STORE_UNAVAILABLE} ({type(exc).__name__})")

