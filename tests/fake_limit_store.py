# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""An in-memory stand-in for usage_limits.PostgresLimitStore (service and UI tests only).

It applies the same rules as the real ledger (daily per user, monthly for everyone, unsettled
reservations count at their worst case, retention purge on reserve) and the same consent rules
(has / record / withdraw / delete with anonymisation) without a database. The real SQL is tested against
Postgres in tests/test_usage_limits.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import usage_limits


@dataclass
class FakeLimitStore:
    rows: dict[int, dict[str, object]] = field(default_factory=dict)
    reserve_calls: list[tuple[str, float]] = field(default_factory=list)
    settle_calls: list[tuple[int, float]] = field(default_factory=list)
    fail_reserve: Exception | None = None
    fail_settle: Exception | None = None
    # Consent log: {"user_hash", "version", "withdrawn"} rows, in insertion order.
    consents: list[dict[str, object]] = field(default_factory=list)
    consent_calls: list[str] = field(default_factory=list)   # method names, in call order
    fail_consent: Exception | None = None                      # raised by every consent method

    def _consent_call(self, name: str, user_hash: str) -> None:
        self.consent_calls.append(name)
        if self.fail_consent is not None:
            raise self.fail_consent
        if len(user_hash) != 64 or user_hash == usage_limits.ANONYMISED_HASH:
            raise ValueError("user_hash must be a 64-character pseudonym.")

    def _open(self, user_hash: str, version: str) -> bool:
        return any(c["user_hash"] == user_hash and c["version"] == version and not c["withdrawn"]
                   for c in self.consents)

    def has_consent(self, user_hash: str, version: str) -> bool:
        self._consent_call("has_consent", user_hash)
        return self._open(user_hash, version)

    def record_consent(self, user_hash: str, version: str) -> None:
        self._consent_call("record_consent", user_hash)
        if not self._open(user_hash, version):
            self.consents.append({"user_hash": user_hash, "version": version, "withdrawn": False})

    def withdraw_consent(self, user_hash: str) -> None:
        self._consent_call("withdraw_consent", user_hash)
        for c in self.consents:
            if c["user_hash"] == user_hash:
                c["withdrawn"] = True

    def delete_user_data(self, user_hash: str) -> tuple[int, int]:
        self._consent_call("delete_user_data", user_hash)
        before = len(self.consents)
        self.consents = [c for c in self.consents if c["user_hash"] != user_hash]
        unlinked = 0
        for row in self.rows.values():
            if row["user_hash"] == user_hash:
                row["user_hash"] = usage_limits.ANONYMISED_HASH
                unlinked += 1
        return before - len(self.consents), unlinked

    def purge(self, now: datetime | None = None) -> int:
        cutoff = usage_limits.retention_cutoff(now or datetime.now(timezone.utc))
        old = [rid for rid, r in self.rows.items()
               if date(r["day"].year, r["day"].month, 1) < cutoff]  # type: ignore[union-attr]
        for rid in old:
            del self.rows[rid]
        return len(old)

    def reserve(self, user_hash: str, worst_usd: float, limits: usage_limits.Limits,
                now: datetime | None = None) -> usage_limits.Reservation:
        self.reserve_calls.append((user_hash, worst_usd))
        if self.fail_reserve is not None:
            raise self.fail_reserve
        self.purge(now)
        day = (now or datetime.now(timezone.utc)).date()
        user_used = sum(self._counted(r) for r in self.rows.values()
                        if r["user_hash"] == user_hash and r["day"] == day)
        if user_used + worst_usd > limits.user_daily_usd:
            raise usage_limits.LimitExceeded("user_daily", user_used, limits.user_daily_usd)
        month_used = sum(self._counted(r) for r in self.rows.values()
                         if (r["day"].year, r["day"].month) == (day.year, day.month))  # type: ignore[union-attr]
        if month_used + worst_usd > limits.global_monthly_usd:
            raise usage_limits.LimitExceeded("global_monthly", month_used, limits.global_monthly_usd)
        rid = max(self.rows, default=0) + 1
        self.rows[rid] = {"user_hash": user_hash, "day": day, "reserved": worst_usd, "actual": None}
        return usage_limits.Reservation(rid, worst_usd)

    def settle(self, reservation: usage_limits.Reservation, actual_usd: float) -> None:
        self.settle_calls.append((reservation.id, actual_usd))
        if self.fail_settle is not None:
            raise self.fail_settle
        row = self.rows[reservation.id]
        if row["actual"] is None:
            row["actual"] = actual_usd

    @staticmethod
    def _counted(row: dict[str, object]) -> float:
        return float(row["actual"] if row["actual"] is not None else row["reserved"])  # type: ignore[arg-type]
