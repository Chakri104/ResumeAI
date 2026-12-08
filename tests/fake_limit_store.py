# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""An in-memory stand-in for usage_limits.PostgresLimitStore (service and UI tests only).

It applies the same rules as the real ledger (daily per user, monthly for everyone, unsettled
reservations count at their worst case) without a database. The real SQL is tested against
Postgres in tests/test_usage_limits.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import usage_limits


@dataclass
class FakeLimitStore:
    rows: dict[int, dict[str, object]] = field(default_factory=dict)
    reserve_calls: list[tuple[str, float]] = field(default_factory=list)
    settle_calls: list[tuple[int, float]] = field(default_factory=list)
    fail_reserve: Exception | None = None
    fail_settle: Exception | None = None

    def reserve(self, user_hash: str, worst_usd: float, limits: usage_limits.Limits,
                now: datetime | None = None) -> usage_limits.Reservation:
        self.reserve_calls.append((user_hash, worst_usd))
        if self.fail_reserve is not None:
            raise self.fail_reserve
        day = (now or datetime.now(timezone.utc)).date()
        user_used = sum(self._counted(r) for r in self.rows.values()
                        if r["user_hash"] == user_hash and r["day"] == day)
        if user_used + worst_usd > limits.user_daily_usd:
            raise usage_limits.LimitExceeded("user_daily", user_used, limits.user_daily_usd)
        month_used = sum(self._counted(r) for r in self.rows.values()
                         if (r["day"].year, r["day"].month) == (day.year, day.month))  # type: ignore[union-attr]
        if month_used + worst_usd > limits.global_monthly_usd:
            raise usage_limits.LimitExceeded("global_monthly", month_used, limits.global_monthly_usd)
        rid = len(self.rows) + 1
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
