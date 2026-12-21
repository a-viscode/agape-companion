"""Persistent hard-budget ledger for cloud (DeepSeek) spending.

Money is stored as exact decimal strings and summed with :class:`decimal.Decimal`
so cap comparisons never suffer binary floating-point drift. No I/O happens at
import time; the SQLite file and its parent directory are created only when a
:class:`BudgetGuard` is constructed.

Semantics
---------
* Caps: ``session_cap``, ``day_cap`` and ``month_cap`` must all be passed
  explicitly to the constructor. ``None`` means that particular cap is
  unlimited; ``0`` refuses every positive reservation. ``currency`` is a label
  only (default ``"CNY"``).
* Windows are UTC calendar windows evaluated at the reservation's ``now``:
  day = ``[00:00:00, next 00:00:00)`` UTC; month = ``[day 1 00:00:00, day 1 of
  the next month 00:00:00)`` UTC. The session window is every row recorded for
  that ``session_id``, regardless of time. Naive datetimes are treated as UTC;
  ISO-8601 strings (including a trailing ``Z``) are accepted. Day and month
  totals cover all sessions.
* A row is created by :meth:`BudgetGuard.reserve` with state ``held`` and the
  estimated cost as its amount. Outstanding holds and settled rows both count
  toward caps: a hold at its estimate, a settled row at its actual cost.
  :meth:`BudgetGuard.settle` replaces the held amount with the actual cost.
  Rows count in the day/month window of their creation time (``created_at``),
  not their settlement time.
* :meth:`BudgetGuard.reserve` runs under ``BEGIN IMMEDIATE`` so the read of
  existing spend and the insert of the new hold are one atomic step across
  threads and processes. A denied reservation records nothing.
* Amounts must be finite and non-negative. Negative, NaN, infinite, boolean or
  non-numeric amounts raise ``ValueError``/``TypeError``. Costs are not rounded.
* ``settle`` records the true actual cost even if it exceeds a cap; remaining
  amounts can then go negative and later reservations are refused. Refusing to
  settle would silently lose spend.
* ``spend(session_id=None, now=None)`` counts held + settled rows. With
  ``session_id=None`` the session figure covers all sessions (the whole ledger);
  day and month always cover all sessions.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .models import BudgetDecision

_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget_reservations (
    reservation_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    amount TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('held', 'settled')),
    created_at TEXT NOT NULL,
    settled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_budget_reservations_session
    ON budget_reservations(session_id);
CREATE INDEX IF NOT EXISTS idx_budget_reservations_created
    ON budget_reservations(created_at);
"""


class BudgetError(Exception):
    """Base class for ledger state errors."""


class ReservationError(BudgetError):
    """The reservation is unknown, already settled, or cannot be released."""


@dataclass(frozen=True, slots=True)
class SpendTotals:
    """Spend totals (held + settled, in ``currency``) across UTC windows."""

    session: float
    day: float
    month: float


def _decimal(value: Any, name: str, *, allow_none: bool = False) -> Decimal | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} is required (pass None explicitly to mean unlimited)")
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} must be a number")
    try:
        amount = Decimal(str(value).strip()) if isinstance(value, str) else Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{name} must be a number") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    if amount < 0:
        raise ValueError(f"{name} must be non-negative")
    return amount


def _format_amount(amount: Decimal) -> str:
    """Fixed-point, human-readable amount without exponent notation."""
    text = format(amount, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _utc_now(now: datetime | str | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, datetime):
        moment = now
    elif isinstance(now, str):
        text = now.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError("now must be an ISO-8601 datetime, a datetime, or None") from None
    else:
        raise TypeError("now must be a datetime, an ISO-8601 string, or None")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _windows(moment: datetime) -> tuple[str, str, str, str]:
    """Return canonical ISO bounds for the UTC day and month containing moment."""
    day_start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    day_end = day_start + timedelta(days=1)
    month_start = day_start.replace(day=1)
    month_end = (month_start + timedelta(days=32)).replace(day=1)
    return _iso(day_start), _iso(day_end), _iso(month_start), _iso(month_end)


class BudgetGuard:
    """Atomic, persistent hard-cap ledger shared by Thalamus and core."""

    def __init__(
        self,
        path: str | Path,
        *,
        session_cap: Any,
        day_cap: Any,
        month_cap: Any,
        currency: str = "CNY",
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self._session_cap = _decimal(session_cap, "session_cap", allow_none=True)
        self._day_cap = _decimal(day_cap, "day_cap", allow_none=True)
        self._month_cap = _decimal(month_cap, "month_cap", allow_none=True)
        if not isinstance(currency, str) or not currency.strip():
            raise ValueError("currency must be a non-empty label")
        self.currency = currency.strip()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)
        finally:
            connection.close()

    @property
    def session_cap(self) -> Decimal | None:
        return self._session_cap

    @property
    def day_cap(self) -> Decimal | None:
        return self._day_cap

    @property
    def month_cap(self) -> Decimal | None:
        return self._month_cap

    def __repr__(self) -> str:
        return (
            f"BudgetGuard(path={str(self.path)!r}, session_cap={self._session_cap}, "
            f"day_cap={self._day_cap}, month_cap={self._month_cap}, currency={self.currency!r})"
        )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None)
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @staticmethod
    def _rows(connection: sqlite3.Connection) -> list[tuple[str, Decimal, str]]:
        rows = connection.execute(
            "SELECT session_id, amount, created_at FROM budget_reservations"
        ).fetchall()
        return [(str(row[0]), Decimal(row[1]), str(row[2])) for row in rows]

    def reserve(self, session_id: str, estimated_cost: Any, now: datetime | str | None = None) -> BudgetDecision:
        """Atomically check caps and record a hold, or deny and record nothing.

        On an allowed decision ``remaining_*`` are the amounts left after the new
        hold; on a denial they are the amounts remaining before the request.
        ``reason`` on denial names every exceeded cap and its remaining amount.
        """
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        cost = _decimal(estimated_cost, "estimated_cost")
        assert cost is not None
        moment = _utc_now(now)
        created_at = _iso(moment)
        day_start, day_end, month_start, month_end = _windows(moment)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                rows = self._rows(connection)
                session_total = Decimal("0")
                day_total = Decimal("0")
                month_total = Decimal("0")
                for row_session, amount, row_created in rows:
                    if row_session == session_id:
                        session_total += amount
                    if day_start <= row_created < day_end:
                        day_total += amount
                    if month_start <= row_created < month_end:
                        month_total += amount
                caps: list[tuple[str, Decimal | None, Decimal]] = [
                    ("session", self._session_cap, session_total),
                    ("day", self._day_cap, day_total),
                    ("month", self._month_cap, month_total),
                ]
                exceeded: list[str] = []
                before: dict[str, Decimal | None] = {}
                after: dict[str, Decimal | None] = {}
                for name, cap, total in caps:
                    if cap is None:
                        before[name] = None
                        after[name] = None
                        continue
                    before[name] = cap - total
                    if total + cost > cap:
                        exceeded.append(
                            f"{name} cap {self.currency} {_format_amount(cap)} exceeded: "
                            f"remaining {self.currency} {_format_amount(cap - total)}, "
                            f"requested {self.currency} {_format_amount(cost)}"
                        )
                    else:
                        after[name] = cap - (total + cost)
                if exceeded:
                    connection.execute("ROLLBACK")
                    return BudgetDecision(
                        allowed=False,
                        reason="budget denied: " + "; ".join(exceeded),
                        remaining_session=_as_float(before["session"]),
                        remaining_day=_as_float(before["day"]),
                        remaining_month=_as_float(before["month"]),
                        reservation_id=None,
                    )
                reservation_id = uuid.uuid4().hex
                connection.execute(
                    "INSERT INTO budget_reservations "
                    "(reservation_id, session_id, amount, state, created_at, settled_at) "
                    "VALUES (?, ?, ?, 'held', ?, NULL)",
                    (reservation_id, session_id, format(cost, "f"), created_at),
                )
                connection.execute("COMMIT")
                held_caps = [name for name, cap, _total in caps if cap is not None]
                if held_caps:
                    allowed_reason = "budget allowed: hold recorded within " + ", ".join(held_caps) + " cap(s)"
                else:
                    allowed_reason = "budget allowed: all caps are unlimited"
                return BudgetDecision(
                    allowed=True,
                    reason=allowed_reason,
                    remaining_session=_as_float(after["session"]),
                    remaining_day=_as_float(after["day"]),
                    remaining_month=_as_float(after["month"]),
                    reservation_id=reservation_id,
                )
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()

    def settle(self, reservation_id: str, actual_cost: Any, now: datetime | str | None = None) -> None:
        """Replace a held estimate with the actual cost (records overages honestly)."""
        if not isinstance(reservation_id, str) or not reservation_id.strip():
            raise ValueError("reservation_id must be a non-empty string")
        actual = _decimal(actual_cost, "actual_cost")
        assert actual is not None
        settled_at = _iso(_utc_now(now))
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT state FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if row is None:
                    raise ReservationError(f"unknown or released reservation: {reservation_id}")
                if row[0] == "settled":
                    raise ReservationError(f"reservation {reservation_id} is already settled")
                if row[0] != "held":
                    raise ReservationError(f"reservation {reservation_id} is not active (state={row[0]!r})")
                cursor = connection.execute(
                    "UPDATE budget_reservations SET amount = ?, state = 'settled', settled_at = ? "
                    "WHERE reservation_id = ? AND state = 'held'",
                    (format(actual, "f"), settled_at, reservation_id),
                )
                if cursor.rowcount != 1:
                    raise ReservationError(f"reservation {reservation_id} could not be settled")
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()

    def release(self, reservation_id: str) -> None:
        """Remove an outstanding hold. Settled spend can never be released."""
        if not isinstance(reservation_id, str) or not reservation_id.strip():
            raise ValueError("reservation_id must be a non-empty string")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT state FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if row is None:
                    raise ReservationError(f"unknown or released reservation: {reservation_id}")
                if row[0] == "settled":
                    raise ReservationError(
                        f"reservation {reservation_id} is already settled; committed spend cannot be released"
                    )
                if row[0] != "held":
                    raise ReservationError(f"reservation {reservation_id} is not active (state={row[0]!r})")
                cursor = connection.execute(
                    "DELETE FROM budget_reservations WHERE reservation_id = ? AND state = 'held'",
                    (reservation_id,),
                )
                if cursor.rowcount != 1:
                    raise ReservationError(f"reservation {reservation_id} could not be released")
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()

    def spend(self, session_id: str | None = None, now: datetime | str | None = None) -> SpendTotals:
        """Totals including outstanding holds and committed spend.

        ``session_id=None`` makes ``session`` the whole-ledger total; day and
        month always cover all sessions for the UTC windows containing ``now``.
        """
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
            raise ValueError("session_id must be a non-empty string or None")
        moment = _utc_now(now)
        day_start, day_end, month_start, month_end = _windows(moment)
        connection = self._connect()
        try:
            rows = self._rows(connection)
        finally:
            connection.close()
        session_total = Decimal("0")
        day_total = Decimal("0")
        month_total = Decimal("0")
        for row_session, amount, row_created in rows:
            if session_id is None or row_session == session_id:
                session_total += amount
            if day_start <= row_created < day_end:
                day_total += amount
            if month_start <= row_created < month_end:
                month_total += amount
        return SpendTotals(session=float(session_total), day=float(day_total), month=float(month_total))


def _as_float(amount: Decimal | None) -> float | None:
    return None if amount is None else float(amount)
