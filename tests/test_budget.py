"""Slice 3 tests: persistent hard-budget ledger (SQLite, stdlib only)."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion.budget import (
    BudgetError,
    BudgetGuard,
    ReservationError,
    SpendTotals,
)
from agape_companion.models import BudgetDecision

NOW = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)


class BudgetGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)
        self.db_path = self.tmp_path / "state" / "nested" / "budget.sqlite3"

    def guard(self, **overrides: object) -> BudgetGuard:
        caps: dict[str, object] = {"session_cap": 1.0, "day_cap": 2.0, "month_cap": 5.0}
        caps.update(overrides)
        return BudgetGuard(self.db_path, **caps)  # type: ignore[arg-type]

    def row_count(self) -> int:
        connection = sqlite3.connect(str(self.db_path))
        try:
            return int(connection.execute("SELECT COUNT(*) FROM budget_reservations").fetchone()[0])
        finally:
            connection.close()

    def test_exceptions_hierarchy(self) -> None:
        self.assertTrue(issubclass(ReservationError, BudgetError))

    def test_constructor_creates_parent_and_empty_ledger(self) -> None:
        self.assertFalse(self.db_path.parent.exists())
        guard = self.guard()
        self.assertTrue(self.db_path.is_file())
        self.assertEqual(guard.currency, "CNY")
        self.assertEqual(guard.spend("s1", now=NOW), SpendTotals(session=0.0, day=0.0, month=0.0))
        self.assertIn("BudgetGuard", repr(guard))

    def test_caps_are_exposed_read_only(self) -> None:
        guard = self.guard()
        self.assertEqual(
            (guard.session_cap, guard.day_cap, guard.month_cap),
            (Decimal("1.0"), Decimal("2.0"), Decimal("5.0")),
        )
        with self.assertRaises(AttributeError):
            guard.session_cap = Decimal("9")  # type: ignore[misc]
        unlimited = self.guard(session_cap=None, day_cap=None, month_cap=None)
        self.assertEqual(
            (unlimited.session_cap, unlimited.day_cap, unlimited.month_cap),
            (None, None, None),
        )

    def test_explicit_caps_are_required(self) -> None:
        with self.assertRaises(TypeError):
            BudgetGuard(self.db_path)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            BudgetGuard(self.db_path, session_cap=1.0, day_cap=1.0)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            BudgetGuard(self.db_path, session_cap=1.0, month_cap=1.0)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            BudgetGuard(self.db_path, day_cap=1.0, month_cap=1.0)  # type: ignore[call-arg]

    def test_reserve_allows_within_caps_and_returns_decision(self) -> None:
        guard = self.guard(session_cap=1.0, day_cap=2.0, month_cap=5.0)
        decision = guard.reserve("s1", 0.25, now=NOW)
        self.assertIsInstance(decision, BudgetDecision)
        self.assertTrue(decision.allowed)
        self.assertIsNotNone(decision.reservation_id)
        self.assertIn("allowed", decision.reason)
        self.assertAlmostEqual(decision.remaining_session or 0.0, 0.75)
        self.assertAlmostEqual(decision.remaining_day or 0.0, 1.75)
        self.assertAlmostEqual(decision.remaining_month or 0.0, 4.75)
        totals = guard.spend("s1", now=NOW)
        self.assertAlmostEqual(totals.session, 0.25)
        self.assertAlmostEqual(totals.day, 0.25)
        self.assertAlmostEqual(totals.month, 0.25)
        self.assertTrue(decision.__dataclass_params__.frozen)  # type: ignore[attr-defined]

    def test_zero_cost_reservation_is_allowed_and_records_zero(self) -> None:
        guard = self.guard(session_cap=0.0, day_cap=0.0, month_cap=0.0)
        denied = guard.reserve("s1", 0.01, now=NOW)
        self.assertFalse(denied.allowed)
        self.assertIsNone(denied.reservation_id)
        allowed = guard.reserve("s1", 0.0, now=NOW)
        self.assertTrue(allowed.allowed)
        self.assertIsNotNone(allowed.reservation_id)
        self.assertAlmostEqual(allowed.remaining_session or 0.0, 0.0)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.0)
        self.assertEqual(self.row_count(), 1)

    def test_zero_caps_refuse_positive_costs_naming_all_caps(self) -> None:
        guard = self.guard(session_cap=0.0, day_cap=0.0, month_cap=0.0)
        decision = guard.reserve("s1", 0.01, now=NOW)
        self.assertFalse(decision.allowed)
        for cap in ("session cap", "day cap", "month cap"):
            self.assertIn(cap, decision.reason)
        self.assertIn("remaining CNY 0", decision.reason)
        self.assertEqual(decision.remaining_session, 0.0)
        self.assertEqual(decision.remaining_day, 0.0)
        self.assertEqual(decision.remaining_month, 0.0)
        self.assertEqual(self.row_count(), 0)

    def test_holds_count_toward_caps_and_denial_records_nothing(self) -> None:
        guard = self.guard(session_cap=1.0, day_cap=2.0, month_cap=5.0)
        first = guard.reserve("s1", 0.5, now=NOW)
        second = guard.reserve("s1", 0.4, now=NOW)
        self.assertTrue(first.allowed and second.allowed)
        self.assertAlmostEqual(second.remaining_session or 0.0, 0.1)
        self.assertEqual(self.row_count(), 2)
        denied = guard.reserve("s1", 0.2, now=NOW)
        self.assertFalse(denied.allowed)
        self.assertIsNone(denied.reservation_id)
        self.assertIn("session cap", denied.reason)
        self.assertIn("remaining CNY 0.1", denied.reason)
        self.assertAlmostEqual(denied.remaining_session or 0.0, 0.1)
        self.assertEqual(self.row_count(), 2)
        totals = guard.spend("s1", now=NOW)
        self.assertAlmostEqual(totals.session, 0.9)
        self.assertAlmostEqual(totals.day, 0.9)
        self.assertAlmostEqual(totals.month, 0.9)

    def test_exact_decimal_arithmetic_at_cap_boundary(self) -> None:
        # Binary floats give 0.1 + 0.1 + 0.1 > 0.3; exact decimals must allow the third hold.
        guard = self.guard(session_cap=0.3, day_cap=0.3, month_cap=0.3)
        for index in range(3):
            decision = guard.reserve("s1", 0.1, now=NOW)
            self.assertTrue(decision.allowed, f"hold {index + 1} should fit exactly")
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.3)
        fourth = guard.reserve("s1", 0.000001, now=NOW)
        self.assertFalse(fourth.allowed)
        self.assertIn("remaining CNY 0", fourth.reason)

    def test_denial_lists_every_exceeded_cap_with_remaining(self) -> None:
        guard = self.guard(session_cap=0.5, day_cap=0.5, month_cap=0.5)
        self.assertTrue(guard.reserve("s1", 0.4, now=NOW).allowed)
        denied = guard.reserve("s1", 0.2, now=NOW)
        self.assertFalse(denied.allowed)
        for cap in ("session cap", "day cap", "month cap"):
            self.assertIn(cap, denied.reason)
        self.assertEqual(denied.reason.count("remaining CNY 0.1"), 3)
        self.assertAlmostEqual(denied.remaining_session or 0.0, 0.1)
        self.assertAlmostEqual(denied.remaining_day or 0.0, 0.1)
        self.assertAlmostEqual(denied.remaining_month or 0.0, 0.1)
        self.assertEqual(self.row_count(), 1)

    def test_session_cap_is_scoped_per_session(self) -> None:
        guard = self.guard(session_cap=0.5, day_cap=10.0, month_cap=10.0)
        self.assertTrue(guard.reserve("s1", 0.5, now=NOW).allowed)
        refused = guard.reserve("s1", 0.01, now=NOW)
        self.assertFalse(refused.allowed)
        self.assertIn("session cap", refused.reason)
        self.assertNotIn("day cap", refused.reason)
        other = guard.reserve("s2", 0.4, now=NOW)
        self.assertTrue(other.allowed)
        self.assertAlmostEqual(other.remaining_session or 0.0, 0.1)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.5)
        self.assertAlmostEqual(guard.spend("s2", now=NOW).session, 0.4)
        day = guard.spend("s1", now=NOW).day
        self.assertAlmostEqual(day, 0.9)
        self.assertAlmostEqual(guard.spend("s2", now=NOW).day, 0.9)
        self.assertAlmostEqual(guard.spend(now=NOW).session, 0.9)
        self.assertAlmostEqual(guard.spend(now=NOW).day, 0.9)
        self.assertAlmostEqual(guard.spend(now=NOW).month, 0.9)

    def test_day_cap_crossing_and_utc_midnight_boundary(self) -> None:
        guard = self.guard(session_cap=None, day_cap=1.0, month_cap=None)
        late = datetime(2026, 12, 15, 23, 59, 59, 999999, tzinfo=timezone.utc)
        next_day = datetime(2026, 12, 16, 0, 0, 0, tzinfo=timezone.utc)
        first = guard.reserve("s1", 0.6, now=late)
        self.assertTrue(first.allowed)
        self.assertIsNone(first.remaining_session)
        self.assertAlmostEqual(first.remaining_day or 0.0, 0.4)

        denied = guard.reserve("s1", 0.5, now=late)
        self.assertFalse(denied.allowed)
        self.assertIn("day cap CNY 1", denied.reason)
        self.assertIn("remaining CNY 0.4", denied.reason)
        self.assertNotIn("month cap", denied.reason)
        self.assertNotIn("session cap", denied.reason)
        self.assertIsNone(denied.remaining_session)
        self.assertAlmostEqual(denied.remaining_day or 0.0, 0.4)
        self.assertIsNone(denied.remaining_month)

        tomorrow = guard.reserve("s1", 0.5, now=next_day)
        self.assertTrue(tomorrow.allowed)
        self.assertAlmostEqual(tomorrow.remaining_day or 0.0, 0.5)

        at_late = guard.spend("s1", now=late)
        self.assertAlmostEqual(at_late.day, 0.6)
        self.assertAlmostEqual(at_late.month, 1.1)
        self.assertAlmostEqual(at_late.session, 1.1)
        at_next = guard.spend("s1", now=next_day)
        self.assertAlmostEqual(at_next.day, 0.5)
        self.assertAlmostEqual(at_next.month, 1.1)
        self.assertAlmostEqual(at_next.session, 1.1)
        # One microsecond before the new UTC day still belongs to the old day.
        just_before = guard.spend("s1", now=next_day - timedelta(microseconds=1))
        self.assertAlmostEqual(just_before.day, 0.6)

    def test_month_cap_crossing_and_utc_month_boundary(self) -> None:
        guard = self.guard(session_cap=None, day_cap=None, month_cap=1.0)
        december = datetime(2026, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
        january = datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        first = guard.reserve("s1", 0.6, now=december)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining_month or 0.0, 0.4)

        denied = guard.reserve("s1", 0.5, now=december)
        self.assertFalse(denied.allowed)
        self.assertIn("month cap CNY 1", denied.reason)
        self.assertIn("remaining CNY 0.4", denied.reason)
        self.assertNotIn("day cap", denied.reason)
        self.assertNotIn("session cap", denied.reason)
        self.assertAlmostEqual(denied.remaining_month or 0.0, 0.4)

        jan = guard.reserve("s1", 0.5, now=january)
        self.assertTrue(jan.allowed)
        self.assertAlmostEqual(jan.remaining_month or 0.0, 0.5)

        dec_totals = guard.spend("s1", now=december)
        self.assertAlmostEqual(dec_totals.month, 0.6)
        self.assertAlmostEqual(dec_totals.day, 0.6)
        self.assertAlmostEqual(dec_totals.session, 1.1)
        jan_totals = guard.spend("s1", now=january)
        self.assertAlmostEqual(jan_totals.month, 0.5)
        self.assertAlmostEqual(jan_totals.day, 0.5)
        self.assertAlmostEqual(jan_totals.session, 1.1)
        # One microsecond before January still belongs to December.
        self.assertAlmostEqual(guard.spend("s1", now=january - timedelta(microseconds=1)).month, 0.6)

    def test_unlimited_none_caps(self) -> None:
        guard = self.guard(session_cap=None, day_cap=None, month_cap=None)
        decision = guard.reserve("s1", 1_000_000_000, now=NOW)
        self.assertTrue(decision.allowed)
        self.assertIsNone(decision.remaining_session)
        self.assertIsNone(decision.remaining_day)
        self.assertIsNone(decision.remaining_month)
        self.assertIn("unlimited", decision.reason)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 1_000_000_000.0)

        mixed = self.guard(session_cap=0.5, day_cap=None, month_cap=None)
        second = mixed.reserve("s2", 0.25, now=NOW)
        self.assertTrue(second.allowed)
        self.assertAlmostEqual(second.remaining_session or 0.0, 0.25)
        self.assertIsNone(second.remaining_day)
        self.assertIsNone(second.remaining_month)

    def test_settle_replaces_hold_with_actual(self) -> None:
        guard = self.guard(session_cap=1.0, day_cap=1.0, month_cap=1.0)
        hold = guard.reserve("s1", 0.5, now=NOW)
        self.assertTrue(hold.allowed)
        guard.settle(hold.reservation_id or "", 0.3, now=NOW)
        totals = guard.spend("s1", now=NOW)
        self.assertAlmostEqual(totals.session, 0.3)
        self.assertAlmostEqual(totals.day, 0.3)
        self.assertAlmostEqual(totals.month, 0.3)
        connection = sqlite3.connect(str(self.db_path))
        try:
            row = connection.execute(
                "SELECT state, amount FROM budget_reservations WHERE reservation_id = ?",
                (hold.reservation_id,),
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row[0], "settled")
        self.assertEqual(float(row[1]), 0.3)
        # Remaining cap reflects the settled actual, not the original estimate.
        second = guard.reserve("s1", 0.7, now=NOW)
        self.assertTrue(second.allowed)
        self.assertAlmostEqual(second.remaining_session or 0.0, 0.0)
        self.assertFalse(guard.reserve("s1", 0.01, now=NOW).allowed)

    def test_settle_above_estimate_is_recorded_and_blocks_further_spend(self) -> None:
        guard = self.guard(session_cap=0.8, day_cap=0.8, month_cap=0.8)
        hold = guard.reserve("s1", 0.5, now=NOW)
        guard.settle(hold.reservation_id or "", 0.95, now=NOW)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.95)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).day, 0.95)
        refused = guard.reserve("s1", 0.01, now=NOW)
        self.assertFalse(refused.allowed)
        self.assertIn("session cap", refused.reason)
        self.assertIn("remaining CNY -0.15", refused.reason)
        self.assertAlmostEqual(refused.remaining_session or 0.0, -0.15)
        self.assertEqual(self.row_count(), 1)

    def test_double_settle_and_release_after_settle_fail_without_corruption(self) -> None:
        guard = self.guard()
        hold = guard.reserve("s1", 0.5, now=NOW)
        reservation_id = hold.reservation_id or ""
        guard.settle(reservation_id, 0.3, now=NOW)
        with self.assertRaises(ReservationError) as ctx:
            guard.settle(reservation_id, 0.4, now=NOW)
        self.assertIn("already settled", str(ctx.exception))
        with self.assertRaises(ReservationError) as release_ctx:
            guard.release(reservation_id)
        self.assertIn("already settled", str(release_ctx.exception))
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.3)
        self.assertEqual(self.row_count(), 1)

    def test_release_removes_hold_and_double_release_raises(self) -> None:
        guard = self.guard()
        hold = guard.reserve("s1", 0.5, now=NOW)
        self.assertEqual(self.row_count(), 1)
        guard.release(hold.reservation_id or "")
        self.assertEqual(self.row_count(), 0)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.0)
        with self.assertRaises(ReservationError) as ctx:
            guard.release(hold.reservation_id or "")
        self.assertIn("unknown or released", str(ctx.exception))
        with self.assertRaises(ReservationError) as settle_ctx:
            guard.settle(hold.reservation_id or "", 0.1, now=NOW)
        self.assertIn("unknown or released", str(settle_ctx.exception))
        # The released hold no longer consumes cap.
        again = guard.reserve("s1", 0.9, now=NOW)
        self.assertTrue(again.allowed)

    def test_unknown_reservation_ids_raise(self) -> None:
        guard = self.guard()
        with self.assertRaises(ReservationError):
            guard.settle("does-not-exist", 0.1, now=NOW)
        with self.assertRaises(ReservationError):
            guard.release("does-not-exist")
        with self.assertRaises(ValueError):
            guard.settle("", 0.1)
        with self.assertRaises(ValueError):
            guard.release("   ")

    def test_usage_and_holds_persist_across_instances(self) -> None:
        first = self.guard()
        settled = first.reserve("s1", 0.5, now=NOW)
        first.settle(settled.reservation_id or "", 0.35, now=NOW)
        outstanding = first.reserve("s1", 0.2, now=NOW)
        self.assertTrue(outstanding.allowed)

        second = self.guard()
        totals = second.spend("s1", now=NOW)
        self.assertAlmostEqual(totals.session, 0.55)  # 0.35 settled + 0.2 held
        self.assertAlmostEqual(totals.day, 0.55)
        self.assertAlmostEqual(totals.month, 0.55)

        # Second instance can settle a hold created by the first.
        second.settle(outstanding.reservation_id or "", 0.15, now=NOW)
        third = self.guard()
        self.assertAlmostEqual(third.spend("s1", now=NOW).session, 0.5)
        next_hold = third.reserve("s1", 0.45, now=NOW)
        self.assertTrue(next_hold.allowed)
        self.assertAlmostEqual(next_hold.remaining_session or 0.0, 0.05)
        denied = second.reserve("s1", 0.06, now=NOW)
        self.assertFalse(denied.allowed)
        self.assertIn("session cap", denied.reason)
        self.assertAlmostEqual(denied.remaining_session or 0.0, 0.05)

    def test_naive_datetimes_and_iso_strings_are_treated_as_utc(self) -> None:
        guard = self.guard()
        decision = guard.reserve("s1", 0.25, now=datetime(2026, 12, 15, 10, 0))
        self.assertTrue(decision.allowed)
        from_aware = guard.spend("s1", now=NOW)
        from_z = guard.spend("s1", now="2026-12-15T10:00:00Z")
        from_offset = guard.spend("s1", now="2026-12-15T17:00:00+07:00")
        for totals in (from_aware, from_z, from_offset):
            self.assertAlmostEqual(totals.session, 0.25)
            self.assertAlmostEqual(totals.day, 0.25)
            self.assertAlmostEqual(totals.month, 0.25)
        next_day = guard.spend("s1", now="2026-12-16T00:00:00Z")
        self.assertAlmostEqual(next_day.session, 0.25)
        self.assertAlmostEqual(next_day.day, 0.0)
        self.assertAlmostEqual(next_day.month, 0.25)
        with self.assertRaises(ValueError):
            guard.spend("s1", now="not-a-timestamp")
        with self.assertRaises(TypeError):
            guard.spend("s1", now=12345)  # type: ignore[arg-type]

    def test_invalid_costs_are_rejected_and_change_nothing(self) -> None:
        guard = self.guard()
        for bad in (-0.01, float("nan"), float("inf"), float("-inf"), "abc", "", True, None, object()):
            with self.subTest(cost=repr(bad)):
                with self.assertRaises((ValueError, TypeError)):
                    guard.reserve("s1", bad, now=NOW)
        self.assertEqual(self.row_count(), 0)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.0)

        hold = guard.reserve("s1", 0.5, now=NOW)
        reservation_id = hold.reservation_id or ""
        for bad in (-1, float("nan"), float("inf"), "x", True, None):
            with self.subTest(settle_cost=repr(bad)):
                with self.assertRaises((ValueError, TypeError)):
                    guard.settle(reservation_id, bad, now=NOW)
        # Failed settles leave the hold untouched and active.
        connection = sqlite3.connect(str(self.db_path))
        try:
            row = connection.execute(
                "SELECT state, amount FROM budget_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row[0], "held")
        self.assertAlmostEqual(float(row[1]), 0.5)
        guard.settle(reservation_id, 0.1, now=NOW)
        self.assertAlmostEqual(guard.spend("s1", now=NOW).session, 0.1)

    def test_invalid_constructor_values_are_rejected(self) -> None:
        for bad in (-1, float("nan"), float("inf"), "x", True, object()):
            with self.subTest(cap=repr(bad)):
                with self.assertRaises((ValueError, TypeError)):
                    BudgetGuard(self.db_path, session_cap=bad, day_cap=1.0, month_cap=1.0)
        with self.assertRaises(ValueError):
            BudgetGuard(self.db_path, session_cap=1.0, day_cap=1.0, month_cap=1.0, currency="")
        with self.assertRaises(ValueError):
            self.guard().reserve("", 0.1, now=NOW)
        with self.assertRaises(ValueError):
            self.guard().reserve("   ", 0.1, now=NOW)
        with self.assertRaises(ValueError):
            self.guard().spend("", now=NOW)

    def test_concurrent_reservations_never_exceed_cap(self) -> None:
        worker_count = 10
        guards = [
            self.guard(session_cap=1.0, day_cap=10.0, month_cap=10.0)
            for _ in range(worker_count)
        ]
        barrier = threading.Barrier(worker_count)
        results: list[BudgetDecision | None] = [None] * worker_count
        errors: list[BaseException] = []

        def worker(index: int) -> None:
            try:
                barrier.wait(timeout=10)
                results[index] = guards[index].reserve("shared", 0.3, now=NOW)
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(index,)) for index in range(worker_count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(errors, [])
        allowed = [decision for decision in results if decision is not None and decision.allowed]
        denied = [decision for decision in results if decision is not None and not decision.allowed]
        self.assertEqual(len(allowed), 3)
        self.assertEqual(len(denied), 7)
        self.assertEqual(len({decision.reservation_id for decision in allowed}), 3)
        for decision in denied:
            self.assertIn("session cap", decision.reason)
            self.assertIsNone(decision.reservation_id)
        self.assertAlmostEqual(self.guard(session_cap=1.0, day_cap=10.0, month_cap=10.0).spend("shared", now=NOW).session, 0.9)
        self.assertEqual(self.row_count(), 3)


if __name__ == "__main__":
    unittest.main()
