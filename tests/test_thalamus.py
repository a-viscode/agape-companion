"""Slice 3 tests: deterministic Thalamus routing + budget gate (no network)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion.budget import BudgetGuard
from agape_companion.thalamus import (
    DEEP_LENGTH_THRESHOLD,
    RouteDecision,
    TaskSignals,
    Thalamus,
)


class ThalamusTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)
        self.db_path = self.tmp_path / "budget.sqlite3"

    def guard(self, **overrides: object) -> BudgetGuard:
        caps: dict[str, object] = {"session_cap": 0.5, "day_cap": 1.0, "month_cap": 2.0}
        caps.update(overrides)
        return BudgetGuard(self.db_path, **caps)  # type: ignore[arg-type]

    # --- RouteDecision / TaskSignals shapes ---------------------------------

    def test_task_signals_and_route_decision_are_frozen(self) -> None:
        signals = TaskSignals(needs_tools=True)
        self.assertTrue(signals.needs_tools)
        self.assertFalse(signals.needs_deep_reasoning)
        self.assertIsNone(signals.notes)
        with self.assertRaises(FrozenInstanceError):
            signals.needs_tools = False  # type: ignore[misc]
        decision = RouteDecision(route="local", provider="ollama", model="gemma4:e4b", reason="x")
        with self.assertRaises(FrozenInstanceError):
            decision.route = "cloud"  # type: ignore[misc]
        self.assertIsNone(decision.reservation_id)
        self.assertIsNone(decision.estimated_cost)

    # --- Local routing --------------------------------------------------------

    def test_simple_chat_routes_local_without_budget(self) -> None:
        thalamus = Thalamus(budget=None)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            decision = thalamus.decide("Hi, how are you today?", session_id="s1")
        self.assertEqual(decision.route, "local")
        self.assertEqual(decision.provider, "ollama")
        self.assertEqual(decision.model, "gemma4:e4b")
        self.assertIn("local rule", decision.reason)
        self.assertIsNone(decision.reservation_id)
        self.assertIsNone(decision.estimated_cost)

    def test_local_routing_ignores_budget_and_never_reserves(self) -> None:
        guard = self.guard(session_cap=0.0, day_cap=0.0, month_cap=0.0)
        thalamus = Thalamus(budget=guard)
        decision = thalamus.decide("Hello there, tell me a joke.", session_id="s1", estimated_cloud_cost=0.9)
        self.assertEqual(decision.route, "local")
        self.assertEqual(decision.provider, "ollama")
        self.assertIsNone(decision.reservation_id)
        self.assertIsNone(decision.estimated_cost)
        self.assertEqual(guard.spend("s1").session, 0.0)

    def test_local_route_works_when_cloud_is_refused(self) -> None:
        guard = self.guard(session_cap=0.0)
        thalamus = Thalamus(budget=guard)
        cloud = thalamus.decide("Please debug this algorithm", session_id="s1", estimated_cloud_cost=0.1)
        self.assertEqual(cloud.route, "refuse")
        self.assertIn("session cap", cloud.reason)
        local = thalamus.decide("Good morning!", session_id="s1")
        self.assertEqual(local.route, "local")
        self.assertEqual(local.provider, "ollama")
        self.assertEqual(local.model, "gemma4:e4b")
        self.assertEqual(guard.spend("s1").session, 0.0)

    def test_custom_model_names(self) -> None:
        local_only = Thalamus(budget=None, local_model="local-x", cloud_model="cloud-y")
        self.assertEqual(local_only.decide("hello", session_id="s1").model, "local-x")
        cloud_capable = Thalamus(budget=self.guard(), local_model="local-x", cloud_model="cloud-y")
        decision = cloud_capable.decide("analyze this", session_id="s1", estimated_cloud_cost=0.01)
        self.assertEqual(decision.route, "cloud")
        self.assertEqual(decision.model, "cloud-y")

    # --- Deterministic classification ----------------------------------------

    def test_classify_is_deterministic_and_pure(self) -> None:
        thalamus = Thalamus()
        samples = [
            "hello",
            "Please analyze the trade-offs and debug this algorithm",
            "Here is code:\n```python\nprint('hi')\n```",
            "x" * DEEP_LENGTH_THRESHOLD,
        ]
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            for text in samples:
                first = thalamus.classify(text)
                second = thalamus.classify(text)
                self.assertEqual(first, second)
                self.assertEqual(first, Thalamus().classify(text))
        self.assertEqual(
            thalamus.decide("simple question?", session_id="s1"),
            thalamus.decide("simple question?", session_id="s1"),
        )

    def test_code_fence_escalates_to_tools_and_deep(self) -> None:
        thalamus = Thalamus()
        text = "Look at this snippet:\n```python\nprint('hello')\n```"
        signals = thalamus.classify(text)
        self.assertTrue(signals.needs_tools)
        self.assertTrue(signals.needs_deep_reasoning)
        self.assertIn("code fence", signals.notes or "")
        decision = Thalamus(budget=self.guard()).decide(text, session_id="s1", estimated_cloud_cost=0.02)
        self.assertEqual(decision.route, "cloud")
        self.assertEqual(decision.provider, "deepseek")

    def test_deep_work_keywords_route_cloud(self) -> None:
        thalamus = Thalamus()
        phrases = [
            "Please analyze the trade-offs of this design.",
            "debug my server startup",
            "Design a roadmap for the quarter",
            "Explain the root cause of this failure",
            "PROVE this theorem for me",
            "Compare these two approaches",
            "Refactor this function",
        ]
        for phrase in phrases:
            with self.subTest(phrase=phrase):
                signals = thalamus.classify(phrase)
                self.assertTrue(signals.needs_deep_reasoning, signals)
                self.assertIn("deep-work keyword", signals.notes or "")
        for phrase in ["Hi!", "What's the weather like?", "Thanks, that helps", "tell me a joke"]:
            with self.subTest(simple=phrase):
                signals = thalamus.classify(phrase)
                self.assertFalse(signals.needs_deep_reasoning, signals)
                self.assertFalse(signals.needs_tools, signals)
                self.assertIsNone(signals.notes)

    def test_tool_phrases_escalate_to_tools(self) -> None:
        thalamus = Thalamus()
        for text in [
            "Use a tool to check my calendar",
            "Please call the tool now",
            "Run this command for me",
            "Execute this script and show output",
            "I need a tool call here",
            "Show me the shell command",
        ]:
            with self.subTest(text=text):
                signals = thalamus.classify(text)
                self.assertTrue(signals.needs_tools, signals)
                self.assertIn("tool-work phrase", signals.notes or "")

    def test_length_threshold_is_deterministic_boundary(self) -> None:
        thalamus = Thalamus()
        short = "x" * (DEEP_LENGTH_THRESHOLD - 1)
        exact = "x" * DEEP_LENGTH_THRESHOLD
        short_signals = thalamus.classify(short)
        self.assertFalse(short_signals.needs_deep_reasoning, short_signals)
        self.assertFalse(short_signals.needs_tools, short_signals)
        self.assertIsNone(short_signals.notes)
        exact_signals = thalamus.classify(exact)
        self.assertTrue(exact_signals.needs_deep_reasoning)
        self.assertIn(f"length >= {DEEP_LENGTH_THRESHOLD} chars", exact_signals.notes or "")
        # Whitespace-only text is stripped before measuring and stays local.
        self.assertEqual(thalamus.decide("   \n\t" * 500, session_id="s1").route, "local")

    def test_explicit_signals_escalate_and_notes_are_preserved(self) -> None:
        thalamus = Thalamus()
        tools = thalamus.classify("hello", TaskSignals(needs_tools=True, notes="caller says tools"))
        self.assertTrue(tools.needs_tools)
        self.assertFalse(tools.needs_deep_reasoning)
        self.assertIn("caller says tools", tools.notes or "")
        self.assertIn("explicit signals.needs_tools", tools.notes or "")
        deep = thalamus.classify("hello", TaskSignals(needs_deep_reasoning=True))
        self.assertFalse(deep.needs_tools)
        self.assertTrue(deep.needs_deep_reasoning)
        both = thalamus.classify("hello", TaskSignals(needs_tools=True, needs_deep_reasoning=True))
        self.assertTrue(both.needs_tools and both.needs_deep_reasoning)
        combined = thalamus.classify("Please analyze this", TaskSignals(needs_tools=True))
        self.assertTrue(combined.needs_tools and combined.needs_deep_reasoning)
        self.assertIn("deep-work keyword", combined.notes or "")

    # --- Cloud routing through the budget -------------------------------------

    def test_explicit_tool_signal_reserves_budget_and_routes_cloud(self) -> None:
        guard = self.guard(session_cap=0.5, day_cap=1.0, month_cap=2.0)
        thalamus = Thalamus(budget=guard)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            decision = thalamus.decide(
                "Could you check that for me?",
                session_id="s1",
                estimated_cloud_cost=0.05,
                signals=TaskSignals(needs_tools=True),
            )
        self.assertEqual(decision.route, "cloud")
        self.assertEqual(decision.provider, "deepseek")
        self.assertEqual(decision.model, "deepseek-chat")
        self.assertIsNotNone(decision.reservation_id)
        self.assertEqual(decision.estimated_cost, 0.05)
        self.assertIn("allowed", decision.reason)
        self.assertIn("needs_tools", decision.reason)
        self.assertAlmostEqual(guard.spend("s1").session, 0.05)
        # The caller settles the reservation after the provider call.
        guard.settle(decision.reservation_id or "", 0.03)
        self.assertAlmostEqual(guard.spend("s1").session, 0.03)
        second = thalamus.decide(
            "hello",
            session_id="s1",
            estimated_cloud_cost=0.47,
            signals=TaskSignals(needs_deep_reasoning=True),
        )
        self.assertEqual(second.route, "cloud")
        self.assertIn("allowed", second.reason)

    def test_cloud_route_with_zero_estimate_still_gets_a_reservation(self) -> None:
        guard = self.guard()
        decision = Thalamus(budget=guard).decide("analyze this", session_id="s1")
        self.assertEqual(decision.route, "cloud")
        self.assertIsNotNone(decision.reservation_id)
        self.assertEqual(decision.estimated_cost, 0.0)
        self.assertEqual(guard.spend("s1").session, 0.0)
        guard.settle(decision.reservation_id or "", 0.02)
        self.assertAlmostEqual(guard.spend("s1").session, 0.02)

    def test_budget_denied_refuses_cloud_with_cap_reason_and_no_reservation(self) -> None:
        guard = self.guard(session_cap=0.05, day_cap=1.0, month_cap=1.0)
        existing = guard.reserve("s1", 0.05)
        self.assertTrue(existing.allowed)
        thalamus = Thalamus(budget=guard)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            decision = thalamus.decide(
                "Please debug this algorithm",
                session_id="s1",
                estimated_cloud_cost=0.06,
            )
        self.assertEqual(decision.route, "refuse")
        self.assertIsNone(decision.provider)
        self.assertIsNone(decision.model)
        self.assertIsNone(decision.reservation_id)
        self.assertIn("session cap", decision.reason)
        self.assertIn("remaining CNY 0", decision.reason)
        self.assertEqual(decision.estimated_cost, 0.06)
        self.assertAlmostEqual(guard.spend("s1").session, 0.05)
        connection_rows = guard.spend()
        self.assertAlmostEqual(connection_rows.session, 0.05)
        # Only the pre-existing hold exists; the refusal recorded nothing.
        import sqlite3

        connection = sqlite3.connect(str(self.db_path))
        try:
            count = connection.execute("SELECT COUNT(*) FROM budget_reservations").fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(count, 1)

    def test_budget_denied_by_day_cap_names_day_cap(self) -> None:
        guard = self.guard(session_cap=None, day_cap=1.0, month_cap=None)
        self.assertTrue(guard.reserve("other-session", 0.9).allowed)
        decision = Thalamus(budget=guard).decide(
            "Please analyze this",
            session_id="s1",
            estimated_cloud_cost=0.2,
        )
        self.assertEqual(decision.route, "refuse")
        self.assertIn("day cap", decision.reason)
        self.assertIn("remaining CNY 0.1", decision.reason)
        self.assertNotIn("session cap", decision.reason)
        self.assertIsNone(decision.reservation_id)

    def test_budget_denied_by_month_cap_names_month_cap(self) -> None:
        guard = self.guard(session_cap=None, day_cap=None, month_cap=0.1)
        self.assertTrue(guard.reserve("other-session", 0.08).allowed)
        decision = Thalamus(budget=guard).decide(
            "Please analyze this",
            session_id="s1",
            estimated_cloud_cost=0.05,
        )
        self.assertEqual(decision.route, "refuse")
        self.assertIn("month cap", decision.reason)
        self.assertIn("remaining CNY 0.02", decision.reason)
        self.assertIsNone(decision.reservation_id)

    def test_no_budget_guard_refuses_cloud_fail_closed(self) -> None:
        thalamus = Thalamus(budget=None)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            decision = thalamus.decide(
                "Please debug this algorithm",
                session_id="s1",
                estimated_cloud_cost=0.2,
            )
            tool_decision = thalamus.decide(
                "hello",
                session_id="s1",
                estimated_cloud_cost=0.1,
                signals=TaskSignals(needs_tools=True),
            )
        for refused in (decision, tool_decision):
            self.assertEqual(refused.route, "refuse")
            self.assertIsNone(refused.provider)
            self.assertIsNone(refused.model)
            self.assertIsNone(refused.reservation_id)
            self.assertIn("no budget guard", refused.reason)
            self.assertIn("fail closed", refused.reason)
        self.assertEqual(decision.estimated_cost, 0.2)

    def test_invalid_inputs_are_rejected(self) -> None:
        thalamus = Thalamus(budget=self.guard())
        with self.assertRaises(TypeError):
            thalamus.classify(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            thalamus.classify(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            thalamus.classify("hello", {"needs_tools": True})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            thalamus.decide(None, session_id="s1")  # type: ignore[arg-type]
        for bad in (-0.1, float("nan"), float("inf"), "cheap", True, None):
            with self.subTest(estimate=repr(bad)):
                with self.assertRaises((ValueError, TypeError)):
                    thalamus.decide("analyze this", session_id="s1", estimated_cloud_cost=bad)  # type: ignore[arg-type]
        # Invalid estimates are also rejected when no budget guard is configured.
        with self.assertRaises(ValueError):
            Thalamus(budget=None).decide("analyze this", session_id="s1", estimated_cloud_cost=-1.0)
        # No reservation was created by any of the rejected calls.
        self.assertEqual(thalamus.budget.spend("s1").session, 0.0)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
