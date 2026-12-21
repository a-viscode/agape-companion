"""Slice 5a tests: JSON-lines stdio sidecar (stdlib unittest, no network)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion import Companion
from agape_companion.budget import BudgetGuard
from agape_companion.providers import ProviderError, ProviderResult
from agape_companion.sidecar import (
    MAX_LINE_BYTES,
    Sidecar,
    handle_request,
    main,
    serve,
)

VALID_PLAN = """\
# Weekly Review

## Priorities
- Rest on Sunday.

## Open loops
- The budget report is still pending.

## Next actions
- Send the report request on Monday.
"""

DEEP_TEXT = "Please analyze and design a plan for this migration."


class FakeProvider:
    def __init__(
        self,
        text: str = "A careful reply.",
        *,
        provider: str = "ollama",
        model: str = "fake-local",
        error: BaseException | None = None,
        noise: str | None = None,
    ) -> None:
        self.text = text
        self.provider = provider
        self.model = model
        self.error = error
        self.noise = noise
        self.calls: list[Any] = []

    def chat(self, messages: Any, timeout: float | None = None) -> ProviderResult:
        self.calls.append(messages)
        if self.noise:
            print(self.noise)
        if self.error is not None:
            raise self.error
        return ProviderResult(text=self.text, provider=self.provider, model=self.model)


class SidecarTestBase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "install"
        self.local = FakeProvider("Local careful reply.", provider="ollama", model="fake-local")
        self.cloud = FakeProvider(
            "Cloud careful reply.", provider="deepseek", model="deepseek-chat"
        )
        self.clock = lambda: datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)

    def make_companion(
        self,
        *,
        cloud: Any = "default",
        caps: bool = True,
        local: Any = None,
        session_cap: float = 0.05,
        day_cap: float = 0.10,
        month_cap: float = 0.50,
        currency: str = "CNY",
    ) -> Companion:
        if cloud == "default":
            cloud = self.cloud
        kwargs: dict[str, Any] = {
            "local_provider": self.local if local is None else local,
            "cloud_provider": cloud,
            "now": self.clock,
        }
        if caps:
            kwargs.update(
                session_cap=session_cap,
                day_cap=day_cap,
                month_cap=month_cap,
                currency=currency,
            )
        return Companion.init(self.root, **kwargs)

    def exchange(
        self, companion: Any, payloads: list[Any], *, secrets: tuple[str, ...] = ()
    ) -> tuple[int, list[dict[str, Any]], str]:
        chunks: list[str] = []
        for payload in payloads:
            if isinstance(payload, str):
                chunks.append(payload)
            else:
                chunks.append(json.dumps(payload, ensure_ascii=False) + "\n")
        out = io.StringIO()
        code = Sidecar(companion, secrets=secrets).serve(io.StringIO("".join(chunks)), out)
        raw = out.getvalue()
        lines = raw.splitlines()
        return code, [json.loads(line) for line in lines], raw

    def run_main(
        self,
        argv: list[str],
        requests: list[dict[str, Any]],
        *,
        env: dict[str, str] | None = None,
        local_factory: Any = None,
        cloud_factory: Any = None,
    ) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        stdin = io.StringIO("".join(json.dumps(request) + "\n" for request in requests))
        code = main(
            argv,
            env={} if env is None else env,
            stdin=stdin,
            stdout=out,
            stderr=err,
            local_provider_factory=local_factory,
            cloud_provider_factory=cloud_factory,
        )
        return code, out.getvalue(), err.getvalue()


class ProtocolTests(SidecarTestBase):
    def test_ping_framing_ids_blank_lines_and_eof(self) -> None:
        companion = self.make_companion()
        raw = (
            "\n"
            "   \n"
            + json.dumps({"id": "a-1", "method": "ping"})
            + "\n"
            + json.dumps({"id": 7, "method": "ping", "params": {}})
            + "\n"
            + "\r\n"
        )
        out = io.StringIO()
        code = Sidecar(companion).serve(io.StringIO(raw), out)
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        first, second = (json.loads(line) for line in lines)
        self.assertEqual(first["id"], "a-1")
        self.assertIsInstance(first["id"], str)
        self.assertEqual(second["id"], 7)
        self.assertIsInstance(second["id"], int)
        for response in (first, second):
            self.assertTrue(response["ok"])
            result = response["result"]
            self.assertEqual(result["name"], "agape-companion")
            self.assertTrue(result["ok"])
            self.assertIsInstance(result["version"], str)
        self.assertEqual(first["result"]["root"], str(self.root.resolve()))
        self.assertEqual(self.local.calls, [])
        self.assertEqual(self.cloud.calls, [])

    def test_request_without_trailing_newline_and_empty_eof(self) -> None:
        companion = self.make_companion()
        out = io.StringIO()
        code = Sidecar(companion).serve(io.StringIO('{"id":1,"method":"ping"}'), out)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["id"], 1)
        out2 = io.StringIO()
        self.assertEqual(Sidecar(companion).serve(io.StringIO(""), out2), 0)
        self.assertEqual(out2.getvalue(), "")

    def test_remember_then_recall_across_requests_and_sqlite_restart(self) -> None:
        companion = self.make_companion()
        text = "Remember the blue notebook — 记住蓝色笔记本."
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": 1,
                    "method": "remember",
                    "params": {"session_id": "s1", "role": "user", "content": text},
                },
                {
                    "id": 2,
                    "method": "recall",
                    "params": {"query": "blue notebook", "limit": 5, "token_budget": 800},
                },
            ],
        )
        self.assertEqual(code, 0)
        turn_response, recall_response = responses
        self.assertTrue(turn_response["ok"], turn_response)
        self.assertTrue(recall_response["ok"], recall_response)
        turn = turn_response["result"]
        self.assertEqual(
            set(turn), {"turn_id", "session_id", "role", "content", "created_at"}
        )
        self.assertEqual(turn["content"], text)
        hits = recall_response["result"]["hits"]
        matching = [
            hit for hit in hits if hit.get("turn", {}).get("turn_id") == turn["turn_id"]
        ]
        self.assertEqual(len(matching), 1)
        hit = matching[0]
        self.assertEqual(hit["kind"], "turn")
        self.assertEqual(hit["text"], text)
        self.assertIn("score", hit)
        self.assertEqual(hit["turn"]["session_id"], "s1")
        self.assertEqual(hit["turn"]["role"], "user")
        # A fresh Companion on the same root (new connection) sees the SQLite turn.
        reopened = Companion.open(self.root)
        out = io.StringIO()
        request = {"id": "r", "method": "recall", "params": {"query": "blue notebook"}}
        serve(io.StringIO(json.dumps(request) + "\n"), out, reopened)
        again = json.loads(out.getvalue())
        self.assertTrue(again["ok"], again)
        self.assertTrue(
            any(
                h.get("turn", {}).get("turn_id") == turn["turn_id"]
                for h in again["result"]["hits"]
            )
        )
        self.assertEqual(self.local.calls, [])
        self.assertEqual(self.cloud.calls, [])

    def test_module_level_helpers(self) -> None:
        companion = self.make_companion()
        response = handle_request(companion, {"id": 42, "method": "ping"})
        self.assertEqual(response["id"], 42)
        self.assertTrue(response["ok"])
        self.assertFalse(handle_request(companion, {"id": 1})["ok"])
        out = io.StringIO()
        code = serve(io.StringIO('{"id":"x","method":"ping"}\n\n'), out, companion)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["id"], "x")


class ChatTests(SidecarTestBase):
    def test_chat_local_uses_lazy_fake_provider(self) -> None:
        companion = self.make_companion()
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": "c1",
                    "method": "chat",
                    "params": {"text": "hello there, how are you?", "session_id": "s-chat"},
                }
            ],
        )
        self.assertEqual(code, 0)
        response = responses[0]
        self.assertTrue(response["ok"], response)
        result = response["result"]
        self.assertEqual(result["text"], "Local careful reply.")
        self.assertEqual(result["route"], "local")
        self.assertEqual(result["provider"], "ollama")
        self.assertEqual(result["model"], "fake-local")
        self.assertEqual(result["cost"], 0.0)
        self.assertEqual(result["currency"], "CNY")
        self.assertIsNone(result["reservation_id"])
        self.assertIsInstance(result["reason"], str)
        self.assertIsInstance(result["memory"], list)
        self.assertEqual(len(self.local.calls), 1)
        self.assertEqual(self.cloud.calls, [])
        hits = companion.recall("hello", limit=10) + companion.recall("Local careful", limit=10)
        roles = {hit.turn.role for hit in hits if hit.turn is not None}
        self.assertEqual(roles, {"user", "assistant"})

    def test_chat_deep_without_budget_or_caps_refuses_without_cloud_call(self) -> None:
        companion = self.make_companion(caps=False, cloud=self.cloud)
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": 1,
                    "method": "chat",
                    "params": {"text": DEEP_TEXT, "session_id": "s-deep"},
                },
                {"id": 2, "method": "spend", "params": {"session_id": "s-deep"}},
            ],
        )
        self.assertEqual(code, 0)
        chat, spend_response = responses
        self.assertTrue(chat["ok"], chat)
        result = chat["result"]
        self.assertEqual(result["route"], "refuse")
        self.assertEqual(result["cost"], 0.0)
        self.assertEqual(result["currency"], "CNY")
        self.assertIsNone(result["provider"])
        self.assertIsNone(result["model"])
        self.assertIsNone(result["reservation_id"])
        self.assertIn("did not call any cloud provider", result["text"])
        self.assertIn("no budget guard", result["reason"])
        self.assertEqual(self.cloud.calls, [])
        self.assertEqual(self.local.calls, [])
        self.assertEqual(
            spend_response["result"],
            {
                "session": None,
                "day": None,
                "month": None,
                "currency": None,
                "configured": False,
                "session_cap": None,
                "day_cap": None,
                "month_cap": None,
                "cloud_ready": True,
            },
        )

    def test_chat_cloud_success_with_caps_settles_spend(self) -> None:
        companion = self.make_companion()
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": "cloud-1",
                    "method": "chat",
                    "params": {
                        "text": DEEP_TEXT,
                        "session_id": "s-cloud",
                        "estimated_cloud_cost": 0.02,
                        "actual_cost": 0.01,
                    },
                },
                {"id": "spend-1", "method": "spend", "params": {"session_id": "s-cloud"}},
                {"id": "spend-2", "method": "spend"},
            ],
        )
        self.assertEqual(code, 0)
        chat, spend_session, spend_all = responses
        self.assertTrue(chat["ok"], chat)
        result = chat["result"]
        self.assertEqual(result["route"], "cloud")
        self.assertEqual(result["provider"], "deepseek")
        self.assertEqual(result["model"], "deepseek-chat")
        self.assertEqual(result["text"], "Cloud careful reply.")
        self.assertEqual(result["cost"], 0.01)
        self.assertEqual(result["currency"], "CNY")
        self.assertIsInstance(result["reservation_id"], str)
        self.assertEqual(len(self.cloud.calls), 1)
        self.assertEqual(self.local.calls, [])
        totals = spend_session["result"]
        self.assertEqual(totals["configured"], True)
        self.assertEqual(totals["currency"], "CNY")
        self.assertAlmostEqual(totals["session"], 0.01)
        self.assertAlmostEqual(totals["day"], 0.01)
        self.assertAlmostEqual(totals["month"], 0.01)
        self.assertAlmostEqual(spend_all["result"]["session"], 0.01)

    def test_chat_cloud_reports_settled_estimate_when_actual_cost_is_absent(self) -> None:
        companion = self.make_companion()
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": "est-1",
                    "method": "chat",
                    "params": {
                        "text": DEEP_TEXT,
                        "session_id": "s-est",
                        "estimated_cloud_cost": 0.02,
                    },
                },
                {"id": "est-2", "method": "spend", "params": {"session_id": "s-est"}},
            ],
        )
        self.assertEqual(code, 0)
        chat, spend = responses
        self.assertTrue(chat["ok"], chat)
        self.assertEqual(chat["result"]["route"], "cloud")
        self.assertEqual(chat["result"]["cost"], 0.02)
        self.assertEqual(chat["result"]["currency"], "CNY")
        self.assertAlmostEqual(spend["result"]["session"], chat["result"]["cost"])
        self.assertEqual(spend["result"]["currency"], chat["result"]["currency"])

    def test_chat_reports_configured_budget_currency(self) -> None:
        companion = self.make_companion(currency="USD")
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": "cur-1",
                    "method": "chat",
                    "params": {"text": "hello there, how are you?", "session_id": "s-cur"},
                },
                {
                    "id": "cur-2",
                    "method": "chat",
                    "params": {
                        "text": DEEP_TEXT,
                        "session_id": "s-cur",
                        "estimated_cloud_cost": 0.02,
                    },
                },
            ],
        )
        self.assertEqual(code, 0)
        local, cloud = responses
        self.assertTrue(local["ok"], local)
        self.assertTrue(cloud["ok"], cloud)
        self.assertEqual(local["result"]["route"], "local")
        self.assertEqual(local["result"]["cost"], 0.0)
        self.assertEqual(local["result"]["currency"], "USD")
        self.assertEqual(cloud["result"]["route"], "cloud")
        self.assertEqual(cloud["result"]["cost"], 0.02)
        self.assertEqual(cloud["result"]["currency"], "USD")
        self.assertEqual(companion.budget.currency, "USD")

    def test_budget_denial_refuses_without_cloud_call(self) -> None:
        companion = self.make_companion(session_cap=0.01, day_cap=0.01, month_cap=0.01)
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": "d1",
                    "method": "chat",
                    "params": {
                        "text": DEEP_TEXT,
                        "session_id": "s-deny",
                        "estimated_cloud_cost": 0.02,
                    },
                },
                {"id": "d2", "method": "spend", "params": {"session_id": "s-deny"}},
            ],
        )
        self.assertEqual(code, 0)
        chat, spend_response = responses
        self.assertTrue(chat["ok"], chat)
        result = chat["result"]
        self.assertEqual(result["route"], "refuse")
        self.assertEqual(result["cost"], 0.0)
        self.assertEqual(result["currency"], "CNY")
        self.assertIsNone(result["provider"])
        self.assertIsNone(result["reservation_id"])
        self.assertIn("budget", result["reason"].lower())
        self.assertIn("no cloud spend was made", result["text"])
        self.assertEqual(self.cloud.calls, [])
        spend = spend_response["result"]
        self.assertEqual(spend["configured"], True)
        self.assertEqual(spend["session"], 0.0)
        self.assertEqual(spend["day"], 0.0)
        self.assertEqual(spend["month"], 0.0)

    def test_weekly_review_with_fake_local_provider_writes_plan(self) -> None:
        local = FakeProvider(VALID_PLAN, provider="ollama", model="fake-local")
        companion = self.make_companion(local=local)
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": "w1",
                    "method": "weekly_review",
                    "params": {
                        "notes": "Rest on Sunday. Send the budget report Monday.",
                        "today": "2026-12-15",
                    },
                }
            ],
        )
        self.assertEqual(code, 0)
        response = responses[0]
        self.assertTrue(response["ok"], response)
        result = response["result"]
        self.assertEqual(
            set(result), {"runbook", "path", "text", "provider", "model", "route"}
        )
        self.assertEqual(result["runbook"], "weekly-review")
        self.assertEqual(result["path"], "plans/2026-12-15-weekly-review.md")
        self.assertEqual(result["provider"], "ollama")
        self.assertEqual(result["model"], "fake-local")
        self.assertEqual(result["route"], "local")
        plan = companion.vault.root / result["path"]
        self.assertTrue(plan.is_file())
        self.assertEqual(plan.read_text(encoding="utf-8"), result["text"])
        self.assertEqual(len(local.calls), 1)
        self.assertEqual(self.cloud.calls, [])

    def test_chat_agape_review_command_runs_local_runbook_and_reports_local_zero_cost(self) -> None:
        local = FakeProvider(VALID_PLAN, provider="ollama", model="fake-local")
        companion = self.make_companion(local=local)
        code, responses, _ = self.exchange(
            companion,
            [
                {
                    "id": "r1",
                    "method": "chat",
                    "params": {
                        "text": "/agape-review Rest on Sunday. Send the budget report Monday.",
                        "session_id": "s-chat-review",
                    },
                }
            ],
        )
        self.assertEqual(code, 0)
        response = responses[0]
        self.assertTrue(response["ok"], response)
        result = response["result"]
        self.assertEqual(result["route"], "local")
        self.assertEqual(result["provider"], "ollama")
        self.assertEqual(result["model"], "fake-local")
        self.assertEqual(result["cost"], 0.0)
        self.assertEqual(result["currency"], "CNY")
        self.assertIsNone(result["reservation_id"])
        self.assertEqual(result["reason"], "weekly-review runbook")
        self.assertEqual(result["memory"], [])
        self.assertIn("plans/2026-12-15-weekly-review.md", result["text"])
        self.assertIn(VALID_PLAN.strip(), result["text"])
        plan = companion.vault.root / "plans" / "2026-12-15-weekly-review.md"
        self.assertEqual(plan.read_text(encoding="utf-8"), VALID_PLAN)
        self.assertEqual(len(local.calls), 1)
        self.assertIn("Rest on Sunday.", local.calls[0][0]["content"])
        self.assertEqual(self.cloud.calls, [])
        self.assertEqual(
            companion.memory.recent_turns("s-chat-review", limit=10, token_budget=10_000), []
        )


class RobustnessTests(SidecarTestBase):
    def test_invalid_json_and_envelopes(self) -> None:
        companion = self.make_companion()
        payloads: list[Any] = [
            "{not json}\n",
            "[1, 2, 3]\n",
            "42\n",
            '"hello"\n',
            "null\n",
            json.dumps({"method": "ping"}) + "\n",  # missing id
            json.dumps({"id": 1.5, "method": "ping"}) + "\n",  # bad id type
            json.dumps({"id": True, "method": "ping"}) + "\n",
            json.dumps({"id": "m1", "method": 9}) + "\n",  # bad method type
            json.dumps({"id": "p1", "method": "ping", "params": []}) + "\n",
        ]
        code, responses, _ = self.exchange(companion, payloads)
        self.assertEqual(code, 0)
        self.assertEqual(len(responses), len(payloads))
        self.assertEqual(responses[0]["error"]["code"], "invalid_json")
        self.assertIsNone(responses[0]["id"])
        for response in responses[1:5]:
            self.assertFalse(response["ok"])
            self.assertIsNone(response["id"])
            self.assertEqual(response["error"]["code"], "invalid_request")
        for response in responses[5:8]:
            self.assertFalse(response["ok"])
            self.assertIsNone(response["id"])
            self.assertEqual(response["error"]["code"], "invalid_request")
        self.assertEqual(responses[8]["id"], "m1")
        self.assertEqual(responses[8]["error"]["code"], "invalid_request")
        self.assertEqual(responses[9]["id"], "p1")
        self.assertEqual(responses[9]["error"]["code"], "invalid_params")
        self.assertEqual(self.local.calls, [])
        self.assertEqual(self.cloud.calls, [])

    def test_unknown_method_and_invalid_params(self) -> None:
        companion = self.make_companion()
        payloads = [
            {"id": 1, "method": "no_such_method", "params": {}},
            {"id": 2, "method": "remember", "params": {"session_id": "s"}},
            {"id": 3, "method": "recall", "params": {}},
            {"id": 4, "method": "chat", "params": {}},
            {"id": 5, "method": "weekly_review", "params": {}},
            {"id": 6, "method": "chat", "params": {"text": "hello", "limit": "5"}},
            {"id": 7, "method": "chat", "params": {"text": "hello", "estimated_cloud_cost": -0.1}},
            {"id": 8, "method": "chat", "params": {"text": "hello", "actual_cost": -1}},
            {
                "id": 9,
                "method": "remember",
                "params": {"session_id": "s", "role": "user", "content": "   "},
            },
            {"id": 10, "method": "spend", "params": {"session_id": ""}},
            {"id": 11, "method": "recall", "params": {"query": "x", "limit": -1}},
            {"id": 12, "method": "recall", "params": {"query": "x", "token_budget": True}},
        ]
        code, responses, _ = self.exchange(companion, payloads)
        self.assertEqual(code, 0)
        for request, response in zip(payloads, responses):
            self.assertFalse(response["ok"])
            self.assertEqual(response["id"], request["id"])
        self.assertEqual(responses[0]["error"]["code"], "method_not_found")
        self.assertIn("no_such_method", responses[0]["error"]["message"])
        for response in responses[1:]:
            self.assertEqual(response["error"]["code"], "invalid_params", response)
        self.assertEqual(self.local.calls, [])
        self.assertEqual(self.cloud.calls, [])

    def test_oversized_line_rejected_and_next_request_served(self) -> None:
        companion = self.make_companion()
        big = (
            json.dumps(
                {
                    "id": "big",
                    "method": "remember",
                    "params": {
                        "session_id": "s",
                        "role": "user",
                        "content": "x" * MAX_LINE_BYTES,
                    },
                }
            )
            + "\n"
        )
        self.assertGreater(len(big), MAX_LINE_BYTES)
        normal = json.dumps({"id": "small", "method": "ping"}) + "\n"
        out = io.StringIO()
        code = Sidecar(companion).serve(io.StringIO(big + normal), out)
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        first, second = (json.loads(line) for line in lines)
        self.assertFalse(first["ok"])
        self.assertIsNone(first["id"])
        self.assertEqual(first["error"]["code"], "request_too_large")
        self.assertEqual(second["id"], "small")
        self.assertTrue(second["ok"])
        # Oversized final line without a newline is rejected at EOF without crashing.
        out2 = io.StringIO()
        code2 = Sidecar(companion).serve(io.StringIO(big.rstrip("\n")), out2)
        self.assertEqual(code2, 0)
        lines2 = out2.getvalue().splitlines()
        self.assertEqual(len(lines2), 1)
        self.assertEqual(json.loads(lines2[0])["error"]["code"], "request_too_large")
        self.assertEqual(companion.recall("x" * 20), [])

    def test_unknown_exception_is_sanitized_internal_error(self) -> None:
        class Broken:
            config = None

            def recall(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("secret detail should not leak")

        code, responses, _ = self.exchange(
            Broken(), [{"id": "x", "method": "recall", "params": {"query": "q"}}]
        )
        self.assertEqual(code, 0)
        self.assertEqual(responses[0]["error"]["code"], "internal_error")
        self.assertNotIn("secret detail", responses[0]["error"]["message"])
        self.assertIn("RuntimeError", responses[0]["error"]["message"])

    def test_cloud_error_with_fake_key_is_redacted_and_control_escaped(self) -> None:
        key = "sk-fake-secret-key-12345"
        failing_cloud = FakeProvider(
            error=ProviderError(
                f"upstream echoed {key} \x1b[31mred\x07\nnext", provider="deepseek"
            )
        )
        called: list[str] = []

        def cloud_factory(received: str) -> Any:
            called.append(received)
            return failing_cloud

        request = {
            "id": "chat-err",
            "method": "chat",
            "params": {"text": DEEP_TEXT, "session_id": "s-err"},
        }
        code, raw_out, raw_err = self.run_main(
            [
                "--root",
                str(self.root),
                "--init",
                "--session-cap",
                "1",
                "--day-cap",
                "2",
                "--month-cap",
                "5",
            ],
            [request],
            env={"DEEPSEEK_API_KEY": key},
            local_factory=lambda: self.local,
            cloud_factory=cloud_factory,
        )
        self.assertEqual(code, 0, raw_err)
        self.assertEqual(called, [key])
        self.assertNotIn(key, raw_out)
        self.assertNotIn(key, raw_err)
        lines = raw_out.splitlines()
        self.assertEqual(len(lines), 1)
        response = json.loads(lines[0])
        self.assertEqual(response["id"], "chat-err")
        self.assertFalse(response["ok"])
        error = response["error"]
        self.assertEqual(error["code"], "provider_error")
        message = error["message"]
        self.assertIn("[redacted]", message)
        self.assertNotIn("\x1b", message)
        self.assertNotIn("\x07", message)
        self.assertNotIn("\n", message)
        self.assertIn("\\u001b", message)
        self.assertNotIn(key, message)
        self.assertEqual(self.local.calls, [])
        self.assertEqual(len(failing_cloud.calls), 1)
        guard = BudgetGuard(
            self.root / "budget.sqlite3", session_cap=1, day_cap=2, month_cap=5
        )
        totals = guard.spend(session_id="s-err")
        self.assertEqual((totals.session, totals.day, totals.month), (0.0, 0.0, 0.0))

    def test_partial_caps_is_startup_error_and_help_works(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        key = "sk-fake-partial-key"
        code = main(
            ["--root", str(self.root), "--session-cap", "1"],
            env={"DEEPSEEK_API_KEY": key},
            stdin=io.StringIO('{"id":1,"method":"ping"}\n'),
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("--session-cap", err.getvalue())
        self.assertNotIn(key, err.getvalue())
        help_out = io.StringIO()
        with self.assertRaises(SystemExit) as raised, redirect_stdout(help_out):
            main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        text = help_out.getvalue()
        for flag in (
            "--root",
            "--host",
            "--model",
            "--cloud-model",
            "--base-url",
            "--session-cap",
            "--day-cap",
            "--month-cap",
            "--currency",
            "--local-timeout",
            "--vault-dir",
            "--init",
        ):
            self.assertIn(flag, text)
        self.assertIn("usage:", text)

    def test_init_flag_creates_fresh_install_and_refuses_existing(self) -> None:
        request = {"id": "i1", "method": "ping"}
        code, raw_out, raw_err = self.run_main(
            ["--root", str(self.root), "--init"],
            [request],
            env={},
            local_factory=lambda: self.local,
        )
        self.assertEqual(code, 0, raw_err)
        response = json.loads(raw_out)
        self.assertTrue(response["ok"], response)
        self.assertEqual(response["result"]["root"], str(self.root.resolve()))
        self.assertTrue((self.root / "vault").is_dir())
        out = io.StringIO()
        err = io.StringIO()
        code = main(
            ["--root", str(self.root), "--init"],
            env={},
            stdin=io.StringIO(json.dumps(request) + "\n"),
            stdout=out,
            stderr=err,
            local_provider_factory=lambda: self.local,
        )
        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("error", err.getvalue())

    def test_vault_dir_flag_init_remember_recall_and_ping_root_is_data_root(self) -> None:
        data_root = self.root / "agape-data"
        vault_dir = self.root / "agape-vault"
        code, raw_out, raw_err = self.run_main(
            ["--root", str(data_root), "--vault-dir", str(vault_dir), "--init"],
            [{"id": "v1", "method": "ping"}],
            env={},
            local_factory=lambda: self.local,
        )
        self.assertEqual(code, 0, raw_err)
        response = json.loads(raw_out)
        self.assertTrue(response["ok"], response)
        self.assertEqual(response["result"]["root"], str(data_root.resolve()))
        self.assertEqual(response["result"]["vault"], str(vault_dir.resolve()))
        self.assertTrue((vault_dir / "anchors" / "agape.md").is_file())
        self.assertFalse((data_root / "vault").exists())
        code, raw_out, raw_err = self.run_main(
            ["--root", str(data_root), "--vault-dir", str(vault_dir)],
            [
                {
                    "id": "v2",
                    "method": "remember",
                    "params": {
                        "session_id": "s1",
                        "role": "user",
                        "content": "Separate vault turn.",
                    },
                },
                {"id": "v3", "method": "recall", "params": {"query": "Separate vault turn"}},
            ],
            env={},
            local_factory=lambda: self.local,
        )
        self.assertEqual(code, 0, raw_err)
        lines = [json.loads(line) for line in raw_out.splitlines()]
        self.assertTrue(all(line["ok"] for line in lines), lines)
        self.assertEqual(len(lines[1]["result"]["hits"]), 1)
        self.assertTrue((data_root / "memory.sqlite3").is_file())
        self.assertFalse((vault_dir / "memory.sqlite3").exists())

    def test_local_timeout_flag_reaches_local_provider(self) -> None:
        from unittest import mock

        Companion.init(self.root)
        captured: list[dict[str, Any]] = []

        class FakeLocal:
            provider = "ollama"
            model = "gemma4:e4b"

            def __init__(self, **kwargs: Any) -> None:
                captured.append(kwargs)

            def chat(self, messages: Any, timeout: float | None = None) -> ProviderResult:
                return ProviderResult(text="Local reply.", provider="ollama", model="gemma4:e4b")

        request = {"id": "t1", "method": "chat", "params": {"text": "Hello there"}}
        with mock.patch("agape_companion.sidecar.LocalOllamaProvider", FakeLocal):
            code, raw_out, raw_err = self.run_main(
                ["--root", str(self.root), "--local-timeout", "512.5"], [request], env={}
            )
            self.assertEqual(code, 0, raw_err)
            response = json.loads(raw_out)
            self.assertTrue(response["ok"], response)
            self.assertEqual(response["result"]["text"], "Local reply.")
            self.assertEqual(captured, [{
                "host": "http://localhost:11434",
                "model": "gemma4:e4b",
                "timeout": 512.5,
            }])
            code, raw_out, raw_err = self.run_main(
                ["--root", str(self.root)], [request], env={}
            )
            self.assertEqual(code, 0, raw_err)
            self.assertEqual(captured[-1], {
                "host": "http://localhost:11434",
                "model": "gemma4:e4b",
            })
            code, raw_out, raw_err = self.run_main(
                ["--root", str(self.root), "--local-timeout", "0"], [request], env={}
            )
            self.assertEqual(code, 2)
            self.assertEqual(raw_out, "")
            self.assertIn("--local-timeout", raw_err)

    def test_stray_library_print_does_not_corrupt_protocol_stdout(self) -> None:
        noisy = FakeProvider("Noisy reply.", noise="STRAY-LIBRARY-LOG")
        Companion.init(self.root)
        stderr_capture = io.StringIO()
        with redirect_stderr(stderr_capture):
            code, raw_out, raw_err = self.run_main(
                ["--root", str(self.root)],
                [{"id": "n1", "method": "chat", "params": {"text": "hello there"}}],
                env={},
                local_factory=lambda: noisy,
            )
        self.assertEqual(code, 0, raw_err)
        lines = raw_out.splitlines()
        self.assertEqual(len(lines), 1)
        response = json.loads(lines[0])
        self.assertTrue(response["ok"], response)
        self.assertEqual(response["result"]["text"], "Noisy reply.")
        self.assertNotIn("STRAY-LIBRARY-LOG", raw_out)
        self.assertIn("STRAY-LIBRARY-LOG", stderr_capture.getvalue())


    def test_read_only_vault_and_cloud_privacy_flags_reach_companion(self) -> None:
        own_vault = self.root.parent / "own-vault"
        external = self.root.parent / "External_Vault"
        (external / "notes").mkdir(parents=True)
        (external / "notes" / "atlas.md").write_text(
            "# Personal notes\n\n"
            "External sentinel: the atlas lamp belongs to an external vault. Analyze notes carefully.\n",
            encoding="utf-8",
        )
        requests = [
            {"id": 1, "method": "ping", "params": {}},
            {"id": 2, "method": "recall", "params": {"query": "atlas lamp"}},
            {
                "id": 3,
                "method": "chat",
                "params": {"text": "Please analyze what I noted about the atlas lamp."},
            },
        ]
        code, out, err = self.run_main(
            [
                "--root", str(self.root), "--vault-dir", str(own_vault), "--init",
                "--read-only-vault", str(external), "--read-only-vault", str(external),
                "--allow-external-memory-to-cloud",
                "--session-cap", "1", "--day-cap", "2", "--month-cap", "3",
            ],
            requests,
            env={"DEEPSEEK_API_KEY": "sk-test-sidecar-flag"},
            local_factory=lambda: self.local,
            cloud_factory=lambda key: self.cloud,
        )
        self.assertEqual((code, err), (0, ""), out)
        responses = [json.loads(line) for line in out.splitlines()]
        ping = responses[0]["result"]
        self.assertEqual(ping["read_only_vaults"], 1)
        self.assertIs(ping["allow_external_memory_to_cloud"], True)
        hits = responses[1]["result"]["hits"]
        self.assertTrue(
            any(h["source"] == "external:External_Vault/notes/atlas.md" for h in hits)
        )
        self.assertEqual(responses[2]["result"]["route"], "cloud")
        cloud_system = self.cloud.calls[0][0]["content"]
        self.assertIn("External sentinel: the atlas lamp", cloud_system)
        self.assertIn("external:External_Vault/notes/atlas.md#L", cloud_system)


class WiringTests(SidecarTestBase):
    def test_spend_reports_caps_readiness_and_never_the_key(self) -> None:
        Companion.init(self.root)
        caps_argv = [
            "--root",
            str(self.root),
            "--session-cap",
            "0.05",
            "--day-cap",
            "0.10",
            "--month-cap",
            "0.50",
        ]

        ready_key = "sk-fake-status-key-ready"
        code, raw_out, raw_err = self.run_main(
            caps_argv,
            [{"id": "s1", "method": "spend"}],
            env={"DEEPSEEK_API_KEY": ready_key},
            local_factory=lambda: self.local,
            cloud_factory=lambda key: self.cloud,
        )
        self.assertEqual(code, 0, raw_err)
        ready = json.loads(raw_out.splitlines()[0])["result"]
        self.assertEqual(
            ready,
            {
                "session": 0.0,
                "day": 0.0,
                "month": 0.0,
                "currency": "CNY",
                "configured": True,
                "session_cap": 0.05,
                "day_cap": 0.1,
                "month_cap": 0.5,
                "cloud_ready": True,
            },
        )
        self.assertNotIn(ready_key, raw_out + raw_err)

        code, raw_out, raw_err = self.run_main(
            caps_argv,
            [{"id": "s2", "method": "spend"}],
            env={},
            local_factory=lambda: self.local,
            cloud_factory=lambda key: self.cloud,
        )
        self.assertEqual(code, 0, raw_err)
        missing_key = json.loads(raw_out.splitlines()[0])["result"]
        self.assertEqual(missing_key["configured"], True)
        self.assertIs(missing_key["cloud_ready"], False)
        self.assertEqual(
            (missing_key["session_cap"], missing_key["day_cap"], missing_key["month_cap"]),
            (0.05, 0.1, 0.5),
        )

        no_caps_key = "sk-fake-status-key-no-caps"
        code, raw_out, raw_err = self.run_main(
            ["--root", str(self.root)],
            [{"id": "s3", "method": "spend"}],
            env={"DEEPSEEK_API_KEY": no_caps_key},
            local_factory=lambda: self.local,
            cloud_factory=lambda key: self.cloud,
        )
        self.assertEqual(code, 0, raw_err)
        no_caps = json.loads(raw_out.splitlines()[0])["result"]
        self.assertEqual(
            no_caps,
            {
                "session": None,
                "day": None,
                "month": None,
                "currency": None,
                "configured": False,
                "session_cap": None,
                "day_cap": None,
                "month_cap": None,
                "cloud_ready": False,
            },
        )
        self.assertNotIn(no_caps_key, raw_out + raw_err)

    def test_cloud_wiring_requires_key_and_all_caps(self) -> None:
        Companion.init(self.root)  # empty vault, no budget; main reopens this install
        requested_keys: list[str] = []

        def cloud_factory(received: str) -> Any:
            requested_keys.append(received)
            return self.cloud

        # 1. Key present but no caps -> no budget guard -> refuse, cloud never built.
        code, raw_out, raw_err = self.run_main(
            ["--root", str(self.root)],
            [
                {"id": "n1", "method": "chat", "params": {"text": DEEP_TEXT, "session_id": "s1"}},
                {"id": "n2", "method": "spend", "params": {"session_id": "s1"}},
            ],
            env={"DEEPSEEK_API_KEY": "sk-fake-wiring-key"},
            local_factory=lambda: self.local,
            cloud_factory=cloud_factory,
        )
        self.assertEqual(code, 0, raw_err)
        responses = [json.loads(line) for line in raw_out.splitlines()]
        self.assertEqual(requested_keys, [])
        self.assertTrue(responses[0]["ok"], responses[0])
        self.assertEqual(responses[0]["result"]["route"], "refuse")
        self.assertEqual(self.cloud.calls, [])
        self.assertEqual(responses[1]["result"]["configured"], False)
        self.assertNotIn("sk-fake-wiring-key", raw_out + raw_err)

        # 2. All caps but no key -> cloud provider not configured; clean error, no calls/spend.
        caps_argv = [
            "--root",
            str(self.root),
            "--session-cap",
            "1",
            "--day-cap",
            "2",
            "--month-cap",
            "5",
        ]
        code, raw_out, raw_err = self.run_main(
            caps_argv,
            [
                {"id": "k1", "method": "chat", "params": {"text": DEEP_TEXT, "session_id": "s2"}},
                {"id": "k2", "method": "spend", "params": {"session_id": "s2"}},
            ],
            env={},
            local_factory=lambda: self.local,
            cloud_factory=cloud_factory,
        )
        self.assertEqual(code, 0, raw_err)
        responses = [json.loads(line) for line in raw_out.splitlines()]
        self.assertEqual(requested_keys, [])
        self.assertFalse(responses[0]["ok"])
        self.assertEqual(responses[0]["error"]["code"], "provider_error")
        self.assertEqual(responses[1]["result"]["configured"], True)
        self.assertEqual(responses[1]["result"]["session"], 0.0)
        self.assertEqual(responses[1]["result"]["day"], 0.0)
        self.assertEqual(responses[1]["result"]["month"], 0.0)
        self.assertEqual(self.cloud.calls, [])
        self.assertEqual(self.local.calls, [])

        # 3. Key + all caps -> cloud built lazily on cloud chat and settles spend.
        key = "sk-fake-wiring-key-67890"
        code, raw_out, raw_err = self.run_main(
            caps_argv,
            [
                {
                    "id": "c1",
                    "method": "chat",
                    "params": {
                        "text": DEEP_TEXT,
                        "session_id": "s3",
                        "estimated_cloud_cost": 0.02,
                        "actual_cost": 0.015,
                    },
                },
                {"id": "c2", "method": "spend", "params": {"session_id": "s3"}},
            ],
            env={"DEEPSEEK_API_KEY": key},
            local_factory=lambda: self.local,
            cloud_factory=cloud_factory,
        )
        self.assertEqual(code, 0, raw_err)
        responses = [json.loads(line) for line in raw_out.splitlines()]
        self.assertEqual(requested_keys, [key])
        self.assertTrue(responses[0]["ok"], responses[0])
        self.assertEqual(responses[0]["result"]["route"], "cloud")
        self.assertEqual(len(self.cloud.calls), 1)
        self.assertEqual(self.local.calls, [])
        spend = responses[1]["result"]
        self.assertAlmostEqual(spend["session"], 0.015)
        self.assertAlmostEqual(spend["day"], 0.015)
        self.assertAlmostEqual(spend["month"], 0.015)
        self.assertNotIn(key, raw_out + raw_err)

    def test_non_chat_methods_never_construct_local_provider(self) -> None:
        Companion.init(self.root)
        local_builds: list[int] = []

        def local_factory() -> Any:
            local_builds.append(1)
            return self.local

        code, raw_out, raw_err = self.run_main(
            ["--root", str(self.root)],
            [
                {"id": 1, "method": "ping"},
                {
                    "id": 2,
                    "method": "remember",
                    "params": {
                        "session_id": "s",
                        "role": "user",
                        "content": "Remember the blue notebook.",
                    },
                },
                {"id": 3, "method": "recall", "params": {"query": "blue notebook"}},
                {"id": 4, "method": "spend"},
                {"id": 5, "method": "chat", "params": {"text": "hello there"}},
            ],
            env={},
            local_factory=local_factory,
        )
        self.assertEqual(code, 0, raw_err)
        responses = [json.loads(line) for line in raw_out.splitlines()]
        self.assertTrue(all(response["ok"] for response in responses), responses)
        self.assertEqual(local_builds, [1])  # constructed only on the chat request
        self.assertEqual(len(self.local.calls), 1)


if __name__ == "__main__":
    unittest.main()
