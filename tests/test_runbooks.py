"""Slice 4 tests: weekly-review runbook validation and safe vault output."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion.providers import ProviderError, ProviderResult
from agape_companion.runbooks import (
    MAX_WEEKLY_REVIEW_CHARS,
    RunbookError,
    load_runbook,
    parse_weekly_review_command,
    run_weekly_review,
    validate_weekly_review,
)
from agape_companion.vault import Vault

VALID_PLAN = """\
# Weekly Review

## Priorities
- Finish the honest feedback conversation.

## Open loops
- Waiting for the budget report.

## Next actions
- Draft three talking points by Thursday.
"""


class FakeProvider:
    provider = "ollama"
    model = "fake-local"

    def __init__(self, text: str = VALID_PLAN, error: BaseException | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[Any] = []

    def chat(self, messages: Any, timeout: float | None = None) -> ProviderResult:
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return ProviderResult(
            text=self.text, provider=self.provider, model=self.model
        )


class RunbookTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.vault = Vault.init(Path(tmp.name) / "vault")
        self.anchor_path = self.vault.root / "anchors" / "agape.md"
        self.anchor_before = self.anchor_path.read_bytes()
        self.provider = FakeProvider()

    def plans(self) -> list[Path]:
        plans_dir = self.vault.root / "plans"
        return sorted(plans_dir.rglob("*")) if plans_dir.exists() else []

    def test_valid_output_calls_provider_then_writes_new_plan(self) -> None:
        notes = "Protect Sunday. Finish the feedback conversation. Budget report is pending."
        result = run_weekly_review(
            self.vault, self.provider, notes, today=date(2026, 12, 15)
        )
        self.assertEqual(result.path, "plans/2026-12-15-weekly-review.md")
        self.assertEqual(result.route, "local")
        self.assertEqual(result.provider, "ollama")
        self.assertEqual(result.model, "fake-local")
        self.assertEqual(len(self.provider.calls), 1)
        prompt = self.provider.calls[0][0]["content"]
        self.assertIn(load_runbook(self.vault).template, prompt)
        self.assertIn(notes, prompt)
        target = self.vault.root / result.path
        self.assertEqual(target.read_text(encoding="utf-8"), result.text)
        validate_weekly_review(result.text)
        self.assertEqual(self.anchor_path.read_bytes(), self.anchor_before)

    def test_datetime_and_iso_string_today_resolve_to_plan_date(self) -> None:
        result = run_weekly_review(
            self.vault,
            self.provider,
            "notes",
            today=datetime(2026, 12, 16, 23, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(result.path, "plans/2026-12-16-weekly-review.md")
        second_vault = Vault.init(Path(self.vault.root.parent) / "vault2")
        second = run_weekly_review(second_vault, self.provider, "notes", today="2026-12-17")
        self.assertEqual(second.path, "plans/2026-12-17-weekly-review.md")

    def test_crlf_provider_output_is_normalized_to_lf(self) -> None:
        provider = FakeProvider(text=VALID_PLAN.replace("\n", "\r\n"))
        result = run_weekly_review(
            self.vault, provider, "notes", today=date(2026, 12, 15)
        )
        self.assertNotIn("\r", result.text)
        self.assertEqual(
            (self.vault.root / result.path).read_text(encoding="utf-8"), result.text
        )

    def test_invalid_output_raises_and_leaves_vault_untouched(self) -> None:
        invalid_outputs = {
            "empty": "",
            "wrong title": VALID_PLAN.replace("# Weekly Review", "# Weekly Notes", 1),
            "missing section": VALID_PLAN.replace("## Open loops\n", ""),
            "out of order": VALID_PLAN.replace(
                "## Priorities\n- Finish the honest feedback conversation.\n\n## Open loops\n- Waiting for the budget report.",
                "## Open loops\n- Waiting for the budget report.\n\n## Priorities\n- Finish the honest feedback conversation.",
            ),
            "empty bullets": VALID_PLAN.replace("- Finish the honest feedback conversation.", "- "),
            "code fence only bullet": VALID_PLAN.replace(
                "## Priorities\n- Finish the honest feedback conversation.",
                "## Priorities\n```markdown\n- fake bullet inside fence\n```",
            ),
            "extra level-1 heading": VALID_PLAN + "\n# Another title\n",
        }
        for label, output in invalid_outputs.items():
            with self.subTest(label=label):
                provider = FakeProvider(text=output)
                with self.assertRaises(RunbookError):
                    run_weekly_review(
                        self.vault, provider, "notes", today=date(2026, 12, 15)
                    )
                self.assertEqual(self.plans(), [])
                self.assertEqual(self.anchor_path.read_bytes(), self.anchor_before)

    def test_existing_plan_is_not_overwritten_and_provider_is_not_called(self) -> None:
        relative = "plans/2026-12-15-weekly-review.md"
        original = "# Existing plan\n\nDo not replace me.\n"
        self.vault.write_note(relative, original)
        with self.assertRaises(RunbookError):
            run_weekly_review(
                self.vault, self.provider, "notes", today=date(2026, 12, 15)
            )
        self.assertEqual((self.vault.root / relative).read_text(encoding="utf-8"), original)
        self.assertEqual(self.provider.calls, [])
        self.assertEqual(self.anchor_path.read_bytes(), self.anchor_before)

    def test_provider_error_leaves_vault_untouched(self) -> None:
        provider = FakeProvider(error=ProviderError("local Ollama unavailable", provider="ollama"))
        with self.assertRaises(ProviderError):
            run_weekly_review(
                self.vault, provider, "notes", today=date(2026, 12, 15)
            )
        self.assertEqual(self.plans(), [])
        self.assertEqual(self.anchor_path.read_bytes(), self.anchor_before)

    def test_oversized_control_and_ansi_output_is_rejected_without_writing(self) -> None:
        outputs = {
            "oversized": VALID_PLAN + "\n" + ("x" * (MAX_WEEKLY_REVIEW_CHARS + 1)),
            "nul": VALID_PLAN.replace(
                "Finish the honest feedback conversation.",
                "Finish\x00 the honest feedback conversation.",
            ),
            "ansi": VALID_PLAN.replace(
                "Finish the honest feedback conversation.",
                "\x1b[31mFinish the honest feedback conversation.\x1b[0m",
            ),
            "bell": VALID_PLAN.replace(
                "Finish the honest feedback conversation.",
                "Finish\x07 the honest feedback conversation.",
            ),
            "c1-csi": VALID_PLAN.replace(
                "Finish the honest feedback conversation.",
                "Finish\x9b31m the honest feedback conversation.",
            ),
        }
        for label, output in outputs.items():
            with self.subTest(label=label):
                provider = FakeProvider(text=output)
                with self.assertRaises(RunbookError):
                    run_weekly_review(
                        self.vault, provider, "notes", today=date(2026, 12, 15)
                    )
                self.assertEqual(len(provider.calls), 1)
                self.assertEqual(self.plans(), [])
                self.assertEqual(self.anchor_path.read_bytes(), self.anchor_before)
        with self.assertRaises(RunbookError):
            validate_weekly_review("x" * (MAX_WEEKLY_REVIEW_CHARS + 1))

    def test_malformed_today_is_rejected_before_any_provider_call_or_write(self) -> None:
        bad_dates = [
            "../anchors/agape.md",
            "2026-12-15/../../anchors/agape.md",
            "2026-12-15\\..\\anchors\\agape.md",
            "20261215",
            "2026-13-40",
            "2026-12-15T00:00:00",
            "2026-12-15\n",
        ]
        for value in bad_dates:
            with self.subTest(today=value):
                with self.assertRaises(ValueError):
                    run_weekly_review(
                        self.vault, self.provider, "notes", today=value
                    )
                self.assertEqual(self.provider.calls, [])
                self.assertEqual(self.plans(), [])
                self.assertEqual(self.anchor_path.read_bytes(), self.anchor_before)

    def test_missing_template_and_unknown_runbook_fail_cleanly(self) -> None:
        with self.assertRaises(RunbookError):
            load_runbook(self.vault, "not-a-runbook")
        (self.vault.root / "runbooks" / "weekly-review.md").write_text(
            "", encoding="utf-8"
        )
        with self.assertRaises(RunbookError):
            run_weekly_review(
                self.vault, self.provider, "notes", today=date(2026, 12, 15)
            )
        self.assertEqual(self.provider.calls, [])

    def test_parse_weekly_review_command_requires_leading_exact_token(self) -> None:
        self.assertEqual(parse_weekly_review_command("/agape-review"), "")
        self.assertEqual(parse_weekly_review_command("  /AGAPE-REVIEW\n"), "")
        self.assertEqual(
            parse_weekly_review_command("/agape-review\n  Rest on Sunday.  "),
            "Rest on Sunday.",
        )
        self.assertEqual(
            parse_weekly_review_command("/agape-review Priorities\n- one\n- two"),
            "Priorities\n- one\n- two",
        )
        for ordinary in (
            "",
            "hello",
            "please tell me how /agape-review works",
            "/agape-reviewer notes",
            "/agape-review: notes",
            "weekly review: notes",
        ):
            with self.subTest(ordinary=ordinary):
                self.assertIsNone(parse_weekly_review_command(ordinary))
        self.assertIsNone(parse_weekly_review_command(None))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
