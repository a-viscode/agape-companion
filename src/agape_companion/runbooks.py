"""Owner-editable runbook loader and the local-first weekly-review engine."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from .models import RunbookResult
from .vault import Vault, VaultError

RUNBOOK_NAMES = ("weekly-review",)
MAX_WEEKLY_REVIEW_CHARS = 32 * 1024
WEEKLY_REVIEW_COMMAND = "/agape-review"
WEEKLY_REVIEW_LOOKBACK_DAYS = 7
MAX_WEEKLY_REVIEW_NOTES_CHARS = 20_000
_WEEKLY_TITLE = "# Weekly Review"
_WEEKLY_SECTIONS = ("Priorities", "Open loops", "Next actions")
_BULLET_RE = re.compile(r"^[ \t]*[-*][ \t]+\S")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class RunbookError(RuntimeError):
    """The runbook could not be loaded, validated, or safely written."""


def parse_weekly_review_command(text: str) -> str | None:
    """Return notes after a leading /agape-review command ("" when none).

    Returns None when the text is ordinary chat. The command must be the first
    token, so a message that merely mentions it stays a normal turn.
    """
    if not isinstance(text, str):
        return None
    stripped = text.lstrip()
    command = WEEKLY_REVIEW_COMMAND
    if stripped[: len(command)].casefold() != command:
        return None
    rest = stripped[len(command):]
    if rest and not rest[0].isspace():
        return None
    return rest.strip()


@dataclass(frozen=True, slots=True)
class Runbook:
    """One loaded runbook definition: its name and editable Markdown template."""

    name: str
    template: str


def load_runbook(vault: Vault, name: str = "weekly-review") -> Runbook:
    """Load a shipped runbook template from the vault's ``runbooks/`` folder."""
    if name not in RUNBOOK_NAMES:
        raise RunbookError(f"Unknown runbook: {name!r}")
    relative = f"runbooks/{name}.md"
    try:
        template = vault.read_text(relative)
    except VaultError as exc:
        raise RunbookError(f"Runbook template not found or unreadable: {relative}") from exc
    if not template.strip():
        raise RunbookError(f"Runbook template is empty: {relative}")
    return Runbook(name=name, template=template)


def validate_weekly_review(text: str) -> None:
    """Require the exact weekly-review title, ordered sections, and real bullets."""
    if not isinstance(text, str) or not text.strip():
        raise RunbookError("weekly-review output is empty")
    if len(text) > MAX_WEEKLY_REVIEW_CHARS:
        raise RunbookError(
            f"weekly-review output exceeds the {MAX_WEEKLY_REVIEW_CHARS}-character limit"
        )
    if any(
        unicodedata.category(char) == "Cc" and char not in ("\n", "\t")
        for char in text
    ):
        raise RunbookError(
            "weekly-review output contains control characters or ANSI escape sequences"
        )
    lines = text.splitlines()
    first_line = next(line.strip() for line in lines if line.strip())
    if first_line != _WEEKLY_TITLE:
        raise RunbookError("weekly-review output must start with '# Weekly Review'")

    expected = 0
    current: str | None = None
    bullets = {section: 0 for section in _WEEKLY_SECTIONS}
    seen_title = False
    in_fence = False
    fence_marker = ""
    for line in lines:
        stripped = line.strip()
        marker = (
            "```"
            if stripped.startswith("```")
            else "~~~"
            if stripped.startswith("~~~")
            else None
        )
        if marker is not None:
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence:
            continue
        if not seen_title:
            if not stripped:
                continue
            seen_title = True
            if stripped != _WEEKLY_TITLE:
                raise RunbookError("weekly-review output must start with '# Weekly Review'")
            continue
        if stripped.startswith("## ") and not stripped.startswith("###"):
            heading = stripped[3:].strip()
            if heading in _WEEKLY_SECTIONS:
                if expected >= len(_WEEKLY_SECTIONS) or heading != _WEEKLY_SECTIONS[expected]:
                    raise RunbookError(
                        f"weekly-review section {heading!r} is duplicated or out of order"
                    )
                current = heading
                expected += 1
            else:
                current = None
            continue
        if stripped.startswith("# "):
            raise RunbookError(
                "weekly-review output must contain only the '# Weekly Review' level-1 title"
            )
        if current is not None and _BULLET_RE.match(line):
            bullets[current] += 1

    if expected != len(_WEEKLY_SECTIONS):
        missing = _WEEKLY_SECTIONS[expected:]
        raise RunbookError(
            "weekly-review output is missing required section(s): "
            + ", ".join(f"## {name}" for name in missing)
        )
    empty = [name for name in _WEEKLY_SECTIONS if bullets[name] == 0]
    if empty:
        raise RunbookError(
            "weekly-review section(s) need at least one non-empty bullet item: "
            + ", ".join(f"## {name}" for name in empty)
        )


def _resolve_day(today: date | datetime | str | None) -> date:
    if today is None:
        return datetime.now(timezone.utc).date()
    if isinstance(today, datetime):
        return today.date()
    if isinstance(today, date):
        return today
    if isinstance(today, str):
        if not _ISO_DATE_RE.fullmatch(today):
            raise ValueError("today must be an ISO date (YYYY-MM-DD), date, datetime, or None")
        try:
            return date.fromisoformat(today)
        except ValueError as exc:
            raise ValueError("today must be an ISO date (YYYY-MM-DD), date, datetime, or None") from exc
    raise TypeError("today must be an ISO date, date, datetime, or None")


def run_weekly_review(
    vault: Vault,
    provider: object,
    notes: str,
    *,
    today: date | datetime | str | None = None,
) -> RunbookResult:
    """Run weekly-review on a supplied local provider and write one new plan note.

    The provider is called once with the editable template plus the user's notes.
    Invalid output, an existing target plan, or a provider error leaves the vault
    untouched. The only possible write target is ``plans/YYYY-MM-DD-weekly-review.md``.
    """
    if not isinstance(notes, str) or not notes.strip():
        raise ValueError("notes must be a non-empty string")
    runbook = load_runbook(vault, "weekly-review")
    day = _resolve_day(today)
    relative = f"plans/{day.isoformat()}-weekly-review.md"
    if (Path(vault.root) / relative).exists():
        raise RunbookError(f"Plan already exists and will not be overwritten: {relative}")

    prompt = (
        "Execute the weekly-review runbook below. Use only the user notes and return only "
        "the final Markdown plan in the required format.\n\n"
        "--- Runbook template ---\n"
        + runbook.template
        + "\n\n--- User notes ---\n"
        + notes
    )
    provider_result = provider.chat([{"role": "user", "content": prompt}])  # type: ignore[attr-defined]
    raw_text = getattr(provider_result, "text", None)
    if not isinstance(raw_text, str):
        raise RunbookError("weekly-review provider returned no Markdown text")
    raw_text = raw_text.replace("\r\n", "\n")
    if len(raw_text) > MAX_WEEKLY_REVIEW_CHARS:
        raise RunbookError(
            f"weekly-review output exceeds the {MAX_WEEKLY_REVIEW_CHARS}-character limit"
        )
    validate_weekly_review(raw_text)
    text = raw_text.strip() + "\n"
    validate_weekly_review(text)
    # The fixed target was checked above; Vault.write_note confines it and rejects anchors.
    vault.write_note(relative, text)
    return RunbookResult(
        runbook=runbook.name,
        path=relative,
        text=text,
        provider=getattr(provider_result, "provider", "unknown"),
        model=getattr(provider_result, "model", "unknown"),
        route="local",
    )
