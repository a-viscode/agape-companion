"""Core data models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Provenance for a quoted vault passage."""

    path: str
    heading: str
    line_start: int
    line_end: int
    sha256: str


@dataclass(frozen=True, slots=True)
class Turn:
    """One persisted conversation turn."""

    turn_id: str
    session_id: str
    role: str
    content: str
    created_at: str


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    """Result of a budget reservation preflight.

    ``remaining_*`` are the amounts left under each cap (``None`` means that cap
    is unlimited). On an allowed decision they are the amounts left after the
    new hold; on a denial they are the amounts left before the refused request.
    """

    allowed: bool
    reason: str
    remaining_session: float | None = None
    remaining_day: float | None = None
    remaining_month: float | None = None
    reservation_id: str | None = None


@dataclass(frozen=True, slots=True)
class RunbookResult:
    """Result of a completed runbook that wrote a vault artifact."""

    runbook: str
    path: str
    text: str
    provider: str
    model: str
    route: str = "local"
