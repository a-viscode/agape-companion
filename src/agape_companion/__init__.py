"""Agape Companion."""

from .anchor import compose_system_prompt, load_anchor
from .core import Companion, CompanionError, CompanionReply
from .models import RunbookResult
from .runbooks import (
    Runbook,
    RunbookError,
    load_runbook,
    run_weekly_review,
    validate_weekly_review,
)

__version__ = "0.1.0"

__all__ = [
    "Companion",
    "CompanionError",
    "CompanionReply",
    "Runbook",
    "RunbookError",
    "RunbookResult",
    "compose_system_prompt",
    "load_anchor",
    "load_runbook",
    "run_weekly_review",
    "validate_weekly_review",
]
