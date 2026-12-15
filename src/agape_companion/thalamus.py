"""Deterministic local router ("Thalamus") for Agape Companion.

No LLM, network call or provider is used to decide. The same text and signals
always produce the same classification and route.

Classification rules (all deterministic, combined with OR; explicit ``True``
signals can never be turned off by text):

* ``signals.needs_tools`` / ``signals.needs_deep_reasoning`` escalate directly.
* A fenced code block (three backticks) is a code-work signal: it sets both
  ``needs_deep_reasoning`` and ``needs_tools``.
* Tool-work phrases (case-insensitive): "use a tool", "use the tool", "tool
  call", "call a tool", "call the tool", "run this command/script", "run the
  command/script", "execute this command/script", "shell command".
* Length: stripped text of at least ``DEEP_LENGTH_THRESHOLD`` (600) characters
  sets ``needs_deep_reasoning``.
* Deep-work keywords (case-insensitive, word-bounded) also set
  ``needs_deep_reasoning``: see ``_DEEP_WORK_RE``.

Routing rules:

* No tool/deep signal -> ``route="local"``, provider ``"ollama"``, the local
  Reflex model, no reservation, no budget involvement (local always works).
* Tool/deep signal -> cloud is required. If a budget guard is configured, call
  ``budget.reserve(session_id, estimated_cloud_cost)``; an allowed reservation
  gives ``route="cloud"`` (provider ``"deepseek"``, the cloud model, and the
  ``reservation_id`` the caller must later settle or release). A denied
  reservation, or no budget guard at all, gives ``route="refuse"`` with
  ``provider=None``, ``model=None`` and no reservation (fail closed).
* ``RouteDecision.estimated_cost`` is the requested cloud estimate when the
  cloud path was considered (cloud or refuse), and ``None`` for local routes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal

from .budget import BudgetGuard

DEEP_LENGTH_THRESHOLD = 600

_DEEP_WORK_RE = re.compile(
    r"\b(?:"
    r"reason(?:ing)?|analy[sz]e|analy[sz]is|debug|architect(?:ure)?|refactor|"
    r"algorithm|prove|proof|derive|optimi[sz]e|trade-?offs?|"
    r"step[- ]by[- ]step|root[- ]cause|design|strategy|strategic|"
    r"compare|comparison|evaluate|critique|audit|implement(?:ation)?|"
    r"code review|codebase|sql|mathemati(?:cs|cal)|plan|roadmap|synthesi[sz]e"
    r")\b",
    re.IGNORECASE,
)
_TOOL_RE = re.compile(
    r"\b(?:"
    r"use (?:a |the )?tools?|tool call|call (?:a |the )?tools?|"
    r"run (?:this |the )?(?:command|script)|execute (?:this |the )?(?:command|script)|"
    r"shell command"
    r")\b",
    re.IGNORECASE,
)
_CODE_FENCE = "```"


@dataclass(frozen=True, slots=True)
class TaskSignals:
    """Explicit routing hints a caller can supply; all are optional."""

    needs_tools: bool = False
    needs_deep_reasoning: bool = False
    notes: str | None = None


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """What the Thalamus decided; it never calls a provider itself."""

    route: Literal["local", "cloud", "refuse"]
    provider: str | None
    model: str | None
    reason: str
    reservation_id: str | None = None
    estimated_cost: float | None = None


def _validate_estimate(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("estimated_cloud_cost must be a finite non-negative number")
    estimate = float(value)
    if not math.isfinite(estimate) or estimate < 0:
        raise ValueError("estimated_cloud_cost must be a finite non-negative number")
    return estimate


class Thalamus:
    """Deterministic router + budget preflight for local vs cloud work."""

    def __init__(
        self,
        budget: BudgetGuard | None = None,
        local_model: str = "gemma4:e4b",
        cloud_model: str = "deepseek-chat",
    ) -> None:
        self.budget = budget
        self.local_model = local_model
        self.cloud_model = cloud_model

    def classify(self, text: str, signals: TaskSignals | None = None) -> TaskSignals:
        """Resolve explicit signals and text heuristics into TaskSignals.

        Returns a new ``TaskSignals`` with the effective flags and ``notes``
        listing the matched rules (plus any caller notes). Pure and deterministic.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if signals is None:
            signals = TaskSignals()
        elif not isinstance(signals, TaskSignals):
            raise TypeError("signals must be a TaskSignals instance or None")
        notes: list[str] = []
        needs_tools = bool(signals.needs_tools)
        needs_deep = bool(signals.needs_deep_reasoning)
        if signals.needs_tools:
            notes.append("explicit signals.needs_tools")
        if signals.needs_deep_reasoning:
            notes.append("explicit signals.needs_deep_reasoning")
        if _CODE_FENCE in text:
            needs_tools = True
            needs_deep = True
            notes.append("text heuristic: code fence")
        if _TOOL_RE.search(text):
            needs_tools = True
            notes.append("text heuristic: tool-work phrase")
        stripped = text.strip()
        if len(stripped) >= DEEP_LENGTH_THRESHOLD:
            needs_deep = True
            notes.append(f"text heuristic: length >= {DEEP_LENGTH_THRESHOLD} chars")
        keyword = _DEEP_WORK_RE.search(text)
        if keyword:
            needs_deep = True
            notes.append(f"text heuristic: deep-work keyword {keyword.group(0).lower()!r}")
        parts: list[str] = []
        if signals.notes:
            parts.append(signals.notes)
        if notes:
            parts.append("; ".join(notes))
        return TaskSignals(
            needs_tools=needs_tools,
            needs_deep_reasoning=needs_deep,
            notes=" | ".join(parts) if parts else None,
        )

    def decide(
        self,
        text: str,
        *,
        session_id: str,
        estimated_cloud_cost: float = 0.0,
        signals: TaskSignals | None = None,
    ) -> RouteDecision:
        """Route ``text``; reserve cloud budget when (and only when) required."""
        resolved = self.classify(text, signals)
        if not (resolved.needs_tools or resolved.needs_deep_reasoning):
            return RouteDecision(
                route="local",
                provider="ollama",
                model=self.local_model,
                reason=(
                    "local rule: no tool or deep-reasoning signal (explicit signals, code fences, "
                    "tool phrases, length threshold or deep-work keywords); simple chat stays on "
                    "the local Reflex model at zero API cost"
                ),
                reservation_id=None,
                estimated_cost=None,
            )
        estimate = _validate_estimate(estimated_cloud_cost)
        rationale = resolved.notes or "deep/tool signal"
        if self.budget is None:
            return RouteDecision(
                route="refuse",
                provider=None,
                model=None,
                reason=(
                    f"cloud refused (fail closed): {rationale}; deep/tool work requires cloud, "
                    "but no budget guard is configured; no cloud call was made"
                ),
                reservation_id=None,
                estimated_cost=estimate,
            )
        decision = self.budget.reserve(session_id, estimate)
        if decision.allowed and decision.reservation_id:
            return RouteDecision(
                route="cloud",
                provider="deepseek",
                model=self.cloud_model,
                reason=f"cloud rule: {rationale}; {decision.reason}",
                reservation_id=decision.reservation_id,
                estimated_cost=estimate,
            )
        if decision.allowed:
            refusal = "budget guard returned no reservation id; failing closed"
        else:
            refusal = decision.reason
        return RouteDecision(
            route="refuse",
            provider=None,
            model=None,
            reason=f"cloud refused: {rationale}; {refusal}",
            reservation_id=None,
            estimated_cost=estimate,
        )
