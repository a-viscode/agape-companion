"""Companion facade: anchor prompt, memory, routing, budget, and providers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .anchor import compose_system_prompt, load_anchor
from .budget import BudgetGuard
from .config import Config
from .memory import (
    DEFAULT_RECENT_LIMIT,
    DEFAULT_RECENT_TOKEN_BUDGET,
    MemoryHit,
    MemoryStore,
    is_external_note_hit,
)
from .models import RunbookResult, Turn
from .providers import LocalOllamaProvider
from .runbooks import (
    MAX_WEEKLY_REVIEW_NOTES_CHARS,
    WEEKLY_REVIEW_LOOKBACK_DAYS,
    RunbookError,
    parse_weekly_review_command,
    run_weekly_review as execute_weekly_review,
)
from .thalamus import RouteDecision, Thalamus
from .vault import Vault

_UNSET = object()
# Conservative placeholder until a pricing table exists; callers may pass a
# better estimate, and the hold is settled at the estimate when actual cost is unknown.
DEFAULT_ESTIMATED_CLOUD_COST = 0.02


class CompanionError(RuntimeError):
    """A companion-level failure, such as a cloud route without a cloud provider."""


@dataclass(frozen=True, slots=True)
class CompanionReply:
    """One assistant reply with routing, spend hold, and memory provenance."""

    text: str
    route: str
    provider: str | None
    model: str | None
    reason: str
    reservation_id: str | None
    memory: tuple[MemoryHit, ...] = ()
    cost: float = 0.0


def _number(value: Any, name: str, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a {'positive' if positive else 'non-negative'} finite number")
    number = float(value)
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ValueError(f"{name} must be a {'positive' if positive else 'non-negative'} finite number")
    return number


def _turn_provenance(turn: Turn) -> str:
    return (
        f"turn:{turn.turn_id} (kind=turn; session={turn.session_id}; "
        f"role={turn.role}; created_at={turn.created_at})"
    )


def _render_memory_context(
    hits: list[MemoryHit], *, recent_turns: list[MemoryHit] | None = None
) -> str:
    sections: list[str] = []
    if recent_turns:
        recent_entries: list[str] = []
        for index, hit in enumerate(recent_turns, 1):
            turn = hit.turn
            assert turn is not None
            recent_entries.append(
                f"[recent turn {index}] provenance: {_turn_provenance(turn)}\n"
                f"{hit.text}\n[/recent turn {index}]"
            )
        sections.append(
            "Recent conversation in this session (oldest first):\n\n"
            + "\n\n".join(recent_entries)
        )
    if not hits and not recent_turns:
        return "No relevant memories were retrieved. Do not invent memories."
    entries: list[str] = []
    for index, hit in enumerate(hits, 1):
        if hit.turn is not None:
            provenance = _turn_provenance(hit.turn)
        elif hit.source_ref is not None:
            ref = hit.source_ref
            provenance = (
                f"{ref.path}#L{ref.line_start}-L{ref.line_end} "
                f"(kind=note; heading={ref.heading!r}; sha256={ref.sha256})"
            )
        else:
            provenance = f"{hit.source} (kind={hit.kind})"
        entries.append(
            f"[memory {index}] provenance: {provenance}\n{hit.text}\n[/memory {index}]"
        )
    if entries:
        sections.append(
            "Recalled memories relevant to the current message:\n\n"
            + "\n\n".join(entries)
        )
    return "\n\n".join(sections)


def _refusal_text(reason: str) -> str:
    """Render a short, honest refusal in Agape's voice from a technical reason."""
    lowered = reason.lower()
    if "no budget guard" in lowered:
        detail = (
            "This one needs the deeper cloud thinker, and I don't have a cloud budget "
            "set up here to use it."
        )
    elif "budget" in lowered or "cap" in lowered:
        detail = (
            "This one needs the deeper cloud thinker, and we've reached the cloud "
            "budget I have to respect right now."
        )
    else:
        detail = "This one needs the deeper cloud thinker, and I can't use it right now."
    return (
        f"{detail} I did not call any cloud provider, and no cloud spend was made for "
        "this reply. I'm still here with you — for simpler things I can stay with you "
        "locally, and we can come back to this when cloud is available again."
    )


class Companion:
    """Stateful, local-first companion API over one install's config and vault."""

    def __init__(
        self,
        config: Config,
        *,
        local_provider: Any = None,
        local_timeout: float | None = None,
        cloud_provider: Any = None,
        budget: BudgetGuard | None = None,
        session_cap: Any = _UNSET,
        day_cap: Any = _UNSET,
        month_cap: Any = _UNSET,
        currency: str = "CNY",
        now: Callable[[], datetime] | None = None,
    ) -> None:
        caps = (session_cap, day_cap, month_cap)
        if budget is not None and any(value is not _UNSET for value in caps):
            raise TypeError("pass either budget or session_cap/day_cap/month_cap, not both")
        if budget is None and any(value is not _UNSET for value in caps):
            if any(value is _UNSET for value in caps):
                raise ValueError("session_cap, day_cap, and month_cap must be passed together")
            if config.budget_path is None:
                raise ValueError("Config.budget_path is required when constructing a budget from caps")
            budget = BudgetGuard(
                config.budget_path,
                session_cap=session_cap,
                day_cap=day_cap,
                month_cap=month_cap,
                currency=currency,
            )
        if now is not None and not callable(now):
            raise TypeError("now must be a callable returning a datetime or None")
        if local_timeout is not None:
            local_timeout = _number(local_timeout, "local_timeout", positive=True)
        self.config = config
        self.vault = Vault(config.vault_dir)
        self.memory = MemoryStore(config)
        self.budget = budget
        self.local_provider = local_provider
        self.local_timeout = local_timeout
        self.cloud_provider = cloud_provider
        self._now = now if now is not None else lambda: datetime.now().astimezone()
        local_model = getattr(local_provider, "model", None) or "gemma4:e4b"
        cloud_model = getattr(cloud_provider, "model", None) or "deepseek-chat"
        self.thalamus = Thalamus(
            budget=budget, local_model=local_model, cloud_model=cloud_model
        )

    @classmethod
    def init(
        cls,
        data_dir: str | Path,
        *,
        template: str | Path | None = None,
        vault_dir: str | Path | None = None,
        read_only_vaults: Sequence[str | Path] | None = None,
        allow_external_memory_to_cloud: bool = False,
        **kwargs: Any,
    ) -> "Companion":
        """Create a fresh install and companion; refuses a non-empty vault."""
        config = Config.for_install(
            data_dir,
            vault_dir=vault_dir,
            read_only_vaults=read_only_vaults,
            allow_external_memory_to_cloud=allow_external_memory_to_cloud,
        )
        Vault.init(config.vault_dir, template)
        return cls(config, **kwargs)

    @classmethod
    def open(
        cls,
        data_dir: str | Path,
        *,
        vault_dir: str | Path | None = None,
        read_only_vaults: Sequence[str | Path] | None = None,
        allow_external_memory_to_cloud: bool = False,
        **kwargs: Any,
    ) -> "Companion":
        """Open an existing install under ``data_dir``."""
        return cls(
            Config.for_install(
                data_dir,
                vault_dir=vault_dir,
                read_only_vaults=read_only_vaults,
                allow_external_memory_to_cloud=allow_external_memory_to_cloud,
            ),
            **kwargs,
        )

    def system_prompt(self) -> str:
        """Return the system prompt built from the current vault anchor."""
        return compose_system_prompt(load_anchor(self.vault))

    def remember(
        self,
        session_id: str,
        role: str,
        content: str,
        timestamp: datetime | str | None = None,
    ) -> Turn:
        """Persist one turn, defaulting its timestamp to the injected clock."""
        return self.memory.append_turn(
            session_id,
            role,
            content,
            timestamp=self._now() if timestamp is None else timestamp,
        )

    def recall(
        self,
        query: str,
        limit: int = 10,
        token_budget: int = 800,
    ) -> list[MemoryHit]:
        """Recall ranked turn/note passages within limits."""
        return self.memory.recall(query, limit=limit, token_budget=token_budget)

    def _get_local_provider(self) -> Any:
        if self.local_provider is None:
            if self.local_timeout is None:
                self.local_provider = LocalOllamaProvider()
            else:
                self.local_provider = LocalOllamaProvider(timeout=self.local_timeout)
        return self.local_provider

    def _release_hold(self, reservation_id: str) -> None:
        if self.budget is None:
            raise CompanionError(
                f"Cannot release budget hold {reservation_id}: no budget guard is configured"
            )
        try:
            self.budget.release(reservation_id)
        except Exception as exc:
            raise CompanionError(
                f"Could not release budget hold {reservation_id}: {exc}"
            ) from exc

    def respond(
        self,
        text: str,
        *,
        session_id: str = "default",
        estimated_cloud_cost: float = DEFAULT_ESTIMATED_CLOUD_COST,
        actual_cost: float | None = None,
        limit: int = 5,
        token_budget: int = 800,
        recent_limit: int = DEFAULT_RECENT_LIMIT,
        recent_token_budget: int = DEFAULT_RECENT_TOKEN_BUDGET,
    ) -> CompanionReply:
        """Persist, build context, route, call the selected provider, and settle any hold.

        A positive cloud estimate is always required. Cloud success settles at
        ``actual_cost`` when supplied; otherwise it settles at the reserved
        estimate because no pricing table exists yet. Refusals persist an assistant
        turn and never call a provider. Provider failures release a cloud hold.
        ``reply.cost`` is the amount actually settled (0.0 for local and refusal
        routes).
        Context combines recent turns of the current session (prior turns only)
        with keyword recall hits; recall hits that duplicate a recent turn are
        dropped so each turn appears once. On a cloud route, note hits from
        external read-only vaults are excluded from both the prompt and
        ``reply.memory`` unless ``Config.allow_external_memory_to_cloud`` is true.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        command_notes = parse_weekly_review_command(text)
        if command_notes is not None:
            return self._weekly_review_from_chat(command_notes, session_id=session_id)
        estimate = _number(estimated_cloud_cost, "estimated_cloud_cost", positive=True)
        actual = (
            None
            if actual_cost is None
            else _number(actual_cost, "actual_cost", positive=False)
        )
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 0:
            raise ValueError("token_budget must be a non-negative integer")
        if (
            isinstance(recent_limit, bool)
            or not isinstance(recent_limit, int)
            or recent_limit < 0
        ):
            raise ValueError("recent_limit must be a non-negative integer")
        if (
            isinstance(recent_token_budget, bool)
            or not isinstance(recent_token_budget, int)
            or recent_token_budget < 0
        ):
            raise ValueError("recent_token_budget must be a non-negative integer")

        user_turn = self.remember(session_id, "user", text)
        recent = self.memory.recent_turns(
            session_id,
            limit=recent_limit,
            token_budget=recent_token_budget,
            exclude_turn_id=user_turn.turn_id,
        )
        recent_ids = {hit.turn.turn_id for hit in recent if hit.turn is not None}
        hits = []
        for hit in self.recall(text, limit=limit, token_budget=token_budget):
            if hit.turn is None:
                hits.append(hit)
            elif hit.turn.turn_id != user_turn.turn_id and hit.turn.turn_id not in recent_ids:
                hits.append(hit)
        decision: RouteDecision = self.thalamus.decide(
            text,
            session_id=session_id,
            estimated_cloud_cost=estimate,
        )
        if decision.route == "cloud" and not self.config.allow_external_memory_to_cloud:
            hits = [hit for hit in hits if not is_external_note_hit(hit)]
        try:
            system = compose_system_prompt(
                load_anchor(self.vault),
                memory_context=_render_memory_context(hits, recent_turns=recent),
            )
        except BaseException:
            if decision.reservation_id is not None:
                self._release_hold(decision.reservation_id)
            raise
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ]

        if decision.route == "refuse":
            refusal = _refusal_text(decision.reason)
            self.remember(session_id, "assistant", refusal)
            return CompanionReply(
                text=refusal,
                route="refuse",
                provider=None,
                model=None,
                reason=decision.reason,
                reservation_id=None,
                memory=tuple(hits),
                cost=0.0,
            )

        reservation_id = decision.reservation_id
        if decision.route == "cloud":
            if reservation_id is None:
                raise CompanionError(
                    "Cloud route selected without a budget reservation; no cloud call was made"
                )
            if self.cloud_provider is None:
                self._release_hold(reservation_id)
                raise CompanionError(
                    "Cloud route selected but no cloud provider is configured: configure the "
                    "user's DeepSeek API key; budget hold released and no cloud call was made"
                )
            provider = self.cloud_provider
        else:
            provider = self._get_local_provider()

        try:
            response = provider.chat(messages)
        except BaseException:
            if reservation_id is not None:
                try:
                    self._release_hold(reservation_id)
                except CompanionError as release_exc:
                    raise CompanionError(
                        f"Provider call failed and the budget hold could not be released: {release_exc}"
                    ) from release_exc
            raise

        settled_cost = 0.0
        if reservation_id is not None:
            if self.budget is None:
                raise CompanionError(
                    f"Cannot settle budget hold {reservation_id}: no budget guard is configured"
                )
            settle_cost = estimate if actual is None else actual
            self.budget.settle(reservation_id, settle_cost, now=self._now())
            settled_cost = settle_cost

        self.remember(session_id, "assistant", response.text)
        return CompanionReply(
            text=response.text,
            route=decision.route,
            provider=response.provider,
            model=response.model,
            reason=decision.reason,
            reservation_id=reservation_id,
            memory=tuple(hits),
            cost=settled_cost,
        )

    def run_weekly_review(
        self,
        notes: str,
        *,
        session_id: str = "default",
        today: datetime | str | None = None,
    ) -> RunbookResult:
        """Run the weekly-review runbook locally; the vault plan is the artifact."""
        day = self._now() if today is None else today
        del session_id  # The runbook artifact is the note; no turns are persisted.
        return execute_weekly_review(
            self.vault, self._get_local_provider(), notes, today=day
        )

    def _weekly_review_from_chat(
        self, inline_notes: str, *, session_id: str
    ) -> CompanionReply:
        """Handle ``/agape-review`` typed in Agape chat.

        Notes are either the text after the command or the user's own turns
        across recent conversations over the last WEEKLY_REVIEW_LOOKBACK_DAYS days. The runbook
        runs on the local provider only and writes the plan; command and plan are
        not stored as conversation turns. Expected runbook refusals (for example
        an existing plan for today) come back as a plain reply, not an error.
        """
        memory_hits: tuple[MemoryHit, ...] = ()
        if inline_notes:
            notes = inline_notes
        else:
            now = self._now()
            if now.tzinfo is None:
                now = now.replace(tzinfo=timezone.utc)
            since = now.astimezone(timezone.utc) - timedelta(
                days=WEEKLY_REVIEW_LOOKBACK_DAYS
            )
            turns = self.memory.all_user_turns_since(
                since, max_chars=MAX_WEEKLY_REVIEW_NOTES_CHARS
            )
            if not turns:
                return CompanionReply(
                    text=(
                        "I don't have any notes from you across your recent conversations "
                        f"over the last {WEEKLY_REVIEW_LOOKBACK_DAYS} days to review yet. "
                        "Send your notes with the command, like:\n\n"
                        "`/agape-review priorities, open loops, next steps...`"
                    ),
                    route="local",
                    provider=None,
                    model=None,
                    reason="weekly-review: no notes",
                    reservation_id=None,
                    memory=(),
                    cost=0.0,
                )
            notes = (
                f"My messages across my recent conversations over the last "
                f"{WEEKLY_REVIEW_LOOKBACK_DAYS} days (oldest first):\n\n"
                + "\n\n".join(turn.content for turn in turns)
            )
            memory_hits = tuple(
                MemoryHit(
                    kind="turn",
                    source=f"turn:{turn.turn_id}",
                    text=turn.content,
                    score=0.0,
                    turn=turn,
                )
                for turn in turns
            )
        try:
            result = self.run_weekly_review(notes, session_id=session_id)
        except RunbookError as exc:
            return CompanionReply(
                text=f"I didn't write a weekly review: {exc}",
                route="local",
                provider=None,
                model=None,
                reason="weekly-review not written",
                reservation_id=None,
                memory=(),
                cost=0.0,
            )
        return CompanionReply(
            text=f"Weekly review saved to `{result.path}`.\n\n{result.text}",
            route="local",
            provider=result.provider,
            model=result.model,
            reason="weekly-review runbook",
            reservation_id=None,
            memory=memory_hits,
            cost=0.0,
        )
