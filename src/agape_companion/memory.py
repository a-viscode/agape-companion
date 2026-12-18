"""Memory tracing with provenance: SQLite turns and an incremental note index.

Turns live in SQLite (WAL, explicit transactions) at the store's db path. Markdown
notes are indexed into heading sections on demand; the companion vault is only
ever read, and configured external vaults are read-only evidence. ``anchors/`` and
``runbooks/`` are never indexed from the companion vault; external ``00_Anchors``
and ``05_Budget_Logbook`` folders and hidden components are excluded. Recall is
deterministic keyword matching with no LLM, embeddings, or network access.

Contract details:
- A note section spans its heading line through the line before the next heading
  (or EOF), trailing blank lines included. Text before the first heading is a
  section with heading ``""``. Section text is those lines joined by ``"\n"``;
  its sha256 is over the UTF-8 text. Fenced code blocks are not heading-scanned.
- Token estimate: ``ceil(len(text) / 4)`` over Python characters.
- Recall returns full stored text (no truncation), ranked by keyword relevance
  (total occurrences of distinct non-stopword query tokens; note headings are in
  their section text). Recency breaks ties between turns only. Hits that do not
  fit the remaining token budget are skipped and later smaller hits are still
  considered. When turn hits exist, up to ceil(limit/2) slots (and at least half
  the token budget while the quota is below limit) are reserved for top turn hits
  before notes fill remaining slots by score; leftover slots are then filled
  turns-first then by score. Weak score-1 turns below the best turn's relative
  floor, and score-1 greeting-only turns when a stronger turn exists, are ignored.
- Duplicate turns are collapsed before selection: exact normalized duplicates
  (casefolded, whitespace-collapsed token text) and near-duplicates (token-set
  Jaccard >= 0.9). The representative has the highest score, then the longer text,
  then the newest timestamp. Notes are never deduplicated against each other.
- Recent turns are the newest persisted turns of one session, in chronological
  (insertion) order; a contiguous suffix of the newest turns is kept within the
  token budget, and the newest oversized turn yields no recent turns.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from .config import Config
from .models import SourceRef, Turn
from .vault import Vault, VaultError

DEFAULT_LIMIT = 10
DEFAULT_TOKEN_BUDGET = 800
DEFAULT_RECENT_LIMIT = 6
DEFAULT_RECENT_TOKEN_BUDGET = 400

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "had", "has", "have", "he", "her", "his", "i", "in", "is", "it", "its",
        "me", "my", "of", "on", "or", "our", "she", "that", "the", "their",
        "them", "there", "these", "they", "this", "those", "to", "was", "we",
        "were", "what", "when", "where", "which", "who", "will", "with", "you",
        "your",
    }
)

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)$")
_CLOSING_HASHES_RE = re.compile(r"[ \t]+#+[ \t]*$")
_TOKEN_RE = re.compile(r"[^\W_]+")
EXTERNAL_SOURCE_PREFIX = "external:"
TURN_NEAR_DUPLICATE_JACCARD = 0.9
_EXTERNAL_EXCLUDED_TOP = frozenset({"00_anchors", "05_budget_logbook"})
_GREETING_TOKENS = frozenset(
    {
        "afternoon", "agape", "are", "babe", "buddy", "day", "dear", "evening",
        "friend", "good", "hello", "hey", "hi", "how", "morning", "there", "you",
    }
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS note_files (
    path TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sections (
    path TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    heading TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    content TEXT NOT NULL,
    PRIMARY KEY (path, ordinal)
);
"""


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """One ranked passage: a persisted turn or a vault note section.

    ``source`` is ``turn:<turn_id>`` for turns and the vault-relative POSIX path
    for notes. Turns carry provenance in ``turn``; notes carry ``source_ref``.
    """

    kind: Literal["turn", "note"]
    source: str
    text: str
    score: float
    source_ref: SourceRef | None = None
    turn: Turn | None = None


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ceil(len(text) / 4); empty text is 0."""
    return (len(text) + 3) // 4


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def _query_tokens(query: str) -> list[str]:
    return list(dict.fromkeys(t for t in _tokens(query) if t not in STOPWORDS))


def _score(text: str, query_tokens: list[str]) -> float:
    counts = Counter(_tokens(text))
    return float(sum(counts[token] for token in query_tokens))


def _utc_iso(timestamp: datetime | str | None) -> str:
    if timestamp is None:
        moment = datetime.now(timezone.utc)
    elif isinstance(timestamp, datetime):
        moment = timestamp
    elif isinstance(timestamp, str):
        try:
            moment = datetime.fromisoformat(timestamp)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 timestamp: {timestamp!r}") from exc
    else:
        raise TypeError("timestamp must be a datetime, ISO-8601 string, or None")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _split_sections(text: str) -> list[tuple[str, int, int, str]]:
    """Return (heading, line_start, line_end, content) for each Markdown section."""
    lines = text.splitlines()
    sections: list[tuple[str, int, int, str]] = []
    heading = ""
    start = 1
    has_content = False
    fence: str | None = None

    def add(end: int) -> None:
        if has_content:
            body = "\n".join(lines[start - 1 : end])
            sections.append((heading, start, end, body))

    for number, line in enumerate(lines, 1):
        stripped = line.lstrip()
        marker = (
            "```" if stripped.startswith("```")
            else "~~~" if stripped.startswith("~~~")
            else None
        )
        if marker is not None:
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            has_content = True
            continue
        if fence is None:
            match = _HEADING_RE.match(line)
            if match is not None:
                add(number - 1)
                heading = _CLOSING_HASHES_RE.sub("", match.group(2)).strip()
                start = number
                has_content = True
                continue
        if line.strip():
            has_content = True
    add(len(lines))
    return sections


def _order(hit: MemoryHit) -> tuple:
    if hit.turn is not None:
        return (
            -hit.score,
            0,
            -datetime.fromisoformat(hit.turn.created_at).timestamp(),
            hit.turn.turn_id,
        )
    assert hit.source_ref is not None
    return (-hit.score, 1, 0.0, hit.source_ref.path, hit.source_ref.line_start)


def is_external_note_hit(hit: MemoryHit) -> bool:
    """True only for note hits sourced from a configured read-only external vault."""
    if hit.kind != "note":
        return False
    return hit.source.startswith(EXTERNAL_SOURCE_PREFIX) or (
        hit.source_ref is not None
        and hit.source_ref.path.startswith(EXTERNAL_SOURCE_PREFIX)
    )


def _turn_preference(hit: MemoryHit) -> tuple:
    assert hit.turn is not None
    return (
        -hit.score,
        -len(hit.text),
        -datetime.fromisoformat(hit.turn.created_at).timestamp(),
        hit.turn.turn_id,
    )


def _near_duplicate_turn(tokens: frozenset[str], other: frozenset[str]) -> bool:
    union = tokens | other
    return bool(union) and (len(tokens & other) / len(union)) >= TURN_NEAR_DUPLICATE_JACCARD


def _collapse_turns(hits: list[MemoryHit]) -> list[MemoryHit]:
    """Keep one representative per duplicate/near-duplicate turn; leave notes intact."""
    turn_hits = sorted((hit for hit in hits if hit.kind == "turn"), key=_turn_preference)
    kept: list[MemoryHit] = []
    seen_normalized: set[str] = set()
    kept_token_sets: list[frozenset[str]] = []
    for hit in turn_hits:
        tokens = frozenset(_tokens(hit.text))
        normalized = " ".join(_tokens(hit.text))
        if normalized:
            if normalized in seen_normalized:
                continue
            if tokens and any(
                _near_duplicate_turn(tokens, existing) for existing in kept_token_sets
            ):
                continue
            seen_normalized.add(normalized)
        kept.append(hit)
        if tokens:
            kept_token_sets.append(tokens)
    kept.extend(hit for hit in hits if hit.kind != "turn")
    return kept


def _drop_weak_turns(hits: list[MemoryHit]) -> list[MemoryHit]:
    """Ignore weak turn noise when stronger turn candidates exist; keep weak-only queries."""
    turn_hits = [hit for hit in hits if hit.kind == "turn"]
    if not turn_hits:
        return hits
    best_turn_score = max(hit.score for hit in turn_hits)
    relative_floor = max(1.0, best_turn_score / 4.0)
    kept: list[MemoryHit] = []
    for hit in hits:
        if hit.kind == "turn":
            if hit.score < relative_floor:
                continue
            if hit.score <= 1.0 and best_turn_score > hit.score:
                tokens = frozenset(_tokens(hit.text))
                if tokens and tokens <= _GREETING_TOKENS:
                    continue
        kept.append(hit)
    return kept


def _select_hits(
    hits: list[MemoryHit], *, limit: int, token_budget: int
) -> list[MemoryHit]:
    """Select within hard caps with a fair turn quota before notes by score."""
    ordered = sorted(hits, key=_order)
    turn_hits = [hit for hit in ordered if hit.kind == "turn"]
    note_hits = [hit for hit in ordered if hit.kind == "note"]
    selected: list[MemoryHit] = []
    selected_ids: set[int] = set()
    remaining = token_budget

    def try_add(hit: MemoryHit) -> bool:
        nonlocal remaining
        if len(selected) >= limit or id(hit) in selected_ids:
            return False
        cost = estimate_tokens(hit.text)
        if cost > remaining:
            return False
        selected.append(hit)
        selected_ids.add(id(hit))
        remaining -= cost
        return True

    if not turn_hits:
        for hit in ordered:
            if len(selected) >= limit:
                break
            try_add(hit)
    else:
        turn_quota = (limit + 1) // 2
        turn_budget = (
            token_budget if turn_quota >= limit else (token_budget + 1) // 2
        )
        turn_spent = 0
        turns_taken = 0
        for hit in turn_hits:
            if turns_taken >= turn_quota or len(selected) >= limit:
                break
            cost = estimate_tokens(hit.text)
            if cost <= remaining and turn_spent + cost <= turn_budget:
                if try_add(hit):
                    turn_spent += cost
                    turns_taken += 1
        note_slots = max(0, limit - turn_quota)
        notes_taken = 0
        for hit in note_hits:
            if notes_taken >= note_slots or len(selected) >= limit:
                break
            if try_add(hit):
                notes_taken += 1
        # Fill any unused reserved turn slots (and leftover slots) turns-first.
        for hit in ordered:
            if len(selected) >= limit:
                break
            if hit.kind == "turn":
                try_add(hit)
        for hit in ordered:
            if len(selected) >= limit:
                break
            try_add(hit)
    selected.sort(key=_order)
    return selected


class MemoryStore:
    """SQLite turn store plus read-only Markdown section index for one install.

    Pass a ``Config`` for both paths, or a ``db_path`` with an optional
    ``vault_dir`` (without one, recall searches persisted turns only). Parent
    directories for the database are created in the constructor; the vault is
    never created or modified.
    """

    def __init__(
        self,
        db_path: str | Path | Config,
        vault_dir: str | Path | None = None,
    ) -> None:
        if isinstance(db_path, Config):
            if vault_dir is not None:
                raise TypeError("vault_dir cannot be combined with a Config")
            self.db_path = db_path.db_path
            self.vault_dir: Path | None = db_path.vault_dir
            self.read_only_vaults: tuple[Path, ...] = db_path.read_only_vaults
        else:
            self.db_path = Path(db_path).expanduser().resolve()
            self.vault_dir = (
                None if vault_dir is None else Path(vault_dir).expanduser().resolve()
            )
            self.read_only_vaults = ()
        used_labels: set[str] = set()
        external_roots: list[tuple[str, Path]] = []
        for root in self.read_only_vaults:
            if self.vault_dir is not None and root == self.vault_dir:
                continue
            base = root.name or "vault"
            label = base
            suffix = 2
            while label in used_labels:
                label = f"{base}-{suffix}"
                suffix += 1
            used_labels.add(label)
            external_roots.append((label, root))
        self._external_roots = tuple(external_roots)
        if self.db_path.exists() and not self.db_path.is_file():
            raise ValueError(f"Database path is not a file: {self.db_path}")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA busy_timeout = 10000")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.execute("COMMIT")
        except BaseException:
            if write and db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        timestamp: datetime | str | None = None,
    ) -> Turn:
        """Persist one turn and return it with its stable id.

        ``timestamp`` may be a timezone-aware or naive datetime (naive is treated
        as UTC) or an ISO-8601 string; it is stored normalised to UTC. Defaults
        to now in UTC.
        """
        if not all(isinstance(v, str) and v.strip() for v in (session_id, role, content)):
            raise ValueError("session_id, role and content must be non-empty strings")
        turn = Turn(
            turn_id=uuid.uuid4().hex,
            session_id=session_id,
            role=role,
            content=content,
            created_at=_utc_iso(timestamp),
        )
        with self._connect(write=True) as db:
            db.execute(
                "INSERT INTO turns (turn_id, session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (turn.turn_id, turn.session_id, turn.role, turn.content, turn.created_at),
            )
        return turn

    def recent_turns(
        self,
        session_id: str,
        limit: int = DEFAULT_RECENT_LIMIT,
        token_budget: int = DEFAULT_RECENT_TOKEN_BUDGET,
        *,
        exclude_turn_id: str | None = None,
    ) -> list[MemoryHit]:
        """Return one session's newest turns, oldest first, within both limits.

        Turns are ordered by persistence (not by caller-supplied timestamps) and
        returned as ``MemoryHit`` records with full turn provenance. The newest
        turns are taken as a contiguous suffix that fits ``token_budget``: an
        oversized turn stops the walk rather than leaving a gap. ``exclude_turn_id``
        drops one turn (typically the just-persisted current user turn) before the
        limit and budget apply.
        """
        if not isinstance(session_id, str):
            raise TypeError("session_id must be a string")
        if limit < 0 or token_budget < 0:
            raise ValueError("limit and token_budget must be non-negative")
        if not session_id or limit == 0 or token_budget == 0:
            return []
        query = (
            "SELECT turn_id, session_id, role, content, created_at FROM turns "
            "WHERE session_id = ?"
        )
        params: list[object] = [session_id]
        if exclude_turn_id is not None:
            query += " AND turn_id != ?"
            params.append(exclude_turn_id)
        query += " ORDER BY seq DESC LIMIT ?"
        params.append(limit)
        selected: list[MemoryHit] = []
        remaining = token_budget
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        for row in rows:
            cost = estimate_tokens(row["content"])
            if cost > remaining:
                break
            remaining -= cost
            turn = Turn(
                turn_id=row["turn_id"],
                session_id=row["session_id"],
                role=row["role"],
                content=row["content"],
                created_at=row["created_at"],
            )
            selected.append(
                MemoryHit(
                    kind="turn",
                    source=f"turn:{turn.turn_id}",
                    text=turn.content,
                    score=0.0,
                    turn=turn,
                )
            )
        selected.reverse()
        return selected

    def user_turns_since(
        self,
        session_id: str,
        since: datetime | str,
        *,
        max_chars: int = 20_000,
    ) -> list[Turn]:
        """Return one session's user-role turns since a moment, oldest first.

        Only the most recent content that fits ``max_chars`` is kept; when the
        newest turn alone is larger, its tail is used. Other roles are skipped.
        """
        if not isinstance(session_id, str):
            raise TypeError("session_id must be a string")
        return self._user_turns_since(session_id, since, max_chars=max_chars)

    def all_user_turns_since(
        self,
        since: datetime | str,
        *,
        max_chars: int = 20_000,
    ) -> list[Turn]:
        """Return user-role turns across all sessions since a moment, oldest first.

        Turns are ordered by ``created_at``, with ``seq`` breaking equal-timestamp
        ties. Only the most recent content that fits ``max_chars`` is kept; when
        the newest turn alone is larger, its tail is used. Other roles are skipped.
        """
        return self._user_turns_since(None, since, max_chars=max_chars)

    def _user_turns_since(
        self,
        session_id: str | None,
        since: datetime | str,
        *,
        max_chars: int,
    ) -> list[Turn]:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 0:
            raise ValueError("max_chars must be a non-negative integer")
        cutoff = _utc_iso(since)
        if session_id == "" or max_chars == 0:
            return []
        query = (
            "SELECT turn_id, session_id, role, content, created_at FROM turns "
            "WHERE role = 'user' AND created_at >= ?"
        )
        params: list[object] = [cutoff]
        if session_id is None:
            query += " ORDER BY created_at DESC, seq DESC"
        else:
            query += " AND session_id = ? ORDER BY seq DESC"
            params.append(session_id)
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        selected: list[Turn] = []
        remaining = max_chars
        for row in rows:
            content = row["content"]
            if len(content) > remaining:
                if not selected and remaining > 0:
                    content = content[-remaining:]
                    selected.append(
                        Turn(
                            turn_id=row["turn_id"],
                            session_id=row["session_id"],
                            role=row["role"],
                            content=content,
                            created_at=row["created_at"],
                        )
                    )
                break
            remaining -= len(content)
            selected.append(
                Turn(
                    turn_id=row["turn_id"],
                    session_id=row["session_id"],
                    role=row["role"],
                    content=content,
                    created_at=row["created_at"],
                )
            )
        selected.reverse()
        return selected

    def _read_own_notes(self) -> list[tuple[str, str]]:
        if self.vault_dir is None or not self.vault_dir.is_dir():
            return []
        try:
            vault = Vault(self.vault_dir)
            rels = vault.list_notes()
        except (VaultError, OSError):
            return []
        anchors = (vault.root / "anchors").resolve()
        runbooks = (vault.root / "runbooks").resolve()
        notes: list[tuple[str, str]] = []
        for rel in rels:
            if any(part.startswith(".") for part in Path(rel).parts):
                continue
            try:
                resolved = (vault.root / rel).resolve()
            except (OSError, RuntimeError):
                continue
            if resolved.is_relative_to(anchors) or resolved.is_relative_to(runbooks):
                continue
            try:
                notes.append((rel, vault.read_text(rel)))
            except (VaultError, OSError, UnicodeError):
                continue
        return notes

    @staticmethod
    def _external_rel_hidden_or_excluded(parts: tuple[str, ...]) -> bool:
        if not parts:
            return False
        if any(part.startswith(".") for part in parts):
            return True
        return parts[0].casefold() in _EXTERNAL_EXCLUDED_TOP

    def _read_external_notes(self, label: str, root: Path) -> list[tuple[str, str]]:
        """Read Markdown under one external vault without following symlink escapes."""
        try:
            if not root.is_dir():
                return []
            resolved_root = root.resolve()
        except (OSError, RuntimeError):
            return []
        notes: list[tuple[str, str]] = []

        def onerror(_exc: OSError) -> None:
            return None

        try:
            for base, dirs, files in os.walk(
                resolved_root, topdown=True, onerror=onerror, followlinks=False
            ):
                base_path = Path(base)
                try:
                    rel_base = base_path.relative_to(resolved_root).parts
                except ValueError:
                    continue
                kept_dirs: list[str] = []
                for dirname in dirs:
                    if dirname.startswith("."):
                        continue
                    parts = rel_base + (dirname,)
                    if self._external_rel_hidden_or_excluded(parts):
                        continue
                    candidate = base_path / dirname
                    try:
                        if candidate.is_symlink():
                            continue
                        resolved_dir = candidate.resolve()
                        if not resolved_dir.is_relative_to(resolved_root):
                            continue
                        if not resolved_dir.is_dir():
                            continue
                    except (OSError, RuntimeError):
                        continue
                    kept_dirs.append(dirname)
                dirs[:] = kept_dirs
                for filename in files:
                    if filename.startswith(".") or not filename.casefold().endswith(".md"):
                        continue
                    parts = rel_base + (filename,)
                    if self._external_rel_hidden_or_excluded(parts):
                        continue
                    candidate = base_path / filename
                    try:
                        if candidate.is_symlink():
                            continue
                        resolved = candidate.resolve()
                        if not resolved.is_relative_to(resolved_root) or not resolved.is_file():
                            continue
                        text = resolved.read_text(encoding="utf-8")
                    except (OSError, RuntimeError, UnicodeError):
                        continue
                    rel = "/".join(parts)
                    notes.append((f"{EXTERNAL_SOURCE_PREFIX}{label}/{rel}", text))
        except (OSError, RuntimeError):
            return notes
        return notes

    def _read_notes(self) -> list[tuple[str, str]]:
        notes = self._read_own_notes()
        for label, root in self._external_roots:
            notes.extend(self._read_external_notes(label, root))
        return notes

    def refresh_index(self) -> None:
        """Incrementally sync vault notes into the section index.

        Unchanged files are left untouched; new or changed files replace their
        sections; files (and sections) no longer present are removed. Own vault
        ``anchors/`` and ``runbooks/`` are excluded; external vaults exclude
        ``00_Anchors`` and ``05_Budget_Logbook`` plus hidden components. Never
        writes to any vault.
        """
        notes = self._read_notes()
        with self._connect(write=True) as db:
            existing = {
                row["path"]: row["sha256"]
                for row in db.execute("SELECT path, sha256 FROM note_files")
            }
            present: set[str] = set()
            for rel, text in notes:
                present.add(rel)
                digest = _sha256(text)
                if existing.get(rel) == digest:
                    continue
                sections = _split_sections(text)
                db.execute("DELETE FROM sections WHERE path = ?", (rel,))
                db.executemany(
                    "INSERT INTO sections "
                    "(path, ordinal, heading, line_start, line_end, sha256, content) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (rel, ordinal, heading, start, end, _sha256(body), body)
                        for ordinal, (heading, start, end, body) in enumerate(sections)
                    ],
                )
                db.execute(
                    "INSERT OR REPLACE INTO note_files (path, sha256) VALUES (?, ?)",
                    (rel, digest),
                )
            for stale in sorted(set(existing) - present):
                db.execute("DELETE FROM sections WHERE path = ?", (stale,))
                db.execute("DELETE FROM note_files WHERE path = ?", (stale,))

    def recall(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
    ) -> list[MemoryHit]:
        """Return ranked hits from turns and indexed notes within both limits.

        Blank or stopword-only queries return no hits. Raises TypeError for a
        non-string query and ValueError for negative ``limit`` or ``token_budget``.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if limit < 0 or token_budget < 0:
            raise ValueError("limit and token_budget must be non-negative")
        query_tokens = _query_tokens(query)
        if not query_tokens or limit == 0 or token_budget == 0:
            return []
        self.refresh_index()

        hits: list[MemoryHit] = []
        with self._connect() as db:
            for row in db.execute(
                "SELECT turn_id, session_id, role, content, created_at FROM turns"
            ):
                score = _score(row["content"], query_tokens)
                if score > 0.0:
                    turn = Turn(
                        turn_id=row["turn_id"],
                        session_id=row["session_id"],
                        role=row["role"],
                        content=row["content"],
                        created_at=row["created_at"],
                    )
                    hits.append(
                        MemoryHit(
                            kind="turn",
                            source=f"turn:{turn.turn_id}",
                            text=turn.content,
                            score=score,
                            turn=turn,
                        )
                    )
            for row in db.execute(
                "SELECT path, heading, line_start, line_end, sha256, content FROM sections"
            ):
                score = _score(row["content"], query_tokens)
                if score > 0.0:
                    ref = SourceRef(
                        path=row["path"],
                        heading=row["heading"],
                        line_start=row["line_start"],
                        line_end=row["line_end"],
                        sha256=row["sha256"],
                    )
                    hits.append(
                        MemoryHit(
                            kind="note",
                            source=ref.path,
                            text=row["content"],
                            score=score,
                            source_ref=ref,
                        )
                    )
        hits = _drop_weak_turns(_collapse_turns(hits))
        return _select_hits(hits, limit=limit, token_budget=token_budget)
