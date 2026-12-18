"""Slice 2 tests: memory tracing with provenance."""

from __future__ import annotations

import hashlib
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion.config import Config
from agape_companion.memory import MemoryHit, MemoryStore, estimate_tokens
from agape_companion.models import SourceRef, Turn
from agape_companion.vault import Vault


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MemoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.vault_dir = self.root / "vault"
        self.vault = Vault.init(self.vault_dir)
        self.db_path = self.root / "data" / "memory.sqlite3"
        self.config = Config(vault_dir=self.vault_dir, db_path=self.db_path)

    def store(self) -> MemoryStore:
        return MemoryStore(self.config)

    def test_construction_creates_db_parents_only_and_uses_wal(self) -> None:
        root = self.root / "fresh"
        config = Config(
            vault_dir=root / "vault",
            db_path=root / "nested" / "data" / "memory.sqlite3",
        )
        self.assertFalse(root.exists())
        store = MemoryStore(config)
        self.assertEqual(store.db_path, config.db_path)
        self.assertEqual(store.vault_dir, config.vault_dir)
        self.assertTrue(config.db_path.is_file())
        self.assertFalse(config.vault_dir.exists())
        with closing(sqlite3.connect(config.db_path)) as db:
            mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")
        self.assertEqual(store.recall("anything"), [])
        self.assertFalse(config.vault_dir.exists())
        with closing(sqlite3.connect(config.db_path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM turns").fetchone()[0], 0
            )
        reopened = MemoryStore(db_path=self.db_path, vault_dir=self.vault_dir)
        self.assertEqual(reopened.db_path, self.db_path)
        self.assertEqual(reopened.vault_dir, self.vault_dir)

    def test_invalid_inputs_raise(self) -> None:
        directory = self.root / "db-is-a-directory"
        directory.mkdir()
        with self.assertRaises(ValueError):
            MemoryStore(directory)
        blocker = self.root / "not-a-directory"
        blocker.write_text("file", encoding="utf-8")
        with self.assertRaises(OSError):
            MemoryStore(blocker / "memory.sqlite3")
        with self.assertRaises(TypeError):
            MemoryStore(self.config, vault_dir=self.root / "other")

    def test_turn_persists_across_store_and_prior_session_priority_recalled(self) -> None:
        store = self.store()
        priority = store.append_turn(
            "session-one",
            "user",
            "My top priority this week is finishing the tax letter.",
            timestamp="2026-12-14T09:00:00+07:00",
        )
        self.assertIsInstance(priority, Turn)
        self.assertEqual(priority.created_at, "2026-12-14T02:00:00.000000+00:00")
        reply = store.append_turn(
            "session-one",
            "assistant",
            "Noted: finishing the tax letter is your top priority.",
            timestamp=datetime(2026, 12, 14, 2, 1, tzinfo=timezone.utc),
        )
        reopened = MemoryStore(db_path=self.db_path, vault_dir=self.vault_dir)
        fresh = reopened.append_turn(
            "session-two", "user", "Good morning, shall we plan today?"
        )
        reopened.append_turn(
            "session-two", "assistant", "Good morning. Let us start.", timestamp=fresh.created_at
        )
        hits = reopened.recall("What was my priority for this week?")
        self.assertEqual([h.turn for h in hits], [priority, reply])
        self.assertEqual([h.score for h in hits], [2.0, 1.0])
        self.assertEqual(hits[0].text, priority.content)
        self.assertEqual(hits[0].turn.turn_id, priority.turn_id)
        sessions = {hit.turn.session_id for hit in hits if hit.turn is not None}
        self.assertEqual(sessions, {"session-one"})
        self.assertNotIn(fresh.turn_id, {hit.turn.turn_id for hit in hits if hit.turn})

    def test_append_turn_validates_input_and_normalises_timestamps(self) -> None:
        store = self.store()
        turn = store.append_turn(
            "s1", "user", "Remember the blue umbrella.", timestamp="2026-12-15T08:00:00"
        )
        self.assertEqual(turn.created_at, "2026-12-15T08:00:00.000000+00:00")
        defaulted = store.append_turn("s1", "assistant", "I will remember it.")
        parsed = datetime.fromisoformat(defaulted.created_at)
        self.assertEqual(parsed.utcoffset(), timezone.utc.utcoffset(None))
        self.assertLess(
            abs((datetime.now(timezone.utc) - parsed).total_seconds()), 60
        )
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    store.append_turn(bad, "user", "text")
                with self.assertRaises(ValueError):
                    store.append_turn("s1", bad, "text")
                with self.assertRaises(ValueError):
                    store.append_turn("s1", "user", bad)
        with self.assertRaises(ValueError):
            store.append_turn("s1", "user", "text", timestamp="not-a-timestamp")
        with self.assertRaises(TypeError):
            store.append_turn("s1", "user", "text", timestamp=123)  # type: ignore[arg-type]

    def test_recent_turns_are_chronological_same_session_and_carry_provenance(self) -> None:
        store = self.store()
        first = store.append_turn(
            "s1", "user", "First message.", timestamp="2026-12-15T09:00:00+07:00"
        )
        other = store.append_turn(
            "s2", "user", "Other session.", timestamp="2026-12-15T09:01:00+07:00"
        )
        second = store.append_turn(
            "s1", "assistant", "Second message.", timestamp="2026-12-15T09:02:00+07:00"
        )
        third = store.append_turn(
            "s1", "user", "Third message.", timestamp="2026-12-15T09:03:00+07:00"
        )
        # Persistence order, not caller-supplied timestamps, decides recency.
        fourth = store.append_turn(
            "s1", "assistant", "Fourth message.", timestamp="2026-12-15T01:00:00+00:00"
        )

        self.assertEqual(
            store.recent_turns("s1"),
            [
                MemoryHit("turn", f"turn:{turn.turn_id}", turn.content, 0.0, None, turn)
                for turn in (first, second, third, fourth)
            ],
        )
        recent = store.recent_turns("s1", limit=2)
        self.assertEqual([hit.turn for hit in recent], [third, fourth])
        self.assertEqual(
            [hit.source for hit in recent],
            [f"turn:{third.turn_id}", f"turn:{fourth.turn_id}"],
        )
        self.assertTrue(
            all(hit.kind == "turn" and hit.source_ref is None for hit in recent)
        )
        self.assertEqual(store.recent_turns("s1", limit=0), [])
        self.assertEqual(
            store.recent_turns("s1", limit=10, exclude_turn_id=fourth.turn_id)[-1].turn,
            third,
        )
        self.assertNotIn(other, [hit.turn for hit in store.recent_turns("s1")])
        self.assertEqual(store.recent_turns("missing"), [])
        self.assertEqual(store.recent_turns(""), [])
        reopened = MemoryStore(self.config)
        self.assertEqual(
            [hit.turn for hit in reopened.recent_turns("s1", limit=2)], [third, fourth]
        )
        with self.assertRaises(ValueError):
            store.recent_turns("s1", limit=-1)
        with self.assertRaises(ValueError):
            store.recent_turns("s1", token_budget=-1)
        with self.assertRaises(TypeError):
            store.recent_turns(None)  # type: ignore[arg-type]

    def test_recent_turns_keep_newest_contiguous_suffix_within_token_budget(self) -> None:
        store = self.store()
        a = store.append_turn("s1", "user", "aaaa")  # 1 token
        b = store.append_turn("s1", "assistant", "bbbbbbbb")  # 2 tokens
        c = store.append_turn("s1", "user", "cccccccccccc")  # 3 tokens
        self.assertEqual(
            (estimate_tokens("aaaa"), estimate_tokens("bbbbbbbb"), estimate_tokens("cccccccccccc")),
            (1, 2, 3),
        )
        self.assertEqual([hit.turn for hit in store.recent_turns("s1", token_budget=6)], [a, b, c])
        self.assertEqual([hit.turn for hit in store.recent_turns("s1", token_budget=5)], [b, c])
        self.assertEqual([hit.turn for hit in store.recent_turns("s1", token_budget=3)], [c])
        self.assertEqual(store.recent_turns("s1", token_budget=2), [])
        self.assertEqual(store.recent_turns("s1", token_budget=0), [])
        oversized = store.append_turn("s1", "user", "x" * 40)  # 10 tokens, newest
        self.assertEqual(store.recent_turns("s1", token_budget=6), [])
        self.assertEqual(
            [hit.turn for hit in store.recent_turns("s1", token_budget=10)], [oversized]
        )
        self.assertEqual(
            [hit.turn for hit in store.recent_turns("s1", limit=4, token_budget=15)],
            [b, c, oversized],
        )
        self.assertEqual(
            [hit.turn for hit in store.recent_turns("s1", limit=4, token_budget=16)],
            [a, b, c, oversized],
        )
        self.assertEqual(
            [hit.turn for hit in store.recent_turns("s1", token_budget=6, exclude_turn_id=oversized.turn_id)],
            [a, b, c],
        )
        self.assertEqual(
            [hit.turn for hit in store.recent_turns("s1", token_budget=13, exclude_turn_id=c.turn_id)],
            [a, b, oversized],
        )

    def test_keyword_relevance_dominates_recency_and_recency_breaks_turn_ties(self) -> None:
        store = self.store()
        older_relevant = store.append_turn(
            "s1",
            "user",
            "The garden tomatoes need daily watering and sunlight.",
            timestamp="2026-12-01T00:00:00+00:00",
        )
        newer_weak = store.append_turn(
            "s1",
            "assistant",
            "Garden update: I bought seeds today.",
            timestamp="2026-12-14T00:00:00+00:00",
        )
        self.vault.write_note("notes/bread.md", "# Bread\n\nMix flour, water and yeast.\n")
        hits = store.recall("garden tomatoes watering", limit=5, token_budget=1000)
        self.assertEqual([h.turn for h in hits], [older_relevant, newer_weak])
        self.assertEqual([h.score for h in hits], [3.0, 1.0])
        old_dup = store.append_turn(
            "s2", "user", "priority paperwork", timestamp="2026-12-10T00:00:00+00:00"
        )
        new_dup = store.append_turn(
            "s2", "user", "priority paperwork", timestamp="2026-12-12T00:00:00+00:00"
        )
        deduped = store.recall("priority paperwork", limit=5, token_budget=1000)
        self.assertEqual([h.turn for h in deduped], [new_dup])
        self.assertNotIn(old_dup, [h.turn for h in deduped])
        # Distinct, same-score turns still use recency to break ties.
        old_tie = store.append_turn(
            "s3", "user", "priority paperwork alpha", timestamp="2026-12-10T00:00:00+00:00"
        )
        new_tie = store.append_turn(
            "s3", "user", "priority paperwork beta", timestamp="2026-12-12T00:00:00+00:00"
        )
        tied = store.recall("alpha beta", limit=5, token_budget=1000)
        self.assertEqual([h.turn for h in tied], [new_tie, old_tie])

    def test_repeated_questions_collapse_and_fact_is_recalled(self) -> None:
        store = self.store()
        question = "Hello Agape. In one short sentence, what is my priority this week?"
        repeated = [
            store.append_turn(
                f"session-{i}",
                "user",
                question,
                timestamp=f"2026-12-15T0{i}:00:00+00:00",
            )
            for i in range(8)
        ]
        fact = store.append_turn(
            "session-fact",
            "assistant",
            "Your priority this week is finishing the tax letter.",
            timestamp="2026-12-15T00:30:00+00:00",
        )
        hits = store.recall(question, limit=5, token_budget=2000)
        self.assertEqual(len([h for h in hits if h.turn and h.turn.content == question]), 1)
        self.assertIn(fact.turn_id, [h.turn.turn_id for h in hits if h.turn])
        self.assertEqual(len([h for h in hits if h.turn is not None]), 2)
        representative = next(h for h in hits if h.turn and h.turn.content == question)
        self.assertEqual(representative.turn, repeated[-1])
        self.assertEqual(representative.score, 7.0)
        fact_hit = next(h for h in hits if h.turn and h.turn.turn_id == fact.turn_id)
        self.assertEqual(fact_hit.score, 2.0)
        top_two = store.recall(question, limit=2, token_budget=2000)
        self.assertEqual(
            {h.turn.turn_id for h in top_two if h.turn},
            {repeated[-1].turn_id, fact.turn_id},
        )

    def test_external_notes_cannot_crowd_out_direct_turn_memory(self) -> None:
        external = self.root / "ext-vault-b"
        notes = external / "notes"
        notes.mkdir(parents=True)
        query = "Hello Agape. In one short sentence, what is my priority this week?"
        phrase = "hello agape one short sentence priority week "
        huge = (
            "# Skill reference\n\n"
            + (phrase * 6)
            + ("lorem ipsum dolor sit amet " * 400)
        )
        (notes / "huge.md").write_text(huge, encoding="utf-8")
        guard = (
            "# Guard release prep\n\n"
            + (phrase * 3)
            + "priority "
            + ("lorem ipsum dolor sit amet " * 93)
        )
        (notes / "guard.md").write_text(guard, encoding="utf-8")
        brief = (
            "# Weekly brief\n\n"
            + phrase
            + "hello agape one short priority "
            + ("lorem ipsum dolor sit amet " * 10)
        )
        (notes / "brief.md").write_text(brief, encoding="utf-8")
        session_brief = (
            "# Session brief\n\n"
            + "hello agape one short priority week "
            + "lorem ipsum dolor sit amet lorem ipsum"
        )
        (notes / "session.md").write_text(session_brief, encoding="utf-8")
        self.assertGreater(estimate_tokens(huge), 800)
        self.assertEqual(estimate_tokens(guard), 670)
        self.assertEqual(estimate_tokens(brief), 91)

        store = MemoryStore(
            Config.for_install(
                self.root / "install",
                vault_dir=self.vault_dir,
                read_only_vaults=[external],
            )
        )
        repeated = [
            store.append_turn(
                f"session-{i}",
                "user",
                query,
                timestamp=f"2026-12-15T0{i}:00:00+00:00",
            )
            for i in range(8)
        ]
        answer = store.append_turn(
            "session-fact",
            "assistant",
            "Your priority this week is to finish the Agape Companion local Reflex demo and rest properly.",
            timestamp="2026-12-15T08:00:00+00:00",
        )
        fact = store.append_turn(
            "session-fact",
            "user",
            "My priority this week is to finish the Agape Companion local Reflex demo and rest properly.",
            timestamp="2026-12-15T09:00:00+00:00",
        )
        greeting = store.append_turn(
            "session-other", "user", "Hello Babe!", timestamp="2026-12-15T09:05:00+00:00"
        )

        hits = store.recall(query, limit=5, token_budget=800)
        turn_ids = {hit.turn.turn_id for hit in hits if hit.turn is not None}
        self.assertIn(fact.turn_id, turn_ids)
        self.assertIn(answer.turn_id, turn_ids)
        self.assertEqual(sum(hit.turn is not None for hit in hits), 3)
        self.assertEqual(len([h for h in hits if h.turn and h.turn.content == query]), 1)
        self.assertNotIn(greeting.turn_id, turn_ids)
        self.assertTrue(
            any(hit.kind == "note" and hit.source.startswith("external:") for hit in hits)
        )
        self.assertLessEqual(len(hits), 5)
        self.assertLessEqual(sum(estimate_tokens(hit.text) for hit in hits), 800)
        self.assertEqual(
            len({h.turn.turn_id for h in hits if h.turn and h.turn.content == query}), 1
        )

        top_one = store.recall(query, limit=1, token_budget=800)
        self.assertEqual(len(top_one), 1)
        self.assertEqual(top_one[0].turn, repeated[-1])
        top_three = store.recall(query, limit=3, token_budget=800)
        self.assertLessEqual(len(top_three), 3)
        self.assertLessEqual(sum(estimate_tokens(hit.text) for hit in top_three), 800)
        self.assertIn(fact.turn_id, {h.turn.turn_id for h in top_three if h.turn})
        self.assertEqual(sum(h.turn is not None for h in top_three), 2)
        self.assertTrue(any(h.kind == "note" for h in top_three))
        top_ten = store.recall(query, limit=10, token_budget=800)
        self.assertLessEqual(len(top_ten), 10)
        self.assertLessEqual(sum(estimate_tokens(hit.text) for hit in top_ten), 800)
        self.assertIn(fact.turn_id, {h.turn.turn_id for h in top_ten if h.turn})
        self.assertTrue(
            any(hit.kind == "note" and hit.source.startswith("external:") for hit in top_ten)
        )
        self.assertNotIn(greeting.turn_id, {h.turn.turn_id for h in top_ten if h.turn})

    def test_near_duplicate_representative_rules_and_distinct_turns_survive(self) -> None:
        store = self.store()
        base = "priority alpha one two three four five six seven eight"
        longer_older = store.append_turn(
            "s1", "user", base + " nine", timestamp="2026-12-10T00:00:00+00:00"
        )
        shorter_newer = store.append_turn(
            "s1", "user", base, timestamp="2026-12-12T00:00:00+00:00"
        )
        hits = store.recall("priority alpha", limit=5, token_budget=2000)
        self.assertEqual([h.turn for h in hits], [longer_older])
        self.assertNotIn(shorter_newer, [h.turn for h in hits])

        spaced = store.append_turn(
            "s3", "user", "Priority:   paperwork!", timestamp="2026-12-13T00:00:00+00:00"
        )
        plain = store.append_turn(
            "s3", "user", "priority paperwork", timestamp="2026-12-14T00:00:00+00:00"
        )
        paperwork = [h.turn for h in store.recall("paperwork", limit=5, token_budget=2000) if h.turn]
        self.assertEqual(paperwork, [spaced])
        self.assertNotIn(plain, paperwork)

        taxes = store.append_turn(
            "s4", "user", "My priority is finishing taxes.", timestamp="2026-12-14T01:00:00+00:00"
        )
        dentist = store.append_turn(
            "s4", "user", "My priority is calling the dentist.", timestamp="2026-12-14T02:00:00+00:00"
        )
        distinct = store.recall("finishing calling", limit=5, token_budget=2000)
        self.assertEqual(
            {h.turn.turn_id for h in distinct if h.turn},
            {taxes.turn_id, dentist.turn_id},
        )

    def test_external_vaults_are_read_only_indexed_with_exclusions_and_refresh(self) -> None:
        external = self.root / "ext-vault-b"
        (external / "notes").mkdir(parents=True)
        (external / "00_Anchors").mkdir()
        (external / "05_Budget_Logbook").mkdir()
        (external / ".obsidian").mkdir()
        note_path = external / "notes" / "plan.md"
        note_text = "# External plan\n\nExternal sentinel: finish the quarterly report.\n"
        note_path.write_text(note_text, encoding="utf-8")
        (external / "00_Anchors" / "secret.md").write_text(
            "# Anchor\n\nAnchorzebra never recalled.\n", encoding="utf-8"
        )
        (external / "05_Budget_Logbook" / "log.md").write_text(
            "# Budget\n\nBudgetzebra never recalled.\n", encoding="utf-8"
        )
        (external / ".obsidian" / "cache.md").write_text(
            "# Hidden\n\nHiddenzebra never recalled.\n", encoding="utf-8"
        )
        (external / "notes" / ".hidden.md").write_text(
            "# Hidden\n\nHiddenfilezebra never recalled.\n", encoding="utf-8"
        )
        hidden_own = self.vault_dir / ".obsidian" / "hidden.md"
        hidden_own.parent.mkdir()
        hidden_own.write_text("# Own hidden\n\nOwnhiddenzebra never recalled.\n", encoding="utf-8")
        config = Config.for_install(
            self.root / "install",
            vault_dir=self.vault_dir,
            read_only_vaults=[external, external, self.vault_dir],
        )
        self.assertEqual(config.read_only_vaults, (external.resolve(),))
        before = {
            path.relative_to(external).as_posix(): path.read_bytes()
            for path in external.rglob("*")
            if path.is_file()
        }
        store = MemoryStore(config)
        hits = [h for h in store.recall("external sentinel quarterly report") if h.kind == "note"]
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        expected_path = "external:ext-vault-b/notes/plan.md"
        self.assertEqual(hit.source, expected_path)
        ref = hit.source_ref
        self.assertIsNotNone(ref)
        assert ref is not None
        self.assertEqual(ref.path, expected_path)
        self.assertEqual(ref.heading, "External plan")
        self.assertEqual((ref.line_start, ref.line_end), (1, 3))
        expected_text = "\n".join(note_text.splitlines()[0:3])
        self.assertEqual(hit.text, expected_text)
        self.assertEqual(ref.sha256, sha256_text(expected_text))
        for query in (
            "anchorzebra",
            "budgetzebra",
            "hiddenzebra",
            "hiddenfilezebra",
            "ownhiddenzebra",
        ):
            with self.subTest(query=query):
                self.assertEqual(store.recall(query), [])
        with closing(sqlite3.connect(config.db_path)) as db:
            indexed = sorted(row[0] for row in db.execute("SELECT path FROM note_files"))
        self.assertEqual(indexed, [expected_path])
        self.assertFalse((external / "memory.sqlite3").exists())
        after = {
            path.relative_to(external).as_posix(): path.read_bytes()
            for path in external.rglob("*")
            if path.is_file()
        }
        self.assertEqual(before, after)

        revised = "# External plan\n\nRevised external sentinel: file the report.\n"
        note_path.write_text(revised, encoding="utf-8")
        self.assertEqual(store.recall("quarterly"), [])
        revised_hits = [
            h for h in store.recall("revised external sentinel file report") if h.kind == "note"
        ]
        self.assertEqual(len(revised_hits), 1)
        self.assertEqual(revised_hits[0].text, revised.rstrip("\n"))
        note_path.unlink()
        self.assertEqual(store.recall("revised external sentinel"), [])
        with closing(sqlite3.connect(config.db_path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM note_files").fetchone()[0], 0
            )

    def test_missing_external_vault_and_duplicate_labels_are_tolerated(self) -> None:
        first = self.root / "One" / "Shared"
        second = self.root / "Two" / "Shared"
        first.mkdir(parents=True)
        second.mkdir(parents=True)
        (first / "a.md").write_text(
            "# A\n\nFirst vault unique sentinel alpha.\n", encoding="utf-8"
        )
        (second / "a.md").write_text(
            "# B\n\nSecond vault unique sentinel beta.\n", encoding="utf-8"
        )
        missing = self.root / "DoesNotExist"
        config = Config.for_install(
            self.root / "install",
            vault_dir=self.vault_dir,
            read_only_vaults=[missing, first, second],
        )
        store = MemoryStore(config)
        paths = sorted(
            h.source for h in store.recall("sentinel alpha beta") if h.kind == "note"
        )
        self.assertEqual(paths, ["external:Shared-2/a.md", "external:Shared/a.md"])
        self.assertFalse(missing.exists())
        self.vault.write_note("notes/local.md", "# Local\n\nLocal sentinel works.\n")
        self.assertEqual(
            [h.source for h in store.recall("local works")], ["notes/local.md"]
        )

    def test_external_symlink_escape_is_ignored_when_symlinks_available(self) -> None:
        external = self.root / "External"
        (external / "notes").mkdir(parents=True)
        outside = self.root / "Outside"
        outside.mkdir()
        (outside / "escape.md").write_text(
            "# Escape\n\nEscapezebra outside.\n", encoding="utf-8"
        )
        try:
            (external / "notes" / "escape.md").symlink_to(outside / "escape.md")
            (external / "linked").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("file or directory symlinks are not available here")
        store = MemoryStore(
            Config.for_install(
                self.root / "install",
                vault_dir=self.vault_dir,
                read_only_vaults=[external],
            )
        )
        self.assertEqual(store.recall("escapezebra"), [])

    def test_note_sections_have_exact_lines_heading_and_hash(self) -> None:
        note = (
            "Loose opening line before any heading.\n"
            "\n"
            "# Weekly focus\n"
            "\n"
            "Finish the tax letter by Friday.\n"
            "Call the accountant about receipts.\n"
            "\n"
            "## Health ##\n"
            "\n"
            "Walk 30 minutes every day.\n"
            "Drink more water.\n"
            "## C# notes\n"
            "Use nullable reference types.\n"
        )
        self.vault.write_note("notes/focus.md", note)
        store = self.store()
        file_lines = (
            (self.vault_dir / "notes" / "focus.md").read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(len(file_lines), 13)

        weekly = store.recall("tax letter Friday")
        self.assertEqual(len(weekly), 1)
        hit = weekly[0]
        self.assertEqual(hit.kind, "note")
        self.assertEqual(hit.source, "notes/focus.md")
        self.assertIsInstance(hit.source_ref, SourceRef)
        ref = hit.source_ref
        self.assertEqual(ref.path, "notes/focus.md")
        self.assertEqual(ref.heading, "Weekly focus")
        self.assertEqual((ref.line_start, ref.line_end), (3, 7))
        expected = "\n".join(file_lines[2:7])
        self.assertEqual(hit.text, expected)
        self.assertEqual(ref.sha256, sha256_text(expected))
        self.assertEqual(
            ref, SourceRef("notes/focus.md", "Weekly focus", 3, 7, sha256_text(expected))
        )

        preamble = store.recall("loose opening")[0]
        self.assertEqual(preamble.source_ref.heading, "")
        self.assertEqual((preamble.source_ref.line_start, preamble.source_ref.line_end), (1, 2))
        expected = "\n".join(file_lines[0:2])
        self.assertEqual(preamble.text, expected)
        self.assertEqual(preamble.source_ref.sha256, sha256_text(expected))

        health = store.recall("walk minutes every day")[0]
        self.assertEqual(health.source_ref.heading, "Health")
        self.assertEqual((health.source_ref.line_start, health.source_ref.line_end), (8, 11))
        expected = "\n".join(file_lines[7:11])
        self.assertEqual(health.text, expected)
        self.assertEqual(health.source_ref.sha256, sha256_text(expected))

        sharp = store.recall("nullable reference types")[0]
        self.assertEqual(sharp.source_ref.heading, "C# notes")
        self.assertEqual((sharp.source_ref.line_start, sharp.source_ref.line_end), (12, 13))
        expected = "\n".join(file_lines[11:13])
        self.assertEqual(sharp.text, expected)
        self.assertEqual(sharp.source_ref.sha256, sha256_text(expected))

    def test_hash_lines_inside_code_fences_are_not_headings(self) -> None:
        note = "# Shell\n\n```sh\n# not a heading\necho hi\n```\n\nAfter the fence.\n"
        self.vault.write_note("notes/shell.md", note)
        store = self.store()
        hits = store.recall("echo hi")
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertEqual(hit.source_ref.heading, "Shell")
        self.assertEqual((hit.source_ref.line_start, hit.source_ref.line_end), (1, 8))
        lines = (
            (self.vault_dir / "notes" / "shell.md").read_text(encoding="utf-8").splitlines()
        )
        expected = "\n".join(lines[0:8])
        self.assertEqual(hit.text, expected)
        self.assertEqual(hit.source_ref.sha256, sha256_text(expected))
        with closing(sqlite3.connect(self.db_path)) as db:
            rows = db.execute(
                "SELECT heading, line_start, line_end FROM sections "
                "WHERE path = ? ORDER BY ordinal",
                ("notes/shell.md",),
            ).fetchall()
        self.assertEqual(rows, [("Shell", 1, 8)])

    def test_note_edit_and_removal_reindex_incrementally(self) -> None:
        store = self.store()
        self.vault.write_note(
            "notes/plan.md",
            "# Priorities\n\nRenew passport.\n\n"
            "# Old section\n\nArchive the invoices by June.\n",
        )
        self.vault.write_note(
            "notes/temporary.md", "# Temporary\n\nEphemeral quokka reminder.\n"
        )
        old_priority = store.recall("renew passport")[0].source_ref
        self.assertEqual(old_priority.heading, "Priorities")
        self.assertEqual((old_priority.line_start, old_priority.line_end), (1, 4))
        old_hits = store.recall("archive invoices")
        self.assertEqual(len(old_hits), 1)
        self.assertEqual(old_hits[0].source_ref.heading, "Old section")
        self.assertEqual((old_hits[0].source_ref.line_start, old_hits[0].source_ref.line_end), (5, 7))
        self.assertEqual(len(store.recall("quokka")), 1)

        new_note = (
            "# Priorities\n\nRenew passport and book the dentist.\n\n"
            "# New section\n\nWater the balcony plants.\n"
        )
        self.vault.write_note("notes/plan.md", new_note)
        (self.vault_dir / "notes" / "temporary.md").unlink()
        store.refresh_index()
        self.assertEqual(store.recall("archive invoices"), [])
        self.assertEqual(store.recall("quokka"), [])

        new_hits = store.recall("book dentist")
        self.assertEqual(len(new_hits), 1)
        new_ref = new_hits[0].source_ref
        self.assertEqual(new_ref.heading, "Priorities")
        self.assertEqual((new_ref.line_start, new_ref.line_end), (1, 4))
        self.assertNotEqual(new_ref.sha256, old_priority.sha256)
        lines = (
            (self.vault_dir / "notes" / "plan.md").read_text(encoding="utf-8").splitlines()
        )
        expected = "\n".join(lines[0:4])
        self.assertEqual(new_hits[0].text, expected)
        self.assertEqual(new_ref.sha256, sha256_text(expected))
        balcony = store.recall("balcony plants")
        self.assertEqual(len(balcony), 1)
        self.assertEqual(balcony[0].source_ref.heading, "New section")
        self.assertEqual((balcony[0].source_ref.line_start, balcony[0].source_ref.line_end), (5, 7))
        with closing(sqlite3.connect(self.db_path)) as db:
            headings = [
                row[0]
                for row in db.execute(
                    "SELECT heading FROM sections WHERE path = ? ORDER BY ordinal",
                    ("notes/plan.md",),
                )
            ]
            temp_sections = db.execute(
                "SELECT COUNT(*) FROM sections WHERE path = ?", ("notes/temporary.md",)
            ).fetchone()[0]
            temp_files = db.execute(
                "SELECT COUNT(*) FROM note_files WHERE path = ?", ("notes/temporary.md",)
            ).fetchone()[0]
        self.assertEqual(headings, ["Priorities", "New section"])
        self.assertEqual((temp_sections, temp_files), (0, 0))

    def test_anchors_folder_is_excluded_from_recall(self) -> None:
        # Write directly to disk: the Vault API forbids writing into anchors/.
        (self.vault_dir / "anchors" / "extra.md").write_text(
            "# Hidden anchor\n\nDirective zebra never becomes memory.\n", encoding="utf-8"
        )
        self.vault.write_note(
            "notes/visible.md", "# Honesty\n\nMemory tracing with honesty and care.\n"
        )
        store = self.store()
        anchor_before = (self.vault_dir / "anchors" / "agape.md").read_text(encoding="utf-8")
        self.assertEqual(store.recall("directive zebra"), [])
        self.assertEqual(store.recall("agape anchor"), [])
        for query in ("honesty conveyed well", "memory tracing"):
            for hit in store.recall(query):
                self.assertFalse(hit.source.startswith("anchors/"))
                if hit.source_ref is not None:
                    self.assertFalse(hit.source_ref.path.startswith("anchors/"))
        visible = store.recall("honesty conveyed well")
        self.assertEqual([h.source for h in visible], ["notes/visible.md"])
        with closing(sqlite3.connect(self.db_path)) as db:
            paths = [row[0] for row in db.execute("SELECT DISTINCT path FROM note_files")]
            section_paths = [
                row[0] for row in db.execute("SELECT DISTINCT path FROM sections")
            ]
        self.assertEqual(paths, ["notes/visible.md"])
        self.assertEqual(section_paths, ["notes/visible.md"])
        self.assertEqual(
            (self.vault_dir / "anchors" / "agape.md").read_text(encoding="utf-8"),
            anchor_before,
        )

    def test_runbooks_folder_is_excluded_from_recall_and_index(self) -> None:
        store = self.store()
        hits = store.recall(
            "weekly review runbook priorities open loops next actions provider",
            limit=10,
            token_budget=5000,
        )
        self.assertEqual(hits, [])
        with closing(sqlite3.connect(self.db_path)) as db:
            paths = [row[0] for row in db.execute("SELECT DISTINCT path FROM note_files")]
            section_paths = [
                row[0] for row in db.execute("SELECT DISTINCT path FROM sections")
            ]
        self.assertEqual(paths, [])
        self.assertEqual(section_paths, [])

    def test_keyword_ranking_across_notes_and_turns(self) -> None:
        self.vault.write_note("notes/a.md", "# Garden\n\nWater the tomatoes every morning.\n")
        self.vault.write_note(
            "notes/b.md", "# Morning pages\n\nWrite three pages about tomatoes.\n"
        )
        store = self.store()
        turn = store.append_turn("s1", "user", "Water the tomatoes at noon.")
        noise = store.append_turn("s1", "user", "The bakery opens at seven.")
        hits = store.recall("tomatoes water morning")
        self.assertEqual([h.kind for h in hits], ["note", "turn", "note"])
        self.assertEqual([h.source for h in hits], ["notes/a.md", f"turn:{turn.turn_id}", "notes/b.md"])
        self.assertEqual([h.score for h in hits], [3.0, 2.0, 2.0])
        self.assertNotIn(noise.turn_id, {h.turn.turn_id for h in hits if h.turn})

    def test_token_budget_skips_oversized_hits_and_limit_is_enforced(self) -> None:
        self.vault.write_note("notes/priority.md", "# Priority\n\npriority alpha.\n")
        store = self.store()
        long_turn = store.append_turn(
            "s1", "user", "priority " + "zeta " * 40 + "priority",
            timestamp="2026-12-10T00:00:00+00:00",
        )
        small_turn = store.append_turn(
            "s1", "user", "priority ok.", timestamp="2026-12-11T00:00:00+00:00"
        )
        everything = store.recall("priority", limit=10, token_budget=10_000)
        self.assertEqual([h.kind for h in everything], ["turn", "note", "turn"])
        self.assertEqual(
            [h.turn for h in everything if h.turn is not None], [long_turn, small_turn]
        )
        costs = [estimate_tokens(h.text) for h in everything]
        self.assertEqual((estimate_tokens(""), estimate_tokens("abcd"), estimate_tokens("abcde")), (0, 1, 2))
        self.assertGreater(costs[0], costs[1] + costs[2])

        budget = costs[1] + costs[2]
        budgeted = store.recall("priority", limit=10, token_budget=budget)
        self.assertEqual([h.kind for h in budgeted], ["note", "turn"])
        self.assertEqual([h.turn for h in budgeted if h.turn is not None], [small_turn])
        spent = sum(estimate_tokens(h.text) for h in budgeted)
        self.assertLessEqual(spent, budget)
        self.assertEqual(spent, budget)

        limited = store.recall("priority", limit=1, token_budget=10_000)
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0].turn, long_turn)
        self.assertEqual(store.recall("priority", limit=0), [])
        self.assertEqual(store.recall("priority", token_budget=0), [])
        self.assertEqual(store.recall("priority", token_budget=1), [])
        self.assertEqual(store.recall("priority", token_budget=costs[2] - 1), [])
        with self.assertRaises(ValueError):
            store.recall("priority", token_budget=-1)
        with self.assertRaises(ValueError):
            store.recall("priority", limit=-1)
        with self.assertRaises(TypeError):
            store.recall(None)  # type: ignore[arg-type]

    def test_empty_query_empty_store_and_missing_vault(self) -> None:
        store = self.store()
        for query in ("", "   ", "\n\t", "the and of", "?"):
            with self.subTest(query=query):
                self.assertEqual(store.recall(query), [])
        self.assertEqual(store.recall("anything"), [])
        self.assertEqual(store.recall("anything", limit=5, token_budget=50), [])

        store.append_turn("s1", "user", "The lantern is on the porch.")
        self.assertEqual(store.recall(""), [])
        self.assertEqual(store.recall("  \n"), [])
        self.assertEqual(len(store.recall("lantern porch")), 1)

        missing = self.root / "missing-vault"
        turns_only = MemoryStore(
            db_path=self.root / "only" / "turns.sqlite3", vault_dir=missing
        )
        self.assertEqual(turns_only.recall("lantern"), [])
        self.assertFalse(missing.exists())
        t = turns_only.append_turn("s9", "user", "A lantern alone in turns.")
        hits = turns_only.recall("lantern")
        self.assertEqual([(h.kind, h.turn) for h in hits], [("turn", t)])
        self.assertFalse(missing.exists())

    def test_provenance_shapes_for_turn_and_section_hits(self) -> None:
        store = self.store()
        turn = store.append_turn(
            "session-7",
            "user",
            "Priority: submit the grant renewal.",
            timestamp="2026-12-15T10:30:00+07:00",
        )
        self.vault.write_note(
            "notes/grant.md", "# Grant\n\nSubmit the grant renewal form.\n"
        )
        hits = store.recall("grant renewal")
        self.assertEqual(len(hits), 2)
        by_kind = {hit.kind: hit for hit in hits}
        self.assertEqual(set(by_kind), {"turn", "note"})

        turn_hit = by_kind["turn"]
        self.assertIsInstance(turn_hit, MemoryHit)
        self.assertEqual(turn_hit.source, f"turn:{turn.turn_id}")
        self.assertEqual(turn_hit.turn, turn)
        self.assertEqual(turn_hit.turn.session_id, "session-7")
        self.assertEqual(turn_hit.turn.role, "user")
        self.assertEqual(turn_hit.turn.created_at, "2026-12-15T03:30:00.000000+00:00")
        self.assertIsNone(turn_hit.source_ref)
        self.assertEqual(turn_hit.text, "Priority: submit the grant renewal.")
        self.assertIsInstance(turn_hit.score, float)
        self.assertGreater(turn_hit.score, 0)
        self.assertFalse(turn_hit.source.startswith("notes/"))

        note_hit = by_kind["note"]
        self.assertEqual(note_hit.source, "notes/grant.md")
        self.assertIsNone(note_hit.turn)
        self.assertIsInstance(note_hit.source_ref, SourceRef)
        ref = note_hit.source_ref
        lines = (
            (self.vault_dir / "notes" / "grant.md").read_text(encoding="utf-8").splitlines()
        )
        expected = "\n".join(lines[ref.line_start - 1 : ref.line_end])
        self.assertEqual(note_hit.text, expected)
        self.assertEqual(ref.path, "notes/grant.md")
        self.assertEqual(ref.heading, "Grant")
        self.assertEqual((ref.line_start, ref.line_end), (1, 3))
        self.assertEqual(ref.sha256, sha256_text(expected))
        self.assertEqual(
            ref, SourceRef("notes/grant.md", "Grant", 1, 3, sha256_text(expected))
        )
        self.assertIsInstance(note_hit.score, float)
        self.assertGreater(note_hit.score, 0)

    def test_user_turns_since_filters_role_session_and_time_oldest_first(self) -> None:
        store = self.store()
        store.append_turn("s", "user", "too old", timestamp="2026-12-08T08:59:59+00:00")
        store.append_turn("other", "user", "other session", timestamp="2026-12-14T10:00:00+00:00")
        store.append_turn("s", "assistant", "assistant words", timestamp="2026-12-14T11:00:00+00:00")
        store.append_turn("s", "user", "first note", timestamp="2026-12-10T09:00:00+00:00")
        store.append_turn("s", "user", "second note", timestamp="2026-12-15T08:30:00+00:00")
        turns = store.user_turns_since(
            "s", datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc), max_chars=100
        )
        self.assertEqual([turn.content for turn in turns], ["first note", "second note"])
        self.assertEqual([turn.role for turn in turns], ["user", "user"])
        self.assertEqual([turn.session_id for turn in turns], ["s", "s"])
        self.assertEqual(turns[0].created_at, "2026-12-10T09:00:00.000000+00:00")
        self.assertEqual(store.user_turns_since("s", "2026-12-15T08:30:00+00:00", max_chars=100)[0].content, "second note")
        self.assertEqual(store.user_turns_since("s", "2026-12-15T08:30:00.000001+00:00", max_chars=100), [])
        self.assertEqual(store.user_turns_since("missing", datetime(2026, 12, 1, tzinfo=timezone.utc)), [])
        self.assertEqual(store.user_turns_since("s", datetime(2026, 12, 1, tzinfo=timezone.utc), max_chars=0), [])

    def test_user_turns_since_keeps_newest_content_within_char_cap(self) -> None:
        store = self.store()
        store.append_turn("s", "user", "older note")
        store.append_turn("s", "user", "newest note")
        since = datetime(2026, 12, 1, tzinfo=timezone.utc)
        both = store.user_turns_since("s", since, max_chars=len("older note") + len("newest note"))
        self.assertEqual([turn.content for turn in both], ["older note", "newest note"])
        newest_only = store.user_turns_since("s", since, max_chars=20)
        self.assertEqual([turn.content for turn in newest_only], ["newest note"])
        tail = store.user_turns_since("s", since, max_chars=5)
        self.assertEqual([turn.content for turn in tail], [" note"])
        self.assertEqual([turn.content for turn in store.user_turns_since("s", since, max_chars=len("newest note"))], ["newest note"])
        with self.assertRaises(ValueError):
            store.user_turns_since("s", since, max_chars=-1)
        with self.assertRaises(TypeError):
            store.user_turns_since(None, since)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            store.user_turns_since("s", "not-a-timestamp")

    def test_all_user_turns_since_merges_sessions_with_filters_and_char_cap(self) -> None:
        store = self.store()
        store.append_turn("s1", "user", "too old", timestamp="2026-12-08T08:59:59+00:00")
        store.append_turn("s2", "assistant", "assistant words", timestamp="2026-12-14T11:00:00+00:00")
        store.append_turn("s2", "user", "earlier session note", timestamp="2026-12-10T09:00:00+00:00")
        store.append_turn("s1", "user", "tie earlier", timestamp="2026-12-14T10:00:00+00:00")
        store.append_turn("s2", "user", "tie later", timestamp="2026-12-14T10:00:00+00:00")
        store.append_turn("s1", "user", "newest note", timestamp="2026-12-15T08:30:00+00:00")
        since = datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc)
        turns = store.all_user_turns_since(since, max_chars=200)
        self.assertEqual(
            [turn.content for turn in turns],
            ["earlier session note", "tie earlier", "tie later", "newest note"],
        )
        self.assertEqual([turn.session_id for turn in turns], ["s2", "s1", "s2", "s1"])
        self.assertEqual([turn.role for turn in turns], ["user"] * 4)
        self.assertEqual(
            [turn.content for turn in store.all_user_turns_since("2026-12-15T08:30:00+00:00")],
            ["newest note"],
        )
        self.assertEqual(store.all_user_turns_since("2026-12-15T08:30:00.000001+00:00"), [])
        both = store.all_user_turns_since(
            since, max_chars=len("tie later") + len("newest note")
        )
        self.assertEqual([turn.content for turn in both], ["tie later", "newest note"])
        self.assertEqual(
            [turn.content for turn in store.all_user_turns_since(since, max_chars=5)],
            [" note"],
        )
        self.assertEqual(store.all_user_turns_since(since, max_chars=0), [])
        with self.assertRaises(ValueError):
            store.all_user_turns_since(since, max_chars=-1)
        with self.assertRaises(ValueError):
            store.all_user_turns_since(since, max_chars=True)
        with self.assertRaises(ValueError):
            store.all_user_turns_since("not-a-timestamp")


if __name__ == "__main__":
    unittest.main()
