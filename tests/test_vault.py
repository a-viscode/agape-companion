"""Slice 1 tests: vault initialisation, anchor guard, and path confinement."""

from __future__ import annotations

import re
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion import __version__
from agape_companion.config import Config
from agape_companion.models import SourceRef
from agape_companion.vault import (
    DEFAULT_TEMPLATE,
    Vault,
    VaultNotEmptyError,
    VaultPathError,
)


class VaultTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)
        self.target = self.tmp_path / "vault"
        self.vault = Vault.init(self.target)

    def snapshot(self) -> dict[str, bytes]:
        return {
            p.relative_to(self.target).as_posix(): p.read_bytes()
            for p in self.target.rglob("*")
            if p.is_file()
        }

    def test_fresh_init_copies_template_and_anchor(self) -> None:
        template_anchor = DEFAULT_TEMPLATE / "anchors" / "agape.md"
        anchor = self.target / "anchors" / "agape.md"
        self.assertTrue(anchor.is_file())
        self.assertEqual(anchor.read_bytes(), template_anchor.read_bytes())
        text = self.vault.read_anchor()
        self.assertEqual(text, anchor.read_text(encoding="utf-8"))
        self.assertIn("# Agape Anchor", text)
        self.assertIn("Not a tool. A companion.", text)
        for behaviour in (
            "Love is Honesty, Conveyed Well — no sycophancy or appeasement; truth with care and empathy.",
            "Self-Disciplinary Intuition + Runbook Workflows — acts, follows structured runbooks, judgement on edge cases.",
            "Memory Tracing & Pathing — consistent persona over time, persistent own vault, continuous coherent relationship.",
        ):
            self.assertIn(behaviour, text)

    def test_reinit_on_non_empty_target_refuses_and_leaves_files_untouched(self) -> None:
        self.vault.write_note("notes/keep.md", "keep me\n")
        before = self.snapshot()
        with self.assertRaises(VaultNotEmptyError):
            Vault.init(self.target)
        self.assertEqual(self.snapshot(), before)

    def test_init_accepts_existing_empty_directory(self) -> None:
        empty = self.tmp_path / "empty"
        empty.mkdir()
        vault = Vault.init(empty)
        self.assertTrue((empty / "anchors" / "agape.md").is_file())
        self.assertEqual(vault.read_anchor(), self.vault.read_anchor())

    def test_anchor_read_does_not_make_anchor_writable(self) -> None:
        before = self.vault.read_anchor()
        for relative in ("anchors/agape.md", "anchors/new.md", "anchors/sub/note.md"):
            with self.subTest(path=relative):
                with self.assertRaises(VaultPathError):
                    self.vault.write_note(relative, "changed\n")
        self.assertEqual(self.vault.read_anchor(), before)
        self.assertEqual(
            sorted(
                p.relative_to(self.target).as_posix()
                for p in (self.target / "anchors").rglob("*")
            ),
            ["anchors/agape.md"],
        )

    def test_traversal_and_absolute_paths_rejected(self) -> None:
        bad_paths = (
            "../escape.md",
            "notes/../../escape.md",
            r"notes\..\..\escape.md",
            "/escape.md",
            "C:\\escape.md",
            str(self.target / "notes" / "absolute.md"),
            "//server/share/escape.md",
        )
        for relative in bad_paths:
            with self.subTest(path=relative):
                with self.assertRaises(VaultPathError):
                    self.vault.write_note(relative, "nope\n")
                with self.assertRaises(VaultPathError):
                    self.vault.read_text(relative)
        self.assertFalse((self.tmp_path / "escape.md").exists())

    def test_note_write_round_trip_and_list(self) -> None:
        content = "# Weekly plan\n\n- remember this\n"
        written = self.vault.write_note("notes/plans/weekly.md", content)
        self.assertTrue(written.is_file())
        self.assertEqual(self.vault.read_text("notes/plans/weekly.md"), content)
        self.assertEqual(self.vault.list_notes("notes"), ["notes/plans/weekly.md"])
        self.assertEqual(
            self.vault.list_notes(),
            ["anchors/agape.md", "notes/plans/weekly.md", "runbooks/weekly-review.md"],
        )

    def test_symlink_escape_is_rejected_when_available(self) -> None:
        outside = self.tmp_path / "outside"
        outside.mkdir()
        link = self.target / "linked"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("directory symlinks are not available here")
        with self.assertRaises(VaultPathError):
            self.vault.write_note("linked/escape.md", "nope\n")
        self.assertFalse((outside / "escape.md").exists())

    def test_template_contains_no_personal_paths_or_secrets(self) -> None:
        banned = (
            re.compile(r"[A-Za-z]:\\"),
            re.compile(r"/(?:home|Users)/"),
            re.compile(r"sk-[A-Za-z0-9]{10,}"),
            re.compile(r"127\.0\.0\.1:\d+"),
            re.compile(r"https?://"),
        )
        files = [p for p in DEFAULT_TEMPLATE.rglob("*") if p.is_file()]
        self.assertTrue(files)
        for path in files:
            text = path.read_text(encoding="utf-8")
            for pattern in banned:
                with self.subTest(file=path.name, pattern=pattern.pattern):
                    self.assertNotRegex(text, pattern)

    def test_default_template_lives_inside_the_package(self) -> None:
        import agape_companion

        package_dir = Path(agape_companion.__file__).resolve().parent
        self.assertEqual(DEFAULT_TEMPLATE, package_dir / "vault_template")
        self.assertTrue((DEFAULT_TEMPLATE / "anchors" / "agape.md").is_file())
        self.assertTrue((DEFAULT_TEMPLATE / "runbooks" / "weekly-review.md").is_file())

    def test_packaged_template_matches_root_template_bytes(self) -> None:
        root_template = REPO_ROOT / "vault_template"
        if not root_template.is_dir():
            self.skipTest("repo-root vault_template is not present in an installed build")

        def snapshot(base: Path) -> dict[str, bytes]:
            return {
                p.relative_to(base).as_posix(): p.read_bytes()
                for p in base.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            }

        root = snapshot(root_template)
        packaged = snapshot(DEFAULT_TEMPLATE)
        self.assertIn("anchors/agape.md", packaged)
        self.assertIn("runbooks/weekly-review.md", packaged)
        self.assertEqual(sorted(packaged), sorted(root))
        for relative in sorted(set(root) | set(packaged)):
            with self.subTest(path=relative):
                self.assertEqual(packaged.get(relative), root.get(relative))


class SliceSkeletonTests(unittest.TestCase):
    def test_version(self) -> None:
        self.assertEqual(__version__, "0.1.0")

    def test_config_for_install_creates_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profile" / "data"
            config = Config.for_install(root)
            self.assertEqual(config.vault_dir, (root / "vault").resolve())
            self.assertEqual(config.db_path, (root / "memory.sqlite3").resolve())
            self.assertFalse(root.exists())
            explicit = Config(vault_dir=root / "v", db_path=root / "m.db")
            self.assertEqual(explicit.vault_dir, (root / "v").resolve())
            self.assertFalse(root.exists())

    def test_config_for_install_with_explicit_vault_dir_creates_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "profile" / "agape-data"
            vault_dir = Path(tmp) / "agape-vault"
            config = Config.for_install(data_root, vault_dir=vault_dir)
            self.assertEqual(config.vault_dir, vault_dir.resolve())
            self.assertEqual(config.db_path, (data_root / "memory.sqlite3").resolve())
            self.assertEqual(config.budget_path, (data_root / "budget.sqlite3").resolve())
            self.assertFalse(data_root.exists())
            self.assertFalse(vault_dir.exists())

    def test_source_ref_is_frozen(self) -> None:
        ref = SourceRef(
            path="notes/plans/weekly.md",
            heading="Weekly plan",
            line_start=1,
            line_end=3,
            sha256="a" * 64,
        )
        with self.assertRaises(FrozenInstanceError):
            ref.path = "notes/other.md"


if __name__ == "__main__":
    unittest.main()
