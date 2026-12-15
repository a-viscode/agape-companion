"""Packaging tests: console entry point, metadata, license, docs and installed-layout proxy."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class PyprojectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pyproject = tomllib.loads(
            (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )

    def test_console_script_points_at_cli_main(self) -> None:
        scripts = self.pyproject["project"]["scripts"]
        self.assertEqual(scripts["agape"], "agape_companion.cli:main")

    def test_core_metadata(self) -> None:
        project = self.pyproject["project"]
        self.assertEqual(project["name"], "agape-companion")
        self.assertEqual(project["requires-python"], ">=3.11")
        self.assertEqual(project["readme"], "README.md")
        self.assertEqual(project["license"], "MIT")
        self.assertIn("LICENSE", project["license-files"])
        self.assertEqual(project["dependencies"], [])

    def test_template_is_declared_as_package_data(self) -> None:
        data = self.pyproject["tool"]["setuptools"]["package-data"]["agape_companion"]
        self.assertIn("vault_template/**/*.md", data)
        self.assertTrue((REPO_ROOT / "src" / "agape_companion" / "vault_template").is_dir())

    def test_license_file_is_mit(self) -> None:
        text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("MIT License"))
        self.assertIn("Agape Companion contributors", text)
        self.assertIn("Permission is hereby granted", text)

    def test_gitignore_covers_runtime_artifacts(self) -> None:
        entries = {
            line.strip()
            for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        }
        for expected in (
            "__pycache__/",
            "*.pyc",
            ".venv/",
            "dist/",
            "build/",
            "*.egg-info/",
            "*.sqlite3",
            "*.sqlite3-wal",
            "*.sqlite3-shm",
            ".agape/",
            "demo-data/",
            ".env",
        ):
            with self.subTest(entry=expected):
                self.assertIn(expected, entries)

    def test_setup_docs_cover_core_onboarding(self) -> None:
        docs = (REPO_ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8")
        for needle in (
            "ollama pull gemma4:e4b",
            "agape setup",
            "agape doctor",
            "DEEPSEEK_API_KEY",
            "vaultDir",
            "Agape Companion",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, docs)

    def test_readme_links_setup_docs_and_install(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("docs/SETUP.md", readme)
        self.assertIn("pip install .", readme)
        self.assertNotIn("build not started", readme.lower())


class InstalledLayoutProxyTests(unittest.TestCase):
    """Copied package tree, no repo-root template: proves DEFAULT_TEMPLATE is package-relative."""

    def test_copied_package_tree_initialises_vault_without_repo_root_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            installed = base / "site-packages"
            shutil.copytree(
                REPO_ROOT / "src" / "agape_companion",
                installed / "agape_companion",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            self.assertFalse((base / "vault_template").exists())
            script = "\n".join(
                [
                    "import json, sys",
                    "from pathlib import Path",
                    "from agape_companion.vault import DEFAULT_TEMPLATE, Vault",
                    "target = Path(sys.argv[1]) / 'fresh-vault'",
                    "vault = Vault.init(target)",
                    "anchor = vault.read_anchor()",
                    "print(json.dumps({",
                    "    'template': str(DEFAULT_TEMPLATE),",
                    "    'template_exists': DEFAULT_TEMPLATE.is_dir(),",
                    "    'anchor_has_title': '# Agape Anchor' in anchor,",
                    "    'notes': vault.list_notes(),",
                    "}))",
                ]
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(installed)
            env.pop("PYTHONHOME", None)
            completed = subprocess.run(
                [sys.executable, "-c", script, tmp],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
            self.assertTrue(payload["template_exists"])
            self.assertEqual(
                Path(payload["template"]).resolve(),
                (installed / "agape_companion" / "vault_template").resolve(),
            )
            self.assertTrue(payload["anchor_has_title"])
            self.assertEqual(
                payload["notes"], ["anchors/agape.md", "runbooks/weekly-review.md"]
            )


if __name__ == "__main__":
    unittest.main()
