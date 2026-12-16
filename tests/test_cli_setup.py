"""Tests for `agape setup` and `agape doctor`: no real Ollama, no network."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion.cli import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DOCTOR_HTTP_TIMEOUT,
    PULL_TIMEOUT,
    build_parser,
    main,
)
from agape_companion.vault import Vault


class FakeResponse:
    def __init__(self, body: object) -> None:
        self._body = (
            body
            if isinstance(body, (bytes, bytearray))
            else json.dumps(body).encode("utf-8")
        )
        self.closed = False

    def read(self, amount: int = -1) -> bytes:
        if amount is not None and amount > 0:
            return bytes(self._body[:amount])
        return bytes(self._body)

    def close(self) -> None:
        self.closed = True


class FakeOpener:
    def __init__(self, body: object = None, error: BaseException | None = None) -> None:
        self.body = body
        self.error = error
        self.requests: list[tuple[object, float | None]] = []

    def __call__(self, request: object, timeout: float | None = None) -> FakeResponse:
        self.requests.append((request, timeout))
        if self.error is not None:
            raise self.error
        if isinstance(self.body, FakeResponse):
            return self.body
        return FakeResponse(self.body)


class FakeRunner:
    def __init__(
        self, result: object = None, error: BaseException | None = None
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, argv: list[str], **kwargs: object) -> object:
        self.calls.append((list(argv), dict(kwargs)))
        if self.error is not None:
            raise self.error
        return self.result


def run_cli(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    opener: object = None,
    runner: object = None,
    which: object = None,
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        argv,
        env={} if env is None else env,
        stdout=out,
        stderr=err,
        ollama_opener=opener,
        subprocess_runner=runner,
        which=which,
    )
    return code, out.getvalue(), err.getvalue()


TAGS = {
    "models": [
        {"name": "gemma4:e4b", "model": "gemma4:e4b", "size": 5_000_000_000},
        {"name": "llama3:latest", "size": 4_000_000_000},
    ]
}


class SetupTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "data"
        self.vault = self.tmp / "vault"

    def args(self, *extra: str) -> list[str]:
        return [
            "setup",
            "--root",
            str(self.root),
            "--vault-dir",
            str(self.vault),
            *extra,
        ]

    def test_setup_creates_vault_from_packaged_template_and_data_root(self) -> None:
        code, out, err = run_cli(self.args())
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["command"], "setup")
        self.assertEqual(payload["vault_status"], "created")
        self.assertEqual(payload["root"], str(self.root.resolve()))
        self.assertEqual(payload["vault"], str(self.vault.resolve()))
        self.assertTrue((self.vault / "anchors" / "agape.md").is_file())
        self.assertTrue((self.vault / "runbooks" / "weekly-review.md").is_file())
        self.assertTrue((self.root / "memory.sqlite3").is_file())
        self.assertFalse((self.vault / "memory.sqlite3").exists())
        self.assertEqual(payload["pull"], {"requested": False, "status": "not_requested"})
        self.assertEqual(payload["model"], DEFAULT_OLLAMA_MODEL)
        self.assertEqual(payload["ollama_host"], DEFAULT_OLLAMA_HOST)
        steps = " ".join(payload["next_steps"])
        self.assertIn("ollama pull gemma4:e4b", steps)
        self.assertIn("agape doctor", steps)
        self.assertIn("root=", steps)
        self.assertIn("vaultDir=", steps)

    def test_setup_default_vault_is_root_vault(self) -> None:
        code, out, err = run_cli(["setup", "--root", str(self.root)])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        expected_vault = (self.root / "vault").resolve()
        self.assertEqual(payload["vault"], str(expected_vault))
        self.assertTrue((expected_vault / "anchors" / "agape.md").is_file())
        self.assertTrue((self.root / "memory.sqlite3").is_file())

    def test_setup_reports_read_only_vaults_without_writing_them(self) -> None:
        first = self.tmp / "External_One"
        second = self.tmp / "External_Two"
        first.mkdir()
        second.mkdir()
        note = first / "note.md"
        original = "# Note\n\nKeep me read-only.\n"
        note.write_text(original, encoding="utf-8")
        code, out, err = run_cli(
            self.args(
                "--read-only-vault", str(first),
                "--read-only-vault", str(second),
            )
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(
            payload["read_only_vaults"],
            [str(first.resolve()), str(second.resolve())],
        )
        self.assertEqual(note.read_text(encoding="utf-8"), original)
        self.assertFalse((first / "memory.sqlite3").exists())
        self.assertFalse(any(second.iterdir()))

    def test_setup_is_idempotent_and_preserves_notes(self) -> None:
        first_code, first_out, first_err = run_cli(self.args())
        self.assertEqual(first_code, 0, first_err)
        Vault(self.vault).write_note("notes/keep.md", "keep me\n")
        code, out, err = run_cli(self.args())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["vault_status"], "existing")
        self.assertEqual(
            (self.vault / "notes" / "keep.md").read_text(encoding="utf-8"), "keep me\n"
        )
        self.assertEqual(
            Vault(self.vault).read_anchor(),
            (self.vault / "anchors" / "agape.md").read_text(encoding="utf-8"),
        )

    def test_setup_accepts_existing_empty_vault_dir(self) -> None:
        self.vault.mkdir(parents=True)
        code, out, err = run_cli(self.args())
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["vault_status"], "created")
        self.assertTrue((self.vault / "anchors" / "agape.md").is_file())

    def test_setup_refuses_non_empty_non_vault_without_overwriting(self) -> None:
        self.vault.mkdir(parents=True)
        (self.vault / "keep.txt").write_text("keep me", encoding="utf-8")
        code, out, err = run_cli(self.args())
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["vault_status"], "invalid")
        self.assertEqual((self.vault / "keep.txt").read_text(encoding="utf-8"), "keep me")
        self.assertFalse((self.vault / "anchors" / "agape.md").exists())
        self.assertIn("never overwrites", payload["next_steps"][0])
        self.assertEqual(err, "")

    def test_setup_pull_model_runs_argv_without_shell(self) -> None:
        runner = FakeRunner(
            SimpleNamespace(returncode=0, stdout="pulling manifest\nsuccess\n", stderr="")
        )
        code, out, err = run_cli(
            self.args("--pull-model"),
            runner=runner,
            which=lambda name: "/stub/ollama" if name == "ollama" else None,
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["pull"]["requested"], True)
        self.assertEqual(payload["pull"]["status"], "pulled")
        self.assertEqual(payload["pull"]["returncode"], 0)
        self.assertEqual(payload["pull"]["detail"], "success")
        self.assertEqual(len(runner.calls), 1)
        argv, kwargs = runner.calls[0]
        self.assertEqual(argv, ["/stub/ollama", "pull", "gemma4:e4b"])
        self.assertIs(kwargs["shell"], False)
        self.assertIs(kwargs["capture_output"], True)
        self.assertEqual(kwargs["timeout"], PULL_TIMEOUT)
        self.assertFalse(any("ollama pull" in s for s in payload["next_steps"]))

    def test_setup_pull_model_uses_requested_model(self) -> None:
        runner = FakeRunner(SimpleNamespace(returncode=0, stdout="success\n", stderr=""))
        code, out, _ = run_cli(
            self.args("--model", "llama3:latest", "--pull-model"),
            runner=runner,
            which=lambda name: "C:\\stub\\ollama.exe",
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            runner.calls[0][0], ["C:\\stub\\ollama.exe", "pull", "llama3:latest"]
        )
        self.assertEqual(json.loads(out)["model"], "llama3:latest")

    def test_setup_pull_model_without_ollama_reports_next_step(self) -> None:
        runner = FakeRunner(error=AssertionError("must not be called"))
        code, out, err = run_cli(
            self.args("--pull-model"), runner=runner, which=lambda name: None
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["pull"]["status"], "unavailable")
        self.assertIsNone(payload["pull"]["returncode"])
        self.assertIn("not found", payload["pull"]["detail"])
        self.assertEqual(runner.calls, [])
        self.assertTrue(
            any("ollama pull gemma4:e4b" in s for s in payload["next_steps"])
        )

    def test_setup_pull_model_failure_is_reported_and_sanitized(self) -> None:
        runner = FakeRunner(
            SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="Error: pull model manifest\x1b[31m: file does not exist\n",
            )
        )
        code, out, err = run_cli(
            self.args("--pull-model"),
            runner=runner,
            which=lambda name: "/stub/ollama",
        )
        self.assertEqual(code, 0, err)
        self.assertNotIn("\x1b", out)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["pull"]["status"], "failed")
        self.assertEqual(payload["pull"]["returncode"], 1)
        self.assertIn("Error: pull model manifest", payload["pull"]["detail"])
        self.assertTrue(
            any("ollama pull gemma4:e4b" in s for s in payload["next_steps"])
        )

    def test_setup_pull_model_timeout_is_reported(self) -> None:
        runner = FakeRunner(error=subprocess.TimeoutExpired(["ollama"], PULL_TIMEOUT))
        code, out, _ = run_cli(
            self.args("--pull-model"),
            runner=runner,
            which=lambda name: "/stub/ollama",
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["pull"]["status"], "failed")
        self.assertIn("timed out", payload["pull"]["detail"])

    def test_setup_redacts_api_key_from_pull_detail(self) -> None:
        secret = "sk-setup-secret-123"
        runner = FakeRunner(
            SimpleNamespace(returncode=1, stdout="", stderr=f"failed with {secret}\n")
        )
        code, out, err = run_cli(
            self.args("--pull-model"),
            env={"DEEPSEEK_API_KEY": secret},
            runner=runner,
            which=lambda name: "/stub/ollama",
        )
        self.assertEqual(code, 0, err)
        self.assertNotIn(secret, out)
        self.assertNotIn(secret, err)
        self.assertIn("[redacted]", json.loads(out)["pull"]["detail"])

    def test_setup_rejects_bad_model_and_host_values(self) -> None:
        runner = FakeRunner(error=AssertionError("must not be called"))
        cases = (
            ("--model", ""),
            ("--model", "bad model"),
            ("--model", "bad\x1bmodel"),
            ("--ollama-host", "ftp://localhost:11434"),
            ("--ollama-host", "http://localhost:11434 evil"),
        )
        for flag, value in cases:
            with self.subTest(flag=flag, value=value):
                code, out, err = run_cli(
                    self.args("--pull-model", flag, value),
                    runner=runner,
                    which=lambda name: "/stub/ollama",
                )
                self.assertEqual(code, 1)
                self.assertNotIn("\x1b", err)
                self.assertIn("error:", err)
                self.assertEqual(runner.calls, [])
        self.assertFalse(self.vault.exists())

    def test_setup_fails_when_vault_path_is_a_file(self) -> None:
        self.vault.parent.mkdir(parents=True, exist_ok=True)
        self.vault.write_text("not a directory", encoding="utf-8")
        code, out, _ = run_cli(self.args())
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["vault_status"], "invalid")
        self.assertEqual(self.vault.read_text(encoding="utf-8"), "not a directory")


class DoctorTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "data"
        self.vault = self.tmp / "vault"

    def args(self, *extra: str) -> list[str]:
        return [
            "doctor",
            "--root",
            str(self.root),
            "--vault-dir",
            str(self.vault),
            *extra,
        ]

    def make_install(self) -> None:
        code, out, err = run_cli(
            [
                "setup",
                "--root",
                str(self.root),
                "--vault-dir",
                str(self.vault),
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["vault_status"], "created")

    @staticmethod
    def checks(payload: dict[str, object]) -> dict[str, dict[str, object]]:
        return {check["name"]: check for check in payload["checks"]}  # type: ignore[index]

    def test_doctor_ready_with_model_present_and_cloud_key(self) -> None:
        self.make_install()
        opener = FakeOpener(TAGS)
        secret = "sk-doctor-secret-456"
        code, out, err = run_cli(
            self.args(), env={"DEEPSEEK_API_KEY": secret}, opener=opener
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertNotIn(secret, out)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertIs(payload["ready"], True)
        self.assertEqual(payload["command"], "doctor")
        checks = self.checks(payload)
        for name in (
            "python",
            "vault",
            "vault_anchor",
            "vault_no_databases",
            "data_dir",
            "ollama",
            "model",
        ):
            with self.subTest(check=name):
                self.assertIs(checks[name]["ok"], True)
        self.assertIs(checks["cloud"]["configured"], True)
        self.assertIs(checks["cloud"]["optional"], True)
        self.assertIs(checks["cloud"]["ok"], True)
        self.assertIn("DEEPSEEK_API_KEY is set", checks["cloud"]["detail"])
        self.assertEqual(len(opener.requests), 1)
        request, timeout = opener.requests[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/tags")
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(timeout, DOCTOR_HTTP_TIMEOUT)
        self.assertIn("Agape Companion", payload["next_steps"][-1])

    def test_doctor_ready_without_cloud_key(self) -> None:
        self.make_install()
        code, out, _ = run_cli(self.args(), env={}, opener=FakeOpener(TAGS))
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIs(payload["ready"], True)
        cloud = self.checks(payload)["cloud"]
        self.assertIs(cloud["configured"], False)
        self.assertIn("DEEPSEEK_API_KEY is not set", cloud["detail"])

    def test_doctor_unreachable_ollama_fails_ready(self) -> None:
        self.make_install()
        opener = FakeOpener(
            error=urllib.error.URLError(ConnectionRefusedError("connection refused"))
        )
        code, out, _ = run_cli(self.args(), opener=opener)
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertIs(payload["ok"], False)
        self.assertIs(payload["ready"], False)
        checks = self.checks(payload)
        self.assertIs(checks["vault"]["ok"], True)
        self.assertIs(checks["data_dir"]["ok"], True)
        self.assertIs(checks["ollama"]["ok"], False)
        self.assertIn("unreachable", checks["ollama"]["detail"])
        self.assertIs(checks["model"]["ok"], False)
        self.assertIn("not checked", checks["model"]["detail"])
        steps = " ".join(payload["next_steps"])
        self.assertIn("Ollama", steps)
        self.assertIn("https://ollama.com/download", steps)

    def test_doctor_missing_model_fails_ready(self) -> None:
        self.make_install()
        opener = FakeOpener({"models": [{"name": "llama3:latest"}]})
        code, out, _ = run_cli(self.args(), opener=opener)
        self.assertEqual(code, 1)
        payload = json.loads(out)
        checks = self.checks(payload)
        self.assertIs(checks["ollama"]["ok"], True)
        self.assertIs(checks["model"]["ok"], False)
        self.assertIn("gemma4:e4b", checks["model"]["detail"])
        self.assertIn("ollama pull gemma4:e4b", " ".join(payload["next_steps"]))

    def test_doctor_custom_host_model_and_latest_tag_matching(self) -> None:
        self.make_install()
        opener = FakeOpener({"models": [{"name": "qwen2.5:latest"}]})
        code, out, _ = run_cli(
            self.args(
                "--model", "qwen2.5", "--ollama-host", "http://localhost:9999/"
            ),
            opener=opener,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIs(payload["ready"], True)
        self.assertEqual(
            opener.requests[0][0].full_url, "http://localhost:9999/api/tags"
        )
        self.assertEqual(payload["model"], "qwen2.5")
        self.assertEqual(payload["ollama_host"], "http://localhost:9999")

    def test_doctor_accepts_model_field_in_tags(self) -> None:
        self.make_install()
        opener = FakeOpener({"models": [{"model": "gemma4:e4b"}]})
        code, out, _ = run_cli(self.args(), opener=opener)
        self.assertEqual(code, 0)
        self.assertIs(self.checks(json.loads(out))["model"]["ok"], True)

    def test_doctor_missing_install_suggests_setup_and_creates_nothing(self) -> None:
        code, out, _ = run_cli(self.args(), opener=FakeOpener(TAGS))
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertIs(payload["ready"], False)
        checks = self.checks(payload)
        self.assertIs(checks["vault"]["ok"], False)
        self.assertIs(checks["vault_anchor"]["ok"], False)
        self.assertIs(checks["data_dir"]["ok"], False)
        self.assertIn("agape setup --root", " ".join(payload["next_steps"]))
        self.assertFalse(self.root.exists())
        self.assertFalse(self.vault.exists())

    def test_doctor_flags_database_in_vault_but_stays_ready(self) -> None:
        self.make_install()
        (self.vault / "stray.sqlite3").write_bytes(b"x")
        code, out, _ = run_cli(self.args(), opener=FakeOpener(TAGS))
        self.assertEqual(code, 0)
        payload = json.loads(out)
        checks = self.checks(payload)
        self.assertIs(payload["ready"], True)
        self.assertIs(checks["vault_no_databases"]["ok"], False)
        self.assertIn("stray.sqlite3", checks["vault_no_databases"]["detail"])
        self.assertIn("Move SQLite", " ".join(payload["next_steps"]))

    def test_doctor_handles_http_errors_invalid_json_and_bad_payload(self) -> None:
        self.make_install()
        http_error = urllib.error.HTTPError(
            "http://localhost:11434/api/tags", 500, "Server Error", {}, None
        )
        cases = (
            ("http", http_error, "HTTP 500"),
            ("invalid-json", FakeResponse(b"not json"), "invalid JSON"),
            ("bad-payload", FakeResponse({"models": "nope"}), "unexpected payload"),
        )
        for name, result, expected in cases:
            with self.subTest(case=name):
                opener = (
                    FakeOpener(error=result)
                    if isinstance(result, BaseException)
                    else FakeOpener(result)
                )
                code, out, _ = run_cli(self.args(), opener=opener)
                self.assertEqual(code, 1)
                checks = self.checks(json.loads(out))
                self.assertIs(checks["ollama"]["ok"], False)
                self.assertIn(expected, checks["ollama"]["detail"])

    def test_doctor_sanitizes_control_characters_in_errors(self) -> None:
        self.make_install()
        opener = FakeOpener(error=OSError("boom \x1b[31mred\x07"))
        code, out, _ = run_cli(self.args(), opener=opener)
        self.assertEqual(code, 1)
        self.assertNotIn("\x1b", out)
        self.assertNotIn("\x07", out)
        payload = json.loads(out)
        self.assertIs(payload["ready"], False)

    def test_doctor_rejects_bad_host_value(self) -> None:
        code, out, err = run_cli(
            self.args("--ollama-host", "ftp://localhost:11434"),
            opener=FakeOpener(TAGS),
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("error:", err)

    def test_doctor_reports_external_vaults_and_optional_missing_keeps_ready(self) -> None:
        self.make_install()
        good = self.tmp / "Good_External"
        good.mkdir()
        (good / "note.md").write_text("# Note\n\nExternal atlas.\n", encoding="utf-8")
        missing = self.tmp / "Missing_External"
        code, out, err = run_cli(
            self.args(
                "--read-only-vault", str(good),
                "--read-only-vault", str(missing),
            ),
            opener=FakeOpener(TAGS),
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ready"], True)
        self.assertEqual(
            payload["read_only_vaults"], [str(good.resolve()), str(missing.resolve())]
        )
        entries = payload["external_vaults"]
        self.assertEqual(
            [e["path"] for e in entries],
            [str(good.resolve()), str(missing.resolve())],
        )
        self.assertEqual((entries[0]["exists"], entries[0]["readable"]), (True, True))
        self.assertEqual((entries[1]["exists"], entries[1]["readable"]), (False, False))
        check = self.checks(payload)["external_vaults"]
        self.assertIs(check["ok"], False)
        self.assertIs(check["optional"], True)
        self.assertIn("Optional read-only vault", " ".join(payload["next_steps"]))
        self.assertIn("Agape Companion", payload["next_steps"][-1])
        self.assertFalse(missing.exists())


class HelpTests(unittest.TestCase):
    def test_parser_read_only_vault_flags_and_chat_cloud_opt_in(self) -> None:
        parser = build_parser()
        minimal = {
            "init": [],
            "setup": [],
            "doctor": [],
            "remember": ["--session", "s", "--role", "user", "--text", "hello"],
            "recall": ["--query", "hello"],
            "chat": ["--text", "hello"],
            "weekly-review": ["--notes-file", "notes.txt"],
        }
        for command, extra in minimal.items():
            with self.subTest(command=command):
                args = parser.parse_args(
                    [command, *extra, "--read-only-vault", "C:\\one", "--read-only-vault", "C:\\two"]
                )
                self.assertEqual(args.read_only_vaults, ["C:\\one", "C:\\two"])
        self.assertIs(
            parser.parse_args(["chat", "--text", "hello"]).allow_external_memory_to_cloud,
            False,
        )
        self.assertIs(
            parser.parse_args(
                ["chat", "--text", "hello", "--allow-external-memory-to-cloud"]
            ).allow_external_memory_to_cloud,
            True,
        )

    def test_parser_lists_setup_and_doctor_under_agape(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.prog, "agape")
        help_text = parser.format_help()
        self.assertIn("setup", help_text)
        self.assertIn("doctor", help_text)

    def test_module_help_subprocess(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-m", "agape_companion.cli", "--help"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("usage: agape", completed.stdout)
        self.assertIn("setup", completed.stdout)
        self.assertIn("doctor", completed.stdout)


class DefaultRootTests(unittest.TestCase):
    MINIMAL_ARGS = {
        "init": [],
        "setup": [],
        "doctor": [],
        "remember": ["--session", "demo", "--role", "user", "--text", "hello"],
        "recall": ["--query", "rest"],
        "chat": ["--text", "hello"],
        "weekly-review": ["--notes-file", "notes.txt"],
    }

    def test_root_is_optional_on_every_subcommand(self) -> None:
        parser = build_parser()
        expected = str(Path.home() / ".agape-companion")
        for command, extra in self.MINIMAL_ARGS.items():
            with self.subTest(command=command):
                args = parser.parse_args([command, *extra])
                self.assertEqual(args.root, expected)
                self.assertIsNone(args.vault_dir)

    def test_every_subcommand_help_names_home_default(self) -> None:
        parser = build_parser()
        for command in self.MINIMAL_ARGS:
            with self.subTest(command=command):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer), self.assertRaises(
                    SystemExit
                ) as caught:
                    parser.parse_args([command, "--help"])
                self.assertEqual(caught.exception.code, 0)
                flattened = " ".join(buffer.getvalue().split())
                self.assertIn("default: ~/.agape-companion", flattened)

    def test_main_without_root_targets_home_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            out, err = io.StringIO(), io.StringIO()
            with mock.patch("agape_companion.cli.Path.home", return_value=fake_home):
                code = main(["setup"], env={}, stdout=out, stderr=err)
            self.assertEqual(code, 0, err.getvalue())
            payload = json.loads(out.getvalue())
            expected_root = fake_home / ".agape-companion"
            self.assertEqual(payload["root"], str(expected_root.resolve()))
            self.assertEqual(
                payload["vault"], str((expected_root / "vault").resolve())
            )
            self.assertEqual(payload["vault_status"], "created")
            self.assertTrue(
                (expected_root / "vault" / "anchors" / "agape.md").is_file()
            )
            self.assertTrue((expected_root / "memory.sqlite3").is_file())

    def test_default_root_flow_works_for_setup_doctor_remember_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            err = io.StringIO()
            with mock.patch("agape_companion.cli.Path.home", return_value=fake_home):
                setup_out = io.StringIO()
                self.assertEqual(
                    main(["setup"], env={}, stdout=setup_out, stderr=err), 0, err.getvalue()
                )
                doctor_out = io.StringIO()
                code = main(
                    ["doctor"],
                    env={},
                    stdout=doctor_out,
                    stderr=err,
                    ollama_opener=FakeOpener(TAGS),
                )
                self.assertEqual(code, 0, err.getvalue())
                self.assertIs(json.loads(doctor_out.getvalue())["ready"], True)
                remember_out = io.StringIO()
                code = main(
                    [
                        "remember",
                        "--session",
                        "demo",
                        "--role",
                        "user",
                        "--text",
                        "My priority is to rest on Sunday.",
                    ],
                    env={},
                    stdout=remember_out,
                    stderr=err,
                )
                self.assertEqual(code, 0, err.getvalue())
                self.assertEqual(json.loads(remember_out.getvalue())["session_id"], "demo")
                recall_out = io.StringIO()
                code = main(
                    ["recall", "--query", "rest Sunday"],
                    env={},
                    stdout=recall_out,
                    stderr=err,
                )
                self.assertEqual(code, 0, err.getvalue())
            hits = json.loads(recall_out.getvalue())["hits"]
            self.assertTrue(hits)
            self.assertIn("rest on Sunday", hits[0]["text"])
            self.assertTrue(
                (fake_home / ".agape-companion" / "memory.sqlite3").is_file()
            )


if __name__ == "__main__":
    unittest.main()
