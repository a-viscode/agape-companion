"""Stdlib argparse demo CLI for local Agape Companion flows."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from .budget import BudgetError
from .config import Config
from .core import Companion, CompanionError, CompanionReply
from .memory import MemoryHit, MemoryStore
from .providers import DeepSeekProvider, ProviderError
from .runbooks import RunbookError
from .vault import Vault, VaultError


DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:e4b"
MIN_PYTHON = (3, 11)
DOCTOR_HTTP_TIMEOUT = 2.0
DOCTOR_MAX_TAGS_BYTES = 4 * 1024 * 1024
PULL_TIMEOUT = 3600.0
REQUIRED_DOCTOR_CHECKS = ("python", "vault", "vault_anchor", "data_dir", "ollama", "model")
VAULT_DB_SUFFIXES = (".sqlite3", ".sqlite3-wal", ".sqlite3-shm", ".db")


class _LazyProvider:
    """Delay a provider factory until the first actual provider call."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._delegate: Any = None

    def chat(self, messages: Any, timeout: float | None = None) -> Any:
        if self._delegate is None:
            self._delegate = self._factory()
        return self._delegate.chat(messages, timeout=timeout)


def _terminal_safe(text: str) -> str:
    """Escape control characters (including ESC/ANSI and NUL) for terminal output."""
    output: list[str] = []
    for char in text:
        if unicodedata.category(char) == "Cc":
            output.append(f"\\u{ord(char):04x}")
        else:
            output.append(char)
    return "".join(output)


def _redact(text: str, secrets: Sequence[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def _emit(text: str, stream: TextIO, secrets: Sequence[str]) -> None:
    print(_terminal_safe(_redact(text, secrets)), file=stream)


def _validate_model(value: str) -> str:
    model = value.strip()
    if not model:
        raise ValueError("--model must be a non-empty string")
    if any(ch.isspace() or unicodedata.category(ch) == "Cc" for ch in model):
        raise ValueError("--model must not contain whitespace or control characters")
    return model


def _validate_ollama_host(value: str) -> str:
    host = value.strip().rstrip("/")
    if not host.lower().startswith(("http://", "https://")):
        raise ValueError("--ollama-host must be an http:// or https:// URL")
    if any(ch.isspace() or unicodedata.category(ch) == "Cc" for ch in host):
        raise ValueError("--ollama-host must not contain whitespace or control characters")
    return host


def _short_detail(value: object, limit: int = 240) -> str:
    """Collapse whitespace and non-printable characters for JSON check details."""
    text = "".join(ch if ch.isprintable() else " " for ch in str(value))
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def _inspect_vault(vault_dir: Path) -> tuple[bool, str]:
    if not vault_dir.exists() and not vault_dir.is_symlink():
        return False, "vault directory does not exist"
    if not vault_dir.is_dir():
        return False, "vault path is not a directory"
    try:
        anchor = Vault(vault_dir).read_anchor()
    except (VaultError, OSError) as exc:
        return False, _short_detail(exc)
    if not anchor.strip():
        return False, "vault anchor is empty"
    return True, "vault exists and anchors/agape.md is readable"


def _inspect_external_vault(vault_dir: Path) -> dict[str, Any]:
    """Report existence/readability of an optional read-only vault; never writes."""
    if not vault_dir.exists():
        return {
            "exists": False,
            "readable": False,
            "detail": "external vault does not exist (optional; recall skips it)",
        }
    if not vault_dir.is_dir():
        return {
            "exists": True,
            "readable": False,
            "detail": "external vault path is not a directory (recall skips it)",
        }
    try:
        with os.scandir(vault_dir) as entries:
            next(entries, None)
    except OSError as exc:
        return {
            "exists": True,
            "readable": False,
            "detail": _short_detail(f"external vault is not readable: {exc}"),
        }
    return {
        "exists": True,
        "readable": True,
        "detail": "external vault exists and is readable (read-only)",
    }


def _data_dir_writable(root: Path) -> tuple[bool, str]:
    if not root.exists():
        return False, "data directory does not exist"
    if not root.is_dir():
        return False, "data path is not a directory"
    probe: Path | None = None
    try:
        handle, name = tempfile.mkstemp(prefix=".agape-doctor-", dir=root)
        os.close(handle)
        probe = Path(name)
    except OSError as exc:
        return False, _short_detail(f"data directory is not writable: {exc}")
    finally:
        if probe is not None:
            try:
                probe.unlink()
            except OSError:
                pass
    return True, "data directory is writable"


def _find_vault_databases(vault_dir: Path) -> list[str]:
    found: list[str] = []
    if not vault_dir.is_dir():
        return found
    try:
        for base, dirs, files in os.walk(vault_dir):
            dirs[:] = [d for d in dirs if not (Path(base) / d).is_symlink()]
            for name in files:
                if name.lower().endswith(VAULT_DB_SUFFIXES):
                    found.append((Path(base) / name).relative_to(vault_dir).as_posix())
                    if len(found) >= 5:
                        return sorted(found)
    except OSError:
        pass
    return sorted(found)


def _fetch_ollama_models(
    host: str, *, opener: Any = None, timeout: float = DOCTOR_HTTP_TIMEOUT
) -> tuple[bool, list[str], str]:
    """GET {host}/api/tags only; never starts Ollama and never calls a model."""
    url = host.rstrip("/") + "/api/tags"
    request = urllib.request.Request(
        url, method="GET", headers={"Accept": "application/json"}
    )
    if opener is None:
        open_call = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        ).open
    elif callable(getattr(opener, "open", None)):
        open_call = opener.open
    elif callable(opener):
        open_call = opener
    else:
        raise TypeError(
            "ollama_opener must be a callable or an object with an open(request, timeout=...) method"
        )
    response: Any = None
    try:
        response = open_call(request, timeout=max(0.1, float(timeout)))
        raw = response.read(DOCTOR_MAX_TAGS_BYTES + 1)
    except urllib.error.HTTPError as exc:
        return False, [], _short_detail(f"Ollama returned HTTP {exc.code} at {url}")
    except urllib.error.URLError as exc:
        return False, [], _short_detail(f"Ollama unreachable at {url}: {exc.reason}")
    except (TimeoutError, OSError, ValueError) as exc:
        return False, [], _short_detail(f"Ollama check failed at {url}: {type(exc).__name__}: {exc}")
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - closing a stub must not mask checks
                pass
    if not isinstance(raw, (bytes, bytearray)):
        return False, [], "Ollama /api/tags returned a non-bytes payload"
    if len(raw) > DOCTOR_MAX_TAGS_BYTES:
        return False, [], "Ollama /api/tags response is too large"
    try:
        data = json.loads(bytes(raw).decode("utf-8"))
    except (UnicodeError, ValueError):
        return False, [], "Ollama /api/tags returned invalid JSON"
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return False, [], "Ollama /api/tags returned an unexpected payload"
    names: list[str] = []
    for item in models:
        if isinstance(item, dict):
            for key in ("name", "model"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    names.append(value.strip())
                    break
    return True, names, f"{len(names)} local model(s) reported by Ollama"


def _model_present(model: str, names: Sequence[str]) -> bool:
    target = model.strip()
    for name in names:
        if name == target:
            return True
        if ":" not in target and name == target + ":latest":
            return True
        if target.endswith(":latest") and name == target[: -len(":latest")]:
            return True
    return False


def _run_setup(
    args: argparse.Namespace,
    out: TextIO,
    secrets: Sequence[str],
    *,
    subprocess_runner: Callable[..., Any] | None,
    which: Callable[[str], str | None] | None,
) -> int:
    config = Config.for_install(
        args.root, vault_dir=args.vault_dir, read_only_vaults=args.read_only_vaults
    )
    vault_dir = config.vault_dir
    model = _validate_model(args.model)
    host = _validate_ollama_host(args.ollama_host)
    payload: dict[str, Any] = {
        "ok": False,
        "command": "setup",
        "root": str(config.db_path.parent),
        "vault": str(vault_dir),
        "read_only_vaults": [str(path) for path in config.read_only_vaults],
        "model": model,
        "ollama_host": host,
    }
    # 1. Vault: create from the packaged template only when missing or empty.
    vault_status = "invalid"
    vault_detail = ""
    vault_ok = False
    try:
        if not vault_dir.exists() and not vault_dir.is_symlink():
            Vault.init(vault_dir)
            vault_status = "created"
            vault_detail = "fresh vault copied from the packaged template"
            vault_ok = True
        elif vault_dir.is_dir() and not any(vault_dir.iterdir()):
            Vault.init(vault_dir)
            vault_status = "created"
            vault_detail = "fresh vault copied from the packaged template"
            vault_ok = True
        elif vault_dir.is_dir():
            vault_ok, vault_detail = _inspect_vault(vault_dir)
            vault_status = "existing" if vault_ok else "invalid"
        else:
            vault_detail = "vault path exists and is not a directory"
    except (VaultError, OSError) as exc:
        vault_detail = _short_detail(exc)
    payload["vault_status"] = vault_status
    payload["vault_detail"] = vault_detail
    # 2. Data root: MemoryStore creates the directory and the memory schema.
    data_ok = False
    try:
        MemoryStore(config)
        data_ok = True
        data_detail = "data directory ready (memory.sqlite3 initialised)"
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        data_detail = _short_detail(f"{type(exc).__name__}: {exc}")
    payload["data_detail"] = data_detail
    payload["memory_db"] = str(config.db_path)
    payload["budget_db"] = str(config.budget_path)
    # 3. Optional explicit model pull; setup never installs Ollama itself.
    pull: dict[str, Any] = {"requested": bool(args.pull_model), "status": "not_requested"}
    if args.pull_model:
        pull = {"requested": True, "status": "unavailable", "returncode": None, "detail": ""}
        finder = which if which is not None else shutil.which
        executable = finder("ollama")
        if not executable:
            pull["detail"] = "ollama executable not found on PATH; install Ollama first"
        else:
            runner = subprocess_runner if subprocess_runner is not None else subprocess.run
            try:
                completed = runner(
                    [executable, "pull", model],
                    capture_output=True,
                    text=True,
                    timeout=PULL_TIMEOUT,
                    check=False,
                    shell=False,
                )
            except FileNotFoundError:
                pull["detail"] = "ollama executable not found on PATH; install Ollama first"
            except subprocess.TimeoutExpired:
                pull["status"] = "failed"
                pull["detail"] = f"ollama pull timed out after {PULL_TIMEOUT:g}s"
            except OSError as exc:
                pull["status"] = "failed"
                pull["detail"] = _short_detail(f"{type(exc).__name__}: {exc}")
            else:
                returncode = getattr(completed, "returncode", None)
                parts = (
                    getattr(completed, "stderr", "") or "",
                    getattr(completed, "stdout", "") or "",
                )
                lines = [
                    line.strip()
                    for part in parts
                    if isinstance(part, str)
                    for line in part.splitlines()
                    if line.strip()
                ]
                pull["returncode"] = returncode if isinstance(returncode, int) else None
                pull["detail"] = _short_detail(lines[-1] if lines else "", 300)
                pull["status"] = "pulled" if returncode == 0 else "failed"
    payload["pull"] = pull
    ok = vault_ok and data_ok
    payload["ok"] = ok
    next_steps: list[str] = []
    if not vault_ok:
        next_steps.append(
            f"Vault not usable: {vault_detail}. Choose an empty or missing --vault-dir; setup never overwrites a non-empty vault."
        )
    if not data_ok:
        next_steps.append(
            f"Data root not usable: {data_detail}. Fix permissions or pick another --root, then rerun agape setup."
        )
    if vault_ok and data_ok:
        if pull["status"] != "pulled":
            next_steps.append(f"Start Ollama, then pull the model: ollama pull {model}")
        next_steps.append(
            f'Verify the install: agape doctor --root "{config.db_path.parent}" --vault-dir "{vault_dir}"'
            + "".join(
                f' --read-only-vault "{path}"' for path in config.read_only_vaults
            )
            + f" --model {model}"
        )
        next_steps.append(
            f'In DSH plugin config set root="{config.db_path.parent}" and vaultDir="{vault_dir}", then select the model Agape Companion.'
        )
        next_steps.append("Keep SQLite files under the data root; settings never place databases inside the vault.")
    payload["next_steps"] = next_steps
    _emit(json.dumps(payload, ensure_ascii=False), out, secrets)
    return 0 if ok else 1


def _run_doctor(
    args: argparse.Namespace,
    out: TextIO,
    secrets: Sequence[str],
    *,
    ollama_opener: Any,
    cloud_configured: bool,
) -> int:
    config = Config.for_install(
        args.root, vault_dir=args.vault_dir, read_only_vaults=args.read_only_vaults
    )
    vault_dir = config.vault_dir
    model = _validate_model(args.model)
    host = _validate_ollama_host(args.ollama_host)
    checks: list[dict[str, Any]] = []

    python_ok = sys.version_info >= MIN_PYTHON
    checks.append(
        {
            "name": "python",
            "ok": python_ok,
            "detail": (
                f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}; "
                f"requires >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}"
            ),
        }
    )

    vault_exists = vault_dir.is_dir()
    checks.append(
        {
            "name": "vault",
            "ok": vault_exists,
            "detail": (
                f"vault directory exists: {vault_dir}"
                if vault_exists
                else f"vault directory does not exist: {vault_dir}"
            ),
        }
    )
    if vault_exists:
        anchor_ok, anchor_detail = _inspect_vault(vault_dir)
    else:
        anchor_ok, anchor_detail = False, "not checked: vault directory does not exist"
    checks.append({"name": "vault_anchor", "ok": anchor_ok, "detail": anchor_detail})

    databases = _find_vault_databases(vault_dir) if vault_exists else []
    checks.append(
        {
            "name": "vault_no_databases",
            "ok": not databases,
            "optional": True,
            "detail": (
                "no SQLite database files inside the vault"
                if not databases
                else "database files inside the vault: " + ", ".join(databases)
            ),
        }
    )

    data_ok, data_detail = _data_dir_writable(config.db_path.parent)
    checks.append({"name": "data_dir", "ok": data_ok, "detail": data_detail})

    reachable, names, ollama_detail = _fetch_ollama_models(host, opener=ollama_opener)
    checks.append(
        {
            "name": "ollama",
            "ok": reachable,
            "detail": ollama_detail,
            "url": host + "/api/tags",
        }
    )
    if reachable:
        model_ok = _model_present(model, names)
        model_detail = (
            f"{model} is available"
            if model_ok
            else f"{model} not found among {len(names)} reported model(s)"
        )
    else:
        model_ok = False
        model_detail = f"not checked: Ollama unreachable at {host}"
    checks.append(
        {"name": "model", "ok": model_ok, "detail": model_detail, "requested": model}
    )

    checks.append(
        {
            "name": "cloud",
            "ok": True,
            "optional": True,
            "configured": bool(cloud_configured),
            "detail": (
                "DEEPSEEK_API_KEY is set; cloud escalation also requires all three budget caps"
                if cloud_configured
                else "DEEPSEEK_API_KEY is not set; local-only routing"
            ),
        }
    )

    external_vaults = [
        {"path": str(path), **_inspect_external_vault(path)}
        for path in config.read_only_vaults
    ]
    external_ok = all(
        item["exists"] and item["readable"] for item in external_vaults
    )
    external_detail = (
        "no external read-only vaults configured"
        if not external_vaults
        else "; ".join(f"{item['path']}: {item['detail']}" for item in external_vaults)
    )
    checks.append(
        {
            "name": "external_vaults",
            "ok": external_ok,
            "optional": True,
            "detail": external_detail,
        }
    )

    by_name = {check["name"]: check for check in checks}
    ready = all(bool(by_name[name]["ok"]) for name in REQUIRED_DOCTOR_CHECKS)
    next_steps: list[str] = []
    if not python_ok:
        next_steps.append("Use Python 3.11 or newer.")
    if not vault_exists:
        next_steps.append(
            f'agape setup --root "{config.db_path.parent}" --vault-dir "{vault_dir}"'
        )
    elif not anchor_ok:
        next_steps.append(
            f"Restore anchors/agape.md in {vault_dir} from the packaged template (a fresh --vault-dir lets setup copy it), or choose another vault."
        )
    if not data_ok:
        next_steps.append(
            f'Run agape setup --root "{config.db_path.parent}" --vault-dir "{vault_dir}" (or make the data root writable).'
        )
    if databases:
        next_steps.append("Move SQLite database files out of the vault into the data root.")
    unavailable_external = [
        item["path"]
        for item in external_vaults
        if not (item["exists"] and item["readable"])
    ]
    if unavailable_external:
        next_steps.append(
            "Optional read-only vault(s) unavailable or unreadable (recall skips them): "
            + ", ".join(unavailable_external)
        )
    if not reachable:
        next_steps.append(
            f"Install and start Ollama (https://ollama.com/download), then check {host}/api/tags responds."
        )
    if reachable and not model_ok:
        next_steps.append(f"Pull the local model: ollama pull {model}")
    if ready:
        next_steps.append(
            'Local stack ready. Start a new DSH session and select the model "Agape Companion", or run: '
            f'agape chat --root "{config.db_path.parent}" --vault-dir "{vault_dir}" --text "Hello"'
        )
    payload = {
        "ok": ready,
        "ready": ready,
        "command": "doctor",
        "root": str(config.db_path.parent),
        "vault": str(vault_dir),
        "read_only_vaults": [str(path) for path in config.read_only_vaults],
        "external_vaults": external_vaults,
        "data_dir": str(config.db_path.parent),
        "model": model,
        "ollama_host": host,
        "checks": checks,
        "next_steps": next_steps,
    }
    _emit(json.dumps(payload, ensure_ascii=False), out, secrets)
    return 0 if ready else 1


def _hit_to_json(hit: MemoryHit) -> dict[str, Any]:
    data: dict[str, Any] = {
        "kind": hit.kind,
        "source": hit.source,
        "text": hit.text,
        "score": hit.score,
    }
    if hit.turn is not None:
        data["turn"] = {
            "turn_id": hit.turn.turn_id,
            "session_id": hit.turn.session_id,
            "role": hit.turn.role,
            "created_at": hit.turn.created_at,
        }
    if hit.source_ref is not None:
        data["source_ref"] = {
            "path": hit.source_ref.path,
            "heading": hit.source_ref.heading,
            "line_start": hit.source_ref.line_start,
            "line_end": hit.source_ref.line_end,
            "sha256": hit.source_ref.sha256,
        }
    return data


def _reply_to_json(reply: CompanionReply) -> dict[str, Any]:
    return {
        "text": reply.text,
        "route": reply.route,
        "provider": reply.provider,
        "model": reply.model,
        "reason": reply.reason,
        "reservation_id": reply.reservation_id,
        "memory": [_hit_to_json(hit) for hit in reply.memory],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agape",
        description="Agape Companion local-first CLI (JSON output). Also runs as `python -m agape_companion.cli`.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_root(target: argparse.ArgumentParser) -> None:
        target.add_argument(
            "--root",
            default=str(Path.home() / ".agape-companion"),
            help="install data directory (default: ~/.agape-companion)",
        )

    def add_vault_dir(target: argparse.ArgumentParser) -> None:
        target.add_argument(
            "--vault-dir",
            default=None,
            help="optional vault directory outside the data root (default ROOT/vault)",
        )

    def add_read_only_vaults(target: argparse.ArgumentParser) -> None:
        target.add_argument(
            "--read-only-vault",
            dest="read_only_vaults",
            action="append",
            default=None,
            metavar="PATH",
            help="optional read-only external vault to index for recall (repeatable; never written)",
        )

    init = sub.add_parser("init", help="create a fresh vault at ROOT/vault (or --vault-dir)")
    add_root(init)
    init.add_argument("--template", default=None, help="optional vault template directory")
    add_vault_dir(init)
    add_read_only_vaults(init)

    setup = sub.add_parser(
        "setup", help="create or verify the vault + data layout and print JSON next steps"
    )
    add_root(setup)
    add_vault_dir(setup)
    add_read_only_vaults(setup)
    setup.add_argument(
        "--model",
        default=DEFAULT_OLLAMA_MODEL,
        help=f"local Ollama model (default {DEFAULT_OLLAMA_MODEL})",
    )
    setup.add_argument(
        "--pull-model",
        action="store_true",
        help="explicitly run `ollama pull <model>` after creating the layout",
    )
    setup.add_argument(
        "--ollama-host",
        default=DEFAULT_OLLAMA_HOST,
        help=f"Ollama host URL (default {DEFAULT_OLLAMA_HOST})",
    )

    doctor = sub.add_parser(
        "doctor", help="check Python, vault, data dir, Ollama and model; print JSON"
    )
    add_root(doctor)
    add_vault_dir(doctor)
    add_read_only_vaults(doctor)
    doctor.add_argument(
        "--model",
        default=DEFAULT_OLLAMA_MODEL,
        help=f"local Ollama model (default {DEFAULT_OLLAMA_MODEL})",
    )
    doctor.add_argument(
        "--ollama-host",
        default=DEFAULT_OLLAMA_HOST,
        help=f"Ollama host URL (default {DEFAULT_OLLAMA_HOST})",
    )

    remember = sub.add_parser("remember", help="persist one conversation turn")
    add_root(remember)
    add_vault_dir(remember)
    add_read_only_vaults(remember)
    remember.add_argument("--session", required=True)
    remember.add_argument("--role", required=True)
    remember.add_argument("--text", required=True)

    recall = sub.add_parser("recall", help="keyword-recall turns and indexed notes")
    add_root(recall)
    add_vault_dir(recall)
    add_read_only_vaults(recall)
    recall.add_argument("--query", required=True)
    recall.add_argument("--limit", type=int, default=10)
    recall.add_argument("--token-budget", type=int, default=800)

    chat = sub.add_parser("chat", help="route and answer one user message")
    add_root(chat)
    add_vault_dir(chat)
    add_read_only_vaults(chat)
    chat.add_argument(
        "--allow-external-memory-to-cloud",
        action="store_true",
        default=False,
        help="allow read-only external-vault excerpts in cloud-routed prompts (default: excluded)",
    )
    chat.add_argument("--session", default="default")
    chat.add_argument("--text", required=True)
    chat.add_argument("--estimated-cloud-cost", type=float, default=0.02)
    chat.add_argument("--actual-cost", type=float, default=None)
    chat.add_argument("--limit", type=int, default=5)
    chat.add_argument("--token-budget", type=int, default=800)
    chat.add_argument("--session-cap", type=float, default=None)
    chat.add_argument("--day-cap", type=float, default=None)
    chat.add_argument("--month-cap", type=float, default=None)
    chat.add_argument(
        "--local-timeout",
        type=float,
        default=None,
        help="local Ollama timeout in seconds (default: provider default)",
    )

    weekly = sub.add_parser(
        "weekly-review", help="run the weekly-review runbook with the local provider"
    )
    add_root(weekly)
    add_vault_dir(weekly)
    add_read_only_vaults(weekly)
    weekly.add_argument("--notes-file", required=True)
    weekly.add_argument("--today", default=None, help="optional YYYY-MM-DD plan date")
    weekly.add_argument(
        "--local-timeout",
        type=float,
        default=None,
        help="local Ollama timeout in seconds (default: provider default)",
    )
    return parser


def _budget_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    caps = (args.session_cap, args.day_cap, args.month_cap)
    if not any(cap is not None for cap in caps):
        return {}
    return {
        "session_cap": args.session_cap,
        "day_cap": args.day_cap,
        "month_cap": args.month_cap,
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    local_provider_factory: Callable[[], Any] | None = None,
    cloud_provider_factory: Callable[[str], Any] | None = None,
    env: Mapping[str, str] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    ollama_opener: Any = None,
    subprocess_runner: Callable[..., Any] | None = None,
    which: Callable[[str], str | None] | None = None,
) -> int:
    """Run one CLI command and return its exit code."""
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = build_parser()
    args = parser.parse_args(argv)
    environment = os.environ if env is None else env
    raw_key = environment.get("DEEPSEEK_API_KEY", "")
    key = raw_key.strip() if isinstance(raw_key, str) else ""
    secrets = (key,) if key else ()
    try:
        if args.command == "setup":
            return _run_setup(
                args,
                out,
                secrets,
                subprocess_runner=subprocess_runner,
                which=which,
            )
        if args.command == "doctor":
            return _run_doctor(
                args,
                out,
                secrets,
                ollama_opener=ollama_opener,
                cloud_configured=bool(key),
            )
        if args.command == "init":
            companion = Companion.init(
                args.root,
                template=args.template,
                vault_dir=args.vault_dir,
                read_only_vaults=args.read_only_vaults,
            )
            payload = {
                "ok": True,
                "root": str(companion.config.db_path.parent),
                "vault": str(companion.config.vault_dir),
                "read_only_vaults": [
                    str(path) for path in companion.config.read_only_vaults
                ],
                "memory_db": str(companion.config.db_path),
                "budget_db": str(companion.config.budget_path),
            }
            _emit(json.dumps(payload, ensure_ascii=False), out, secrets)
            return 0
        if args.command == "remember":
            companion = Companion.open(
                args.root,
                vault_dir=args.vault_dir,
                read_only_vaults=args.read_only_vaults,
            )
            turn = companion.remember(args.session, args.role, args.text)
            _emit(
                json.dumps(
                    {
                        "turn_id": turn.turn_id,
                        "session_id": turn.session_id,
                        "role": turn.role,
                        "content": turn.content,
                        "created_at": turn.created_at,
                    },
                    ensure_ascii=False,
                ),
                out,
                secrets,
            )
            return 0
        if args.command == "recall":
            companion = Companion.open(
                args.root,
                vault_dir=args.vault_dir,
                read_only_vaults=args.read_only_vaults,
            )
            hits = companion.recall(
                args.query, limit=args.limit, token_budget=args.token_budget
            )
            _emit(
                json.dumps({"hits": [_hit_to_json(hit) for hit in hits]}, ensure_ascii=False),
                out,
                secrets,
            )
            return 0
        if args.command == "chat":
            budget_kwargs = _budget_kwargs(args)
            local_provider = (
                _LazyProvider(local_provider_factory)
                if local_provider_factory is not None
                else None
            )
            cloud_provider = None
            if budget_kwargs and key:
                if cloud_provider_factory is not None:
                    cloud_provider = cloud_provider_factory(key)
                else:
                    cloud_provider = DeepSeekProvider(api_key=key)
            companion = Companion.open(
                args.root,
                vault_dir=args.vault_dir,
                read_only_vaults=args.read_only_vaults,
                allow_external_memory_to_cloud=args.allow_external_memory_to_cloud,
                local_provider=local_provider,
                local_timeout=args.local_timeout,
                cloud_provider=cloud_provider,
                **budget_kwargs,
            )
            reply = companion.respond(
                args.text,
                session_id=args.session,
                estimated_cloud_cost=args.estimated_cloud_cost,
                actual_cost=args.actual_cost,
                limit=args.limit,
                token_budget=args.token_budget,
            )
            _emit(json.dumps(_reply_to_json(reply), ensure_ascii=False), out, secrets)
            return 0
        if args.command == "weekly-review":
            local_provider = (
                _LazyProvider(local_provider_factory)
                if local_provider_factory is not None
                else None
            )
            companion = Companion.open(
                args.root,
                vault_dir=args.vault_dir,
                read_only_vaults=args.read_only_vaults,
                local_provider=local_provider,
                local_timeout=args.local_timeout,
            )
            notes = Path(args.notes_file).read_text(encoding="utf-8")
            result = companion.run_weekly_review(notes, today=args.today)
            _emit(
                json.dumps(
                    {
                        "runbook": result.runbook,
                        "path": str(companion.vault.root / result.path),
                        "relative_path": result.path,
                        "text": result.text,
                        "provider": result.provider,
                        "model": result.model,
                        "route": result.route,
                    },
                    ensure_ascii=False,
                ),
                out,
                secrets,
            )
            return 0
    except (
        VaultError,
        CompanionError,
        ProviderError,
        RunbookError,
        BudgetError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:
        _emit(f"error: {exc}", err, secrets)
        return 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
