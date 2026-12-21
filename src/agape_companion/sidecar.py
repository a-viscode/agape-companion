"""JSON-lines stdio sidecar for Agape Companion.

One JSON request object per line on stdin produces exactly one JSON response
object per line on stdout. Requests are handled sequentially on one connection
with a single :class:`Companion` reused across requests; state (turns, budget)
persists in SQLite. Blank lines are ignored and EOF exits with code 0.

Request:  {"id": <str|int>, "method": <str>, "params": {...}}
Success:  {"id": <same>, "ok": true, "result": ...}
Failure:  {"id": <same or null>, "ok": false, "error": {"code": "...", "message": "..."}}

Input is read as bounded UTF-8 lines (at most ``MAX_LINE_BYTES`` bytes). JSON
output is ASCII-escaped, which is valid UTF-8, so protocol bytes never depend on
the console code page. Nothing except protocol JSON is written to stdout: stray
prints from libraries are redirected to stderr while serving, and errors are
redacted (``DEEPSEEK_API_KEY`` and bearer tokens) and control-character escaped.

Security / fail-closed wiring:
* The local provider is constructed lazily on the first local model call, so
  ``ping``/``remember``/``recall``/``spend`` never touch Ollama.
* The cloud provider is configured only when ``DEEPSEEK_API_KEY`` is non-empty
  AND all three caps (``--session-cap``, ``--day-cap``, ``--month-cap``) are
  supplied. Partial caps are a startup error (exit code 2).
* The API key is sent only to the cloud provider; it is never logged or echoed.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import os
import re
import sys
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .budget import BudgetError, _as_float
from .core import Companion, CompanionError
from .memory import MemoryHit
from .models import RunbookResult, SourceRef, Turn
from .providers import DeepSeekProvider, LocalOllamaProvider, ProviderError
from .runbooks import RunbookError
from .vault import VaultError

NAME = "agape-companion"
MAX_LINE_BYTES = 1024 * 1024
MAX_ERROR_CHARS = 500
DEFAULT_LOCAL_HOST = "http://localhost:11434"
DEFAULT_LOCAL_MODEL = "gemma4:e4b"
DEFAULT_CLOUD_MODEL = "deepseek-chat"
DEFAULT_CURRENCY = "CNY"

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[^\s,;\"']+")
_OVERSIZED = object()
_INVALID_UTF8 = object()


class SidecarError(Exception):
    """An error with a stable protocol ``code`` and a safe message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Sanitising and error mapping
# ---------------------------------------------------------------------------


def _sanitize(text: Any, secrets: Sequence[str] = ()) -> str:
    """Redact secrets and bearer tokens and escape control characters."""
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(secret, "[redacted]")
    out = _BEARER_RE.sub("Bearer [redacted]", out)
    chars: list[str] = []
    for char in out:
        if unicodedata.category(char) == "Cc":
            chars.append(f"\\u{ord(char):04x}")
        else:
            chars.append(char)
    out = "".join(chars)
    if len(out) > MAX_ERROR_CHARS:
        out = out[: MAX_ERROR_CHARS - 3] + "..."
    return out


def _classify(exc: BaseException, secrets: Sequence[str]) -> tuple[str, str]:
    """Map an exception to a stable protocol error code and safe message."""
    if isinstance(exc, SidecarError):
        return exc.code, _sanitize(exc.message, secrets)
    if isinstance(exc, ProviderError):
        return "provider_error", _sanitize(str(exc), secrets)
    if isinstance(exc, BudgetError):
        return "budget_error", _sanitize(str(exc), secrets)
    if isinstance(exc, CompanionError):
        text = str(exc)
        lowered = text.lower()
        if "provider" in lowered or "cloud route" in lowered:
            code = "provider_error"
        elif "budget" in lowered:
            code = "budget_error"
        else:
            code = "companion_error"
        return code, _sanitize(text, secrets)
    if isinstance(exc, RunbookError):
        return "runbook_error", _sanitize(str(exc), secrets)
    if isinstance(exc, VaultError):
        return "vault_error", _sanitize(str(exc), secrets)
    if isinstance(exc, (ValueError, TypeError)):
        return "invalid_params", _sanitize(str(exc), secrets)
    if isinstance(exc, OSError):
        return "io_error", _sanitize(f"{type(exc).__name__}: {exc}", secrets)
    # Unknown failures: never repeat an arbitrary message that may carry data.
    return "internal_error", f"internal error ({type(exc).__name__})"


def _error(request_id: Any, code: str, message: str) -> dict[str, Any]:
    return {"id": request_id, "ok": False, "error": {"code": code, "message": message}}


def _ok(request_id: Any, result: Any) -> dict[str, Any]:
    return {"id": request_id, "ok": True, "result": result}


# ---------------------------------------------------------------------------
# Serialisation helpers (plain JSON-compatible dicts)
# ---------------------------------------------------------------------------


def _turn_to_json(turn: Turn) -> dict[str, Any]:
    return {
        "turn_id": turn.turn_id,
        "session_id": turn.session_id,
        "role": turn.role,
        "content": turn.content,
        "created_at": turn.created_at,
    }


def _source_ref_to_json(ref: SourceRef) -> dict[str, Any]:
    return {
        "path": ref.path,
        "heading": ref.heading,
        "line_start": ref.line_start,
        "line_end": ref.line_end,
        "sha256": ref.sha256,
    }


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
        data["source_ref"] = _source_ref_to_json(hit.source_ref)
    return data


def _reply_to_json(reply: Any, currency: str = DEFAULT_CURRENCY) -> dict[str, Any]:
    return {
        "text": reply.text,
        "route": reply.route,
        "provider": reply.provider,
        "model": reply.model,
        "reason": reply.reason,
        "reservation_id": reply.reservation_id,
        "memory": [_hit_to_json(hit) for hit in reply.memory],
        "cost": float(reply.cost),
        "currency": currency,
    }


def _runbook_to_json(result: RunbookResult) -> dict[str, Any]:
    return {
        "runbook": result.runbook,
        "path": result.path,
        "text": result.text,
        "provider": result.provider,
        "model": result.model,
        "route": result.route,
    }


# ---------------------------------------------------------------------------
# Parameter validation helpers
# ---------------------------------------------------------------------------


def _invalid_params(message: str) -> SidecarError:
    return SidecarError("invalid_params", message)


def _require_str(params: Mapping[str, Any], name: str) -> str:
    if name not in params:
        raise _invalid_params(f"missing required parameter: {name}")
    value = params[name]
    if not isinstance(value, str) or not value.strip():
        raise _invalid_params(f"parameter '{name}' must be a non-empty string")
    return value


def _optional_str(params: Mapping[str, Any], name: str, default: str | None) -> str | None:
    value = params.get(name)
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise _invalid_params(f"parameter '{name}' must be a non-empty string")
    return value


def _optional_int(params: Mapping[str, Any], name: str, default: int) -> int:
    value = params.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _invalid_params(f"parameter '{name}' must be a non-negative integer")
    return value


def _optional_number(
    params: Mapping[str, Any], name: str, default: float | None, *, positive: bool = False
) -> float | None:
    if name not in params:
        return default
    value = params[name]
    if value is None and default is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid_params(
            f"parameter '{name}' must be a finite {'positive' if positive else 'non-negative'} number"
        )
    number = float(value)
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise _invalid_params(
            f"parameter '{name}' must be a finite {'positive' if positive else 'non-negative'} number"
        )
    return number


# ---------------------------------------------------------------------------
# Sidecar request handler
# ---------------------------------------------------------------------------


class Sidecar:
    """Stateful JSON-lines request handler over one ``Companion`` instance."""

    def __init__(self, companion: Any, *, secrets: Sequence[str] = ()) -> None:
        self.companion = companion
        self._secrets = tuple(secret for secret in secrets if secret)
        self._methods: dict[str, Callable[[dict[str, Any]], Any]] = {
            "ping": self._ping,
            "remember": self._remember,
            "recall": self._recall,
            "chat": self._chat,
            "weekly_review": self._weekly_review,
            "spend": self._spend,
        }

    # -- envelope -----------------------------------------------------------

    def handle_line(self, line: str | bytes) -> dict[str, Any]:
        """Decode one JSON line (without any framing newline) and handle it."""
        if isinstance(line, (bytes, bytearray)):
            try:
                text = bytes(line).decode("utf-8")
            except UnicodeDecodeError:
                return _error(None, "invalid_json", "request line is not valid UTF-8")
        else:
            text = str(line)
        if len(text.encode("utf-8", errors="replace")) > MAX_LINE_BYTES:
            return _error(
                None, "request_too_large", f"request line exceeds {MAX_LINE_BYTES} bytes"
            )
        try:
            payload = json.loads(text, parse_constant=_reject_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return _error(None, "invalid_json", _sanitize(f"invalid JSON: {exc}", self._secrets))
        return self.handle(payload)

    def handle(self, request: Any) -> dict[str, Any]:
        """Handle one decoded JSON value and return the response object."""
        if not isinstance(request, dict):
            return _error(None, "invalid_request", "request must be a JSON object")
        if "id" not in request:
            return _error(None, "invalid_request", "request id is required")
        request_id = request["id"]
        if isinstance(request_id, bool) or not isinstance(request_id, (str, int)):
            return _error(None, "invalid_request", "request id must be a string or an integer")
        method = request.get("method")
        if not isinstance(method, str):
            return _error(request_id, "invalid_request", "method must be a string")
        params = request.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _error(request_id, "invalid_params", "params must be a JSON object")
        handler = self._methods.get(method)
        if handler is None:
            return _error(
                request_id, "method_not_found", _sanitize(f"unknown method: {method}", self._secrets)
            )
        try:
            result = handler(params)
        except Exception as exc:  # noqa: BLE001 - every failure becomes a protocol error
            code, message = _classify(exc, self._secrets)
            return _error(request_id, code, message)
        return _ok(request_id, result)

    # -- methods ------------------------------------------------------------

    def _ping(self, params: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {"ok": True, "name": NAME, "version": __version__}
        config = getattr(self.companion, "config", None)
        vault_dir = getattr(config, "vault_dir", None)
        if vault_dir is not None:
            result["vault"] = str(Path(vault_dir))
        db_path = getattr(config, "db_path", None)
        if db_path is not None:
            result["root"] = str(Path(db_path).parent)
        elif vault_dir is not None:
            result["root"] = str(Path(vault_dir).parent)
        read_only_vaults = getattr(config, "read_only_vaults", ()) if config is not None else ()
        try:
            result["read_only_vaults"] = len(read_only_vaults)
        except TypeError:
            result["read_only_vaults"] = 0
        result["allow_external_memory_to_cloud"] = bool(
            getattr(config, "allow_external_memory_to_cloud", False)
            if config is not None
            else False
        )
        return result

    def _remember(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = _require_str(params, "session_id")
        role = _require_str(params, "role")
        content = _require_str(params, "content")
        turn = self.companion.remember(session_id, role, content)
        return _turn_to_json(turn)

    def _recall(self, params: dict[str, Any]) -> dict[str, Any]:
        query = _require_str(params, "query")
        limit = _optional_int(params, "limit", 10)
        token_budget = _optional_int(params, "token_budget", 800)
        hits = self.companion.recall(query, limit=limit, token_budget=token_budget)
        return {"hits": [_hit_to_json(hit) for hit in hits]}

    def _chat(self, params: dict[str, Any]) -> dict[str, Any]:
        text = _require_str(params, "text")
        session_id = _optional_str(params, "session_id", "default")
        estimated_cloud_cost = _optional_number(
            params, "estimated_cloud_cost", 0.02, positive=True
        )
        actual_cost = _optional_number(params, "actual_cost", None)
        limit = _optional_int(params, "limit", 5)
        token_budget = _optional_int(params, "token_budget", 800)
        reply = self.companion.respond(
            text,
            session_id=session_id,
            estimated_cloud_cost=estimated_cloud_cost,
            actual_cost=actual_cost,
            limit=limit,
            token_budget=token_budget,
        )
        currency = (
            getattr(getattr(self.companion, "budget", None), "currency", None)
            or DEFAULT_CURRENCY
        )
        return _reply_to_json(reply, currency)

    def _weekly_review(self, params: dict[str, Any]) -> dict[str, Any]:
        notes = _require_str(params, "notes")
        today = _optional_str(params, "today", None)
        session_id = _optional_str(params, "session_id", "default")
        result = self.companion.run_weekly_review(notes, session_id=session_id, today=today)
        return _runbook_to_json(result)

    def _spend(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = params.get("session_id")
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
            raise _invalid_params("parameter 'session_id' must be a non-empty string or null")
        budget = getattr(self.companion, "budget", None)
        cloud_ready = getattr(self.companion, "cloud_provider", None) is not None
        if budget is None:
            return {
                "session": None,
                "day": None,
                "month": None,
                "currency": None,
                "configured": False,
                "session_cap": None,
                "day_cap": None,
                "month_cap": None,
                "cloud_ready": cloud_ready,
            }
        totals = budget.spend(session_id=session_id)
        return {
            "session": totals.session,
            "day": totals.day,
            "month": totals.month,
            "currency": getattr(budget, "currency", None),
            "configured": True,
            "session_cap": _as_float(getattr(budget, "session_cap", None)),
            "day_cap": _as_float(getattr(budget, "day_cap", None)),
            "month_cap": _as_float(getattr(budget, "month_cap", None)),
            "cloud_ready": cloud_ready,
        }

    # -- serving ------------------------------------------------------------

    @staticmethod
    def _emit(out: TextIO, response: dict[str, Any]) -> None:
        payload = json.dumps(response, ensure_ascii=True, separators=(",", ":"))
        out.write(payload + "\n")
        out.flush()

    def serve(self, stream: Any, out: TextIO) -> int:
        """Serve requests from ``stream`` (text or binary) until EOF; return 0."""
        # Stray library prints must never corrupt the protocol stream.
        with contextlib.redirect_stdout(sys.stderr):
            while True:
                raw = _read_bounded_line(stream, MAX_LINE_BYTES)
                if raw is None:
                    return 0
                if raw is _OVERSIZED:
                    self._emit(
                        out,
                        _error(
                            None,
                            "request_too_large",
                            f"request line exceeds {MAX_LINE_BYTES} bytes",
                        ),
                    )
                    continue
                if raw is _INVALID_UTF8:
                    self._emit(out, _error(None, "invalid_json", "request line is not valid UTF-8"))
                    continue
                if raw.strip() == "":
                    continue
                self._emit(out, self.handle_line(raw))


def _reject_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _read_bounded_line(stream: Any, limit: int) -> Any:
    """Read one bounded line; drain oversized lines without buffering them.

    Returns the decoded line (str), ``None`` on EOF, or a sentinel for an
    oversized line / invalid UTF-8 input.
    """
    chunk = stream.readline(limit + 1)
    if chunk == "" or chunk == b"":
        return None
    is_bytes = isinstance(chunk, (bytes, bytearray))
    newline: Any = b"\n" if is_bytes else "\n"
    if len(chunk) > limit:
        # Discard the rest of this line in bounded chunks so the next request
        # starts at a clean line boundary.
        while not chunk.endswith(newline):
            more = stream.readline(limit + 1)
            if more == "" or more == b"":
                break
            chunk = more
        return _OVERSIZED
    if is_bytes:
        try:
            text = bytes(chunk).decode("utf-8")
        except UnicodeDecodeError:
            return _INVALID_UTF8
    else:
        text = chunk
    if len(text.encode("utf-8", errors="replace")) > limit:
        return _OVERSIZED
    return text


def handle_request(companion: Any, request: Any, *, secrets: Sequence[str] = ()) -> dict[str, Any]:
    """Handle one decoded request object against ``companion`` (never raises)."""
    return Sidecar(companion, secrets=secrets).handle(request)


def serve(stream: Any, out: TextIO, companion: Any, *, secrets: Sequence[str] = ()) -> int:
    """Serve JSON-lines requests from ``stream`` to ``out`` until EOF; return 0."""
    return Sidecar(companion, secrets=secrets).serve(stream, out)


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


class _LazyProvider:
    """Delay a provider factory until the first actual provider call."""

    def __init__(
        self,
        factory: Callable[[], Any],
        *,
        model: str | None = None,
        provider: str | None = None,
    ) -> None:
        self._factory = factory
        self._delegate: Any = None
        self.model = model
        self.provider = provider

    def chat(self, messages: Any, timeout: float | None = None) -> Any:
        if self._delegate is None:
            self._delegate = self._factory()
        return self._delegate.chat(messages, timeout=timeout)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agape_companion.sidecar",
        description=(
            "Agape Companion JSON-lines stdio sidecar. Reads one JSON request per "
            "line on stdin and writes one JSON response per line on stdout."
        ),
    )
    parser.add_argument("--root", required=True, help="install data directory")
    parser.add_argument(
        "--vault-dir",
        default=None,
        help="optional vault directory outside --root (default ROOT/vault)",
    )
    parser.add_argument(
        "--read-only-vault",
        dest="read_only_vaults",
        action="append",
        default=None,
        metavar="PATH",
        help="optional read-only external vault to index for recall (repeatable; never written)",
    )
    parser.add_argument(
        "--allow-external-memory-to-cloud",
        action="store_true",
        default=False,
        help="allow read-only external-vault excerpts in cloud-routed prompts (default: excluded)",
    )
    parser.add_argument(
        "--local-timeout",
        type=float,
        default=None,
        help="local Ollama request timeout in seconds (default: provider default)",
    )
    parser.add_argument(
        "--host", default=DEFAULT_LOCAL_HOST, help=f"local Ollama host (default {DEFAULT_LOCAL_HOST})"
    )
    parser.add_argument(
        "--model", default=DEFAULT_LOCAL_MODEL, help=f"local Ollama model (default {DEFAULT_LOCAL_MODEL})"
    )
    parser.add_argument(
        "--cloud-model", default=DEFAULT_CLOUD_MODEL, help=f"DeepSeek model (default {DEFAULT_CLOUD_MODEL})"
    )
    parser.add_argument("--base-url", default=None, help="optional DeepSeek API base URL")
    parser.add_argument("--session-cap", type=float, default=None, help="session cloud cap (requires all three caps)")
    parser.add_argument("--day-cap", type=float, default=None, help="day cloud cap (requires all three caps)")
    parser.add_argument("--month-cap", type=float, default=None, help="month cloud cap (requires all three caps)")
    parser.add_argument(
        "--currency", default=DEFAULT_CURRENCY, help=f"budget currency label (default {DEFAULT_CURRENCY})"
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="create a fresh install at --root before serving (refuses a non-empty vault)",
    )
    return parser


def _write_err(err: TextIO, message: str, secrets: Sequence[str]) -> None:
    err.write(_sanitize(message, secrets) + "\n")
    err.flush()


def _call_companion_factory(factory: Callable[..., Any], args: argparse.Namespace) -> Any:
    """Call a factory with the parsed args when it accepts a positional arg."""
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return factory()
    positional = [
        parameter
        for parameter in parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters.values()
    )
    if positional or has_varargs:
        return factory(args)
    return factory()


def _build_companion(
    args: argparse.Namespace,
    *,
    key: str,
    local_provider_factory: Callable[[], Any] | None,
    cloud_provider_factory: Callable[[str], Any] | None,
) -> Any:
    caps = (args.session_cap, args.day_cap, args.month_cap)
    has_budget = all(cap is not None for cap in caps)
    model = args.model.strip()
    host = (args.host or DEFAULT_LOCAL_HOST).strip()
    if local_provider_factory is not None:
        local_provider = _LazyProvider(local_provider_factory, model=model, provider="ollama")
    else:
        local_timeout = args.local_timeout

        def make_local() -> LocalOllamaProvider:
            if local_timeout is None:
                return LocalOllamaProvider(host=host, model=model)
            return LocalOllamaProvider(host=host, model=model, timeout=local_timeout)

        local_provider = _LazyProvider(
            make_local, model=model, provider="ollama"
        )
    cloud_provider = None
    if has_budget and key:
        if cloud_provider_factory is not None:
            cloud_provider = cloud_provider_factory(key)
        else:
            cloud_kwargs: dict[str, Any] = {"api_key": key, "model": args.cloud_model.strip()}
            if args.base_url is not None:
                cloud_kwargs["base_url"] = args.base_url.strip()
            cloud_provider = DeepSeekProvider(**cloud_kwargs)
    kwargs: dict[str, Any] = {
        "local_provider": local_provider,
        "cloud_provider": cloud_provider,
    }
    if has_budget:
        kwargs.update(
            session_cap=args.session_cap,
            day_cap=args.day_cap,
            month_cap=args.month_cap,
            currency=args.currency,
        )
    factory = Companion.init if args.init else Companion.open
    return factory(
        args.root,
        vault_dir=args.vault_dir,
        read_only_vaults=args.read_only_vaults,
        allow_external_memory_to_cloud=args.allow_external_memory_to_cloud,
        **kwargs,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    companion_factory: Callable[..., Any] | None = None,
    env: Mapping[str, str] | None = None,
    stdin: Any = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    local_provider_factory: Callable[[], Any] | None = None,
    cloud_provider_factory: Callable[[str], Any] | None = None,
) -> int:
    """Run the stdio sidecar; return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if stdin is None:
        stream: Any = getattr(sys.stdin, "buffer", None) or sys.stdin
    else:
        stream = stdin
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr

    environment = os.environ if env is None else env
    raw_key = environment.get("DEEPSEEK_API_KEY", "")
    if not isinstance(raw_key, str):
        raw_key = ""
    key = raw_key.strip()
    secrets = tuple(dict.fromkeys(secret for secret in (key, raw_key) if secret))

    # Validate options before opening anything.
    caps = (args.session_cap, args.day_cap, args.month_cap)
    supplied = [cap is not None for cap in caps]
    if any(supplied) and not all(supplied):
        _write_err(
            err,
            "error: --session-cap, --day-cap and --month-cap must be supplied together",
            secrets,
        )
        return 2
    try:
        if not args.host.strip().lower().startswith(("http://", "https://")):
            raise ValueError("--host must be an http:// or https:// URL")
        if args.base_url is not None and not args.base_url.strip().lower().startswith(
            ("http://", "https://")
        ):
            raise ValueError("--base-url must be an http:// or https:// URL")
        if not args.model.strip():
            raise ValueError("--model must be a non-empty string")
        if not args.cloud_model.strip():
            raise ValueError("--cloud-model must be a non-empty string")
        if args.local_timeout is not None and (
            not math.isfinite(args.local_timeout) or args.local_timeout <= 0
        ):
            raise ValueError("--local-timeout must be a positive finite number of seconds")
    except ValueError as exc:
        _write_err(err, f"error: {_sanitize(str(exc), secrets)}", secrets)
        return 2

    try:
        if companion_factory is not None:
            companion = _call_companion_factory(companion_factory, args)
        else:
            companion = _build_companion(
                args,
                key=key,
                local_provider_factory=local_provider_factory,
                cloud_provider_factory=cloud_provider_factory,
            )
    except Exception as exc:  # noqa: BLE001 - startup failures become a clean exit
        code, message = _classify(exc, secrets)
        _write_err(err, f"error[{code}]: {message}", secrets)
        return 2

    try:
        return Sidecar(companion, secrets=secrets).serve(stream, out)
    except OSError as exc:
        _write_err(err, f"error: {_sanitize(f'{type(exc).__name__}: {exc}', secrets)}", secrets)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
