"""Provider contract and transport helpers shared by local and cloud backends.

A provider exposes one method::

    chat(messages, timeout=None) -> ProviderResult

``messages`` is a non-empty sequence of ``{"role": ..., "content": ...}``
mappings. ``timeout`` is an optional per-call override in seconds. Provider
failures raise :class:`ProviderError` with a safe, human-readable message; API
keys and Authorization headers are never included (nor echoed from upstream
error bodies).
"""

from __future__ import annotations

import http.client
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit, urlunsplit

MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_ERROR_DETAIL_CHARS = 300
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[^\s,;\"']+")


@dataclass(frozen=True, slots=True)
class ProviderResult:
    """One completed (non-streamed) model reply."""

    text: str
    provider: str
    model: str
    usage: dict[str, Any] | None = None


class ProviderError(RuntimeError):
    """A provider failure with a safe, human-readable message."""

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider


@runtime_checkable
class Provider(Protocol):
    """Structural contract implemented by local and cloud providers."""

    provider: str
    model: str

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        timeout: float | None = None,
    ) -> ProviderResult: ...


def normalize_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Validate a messages sequence and return clean ``role``/``content`` dicts."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or len(messages) == 0:
        raise ValueError("messages must be a non-empty list of {'role': ..., 'content': ...} mappings")
    out: list[dict[str, str]] = []
    for index, item in enumerate(messages):
        if not isinstance(item, Mapping):
            raise ValueError(f"messages[{index}] must be a mapping with 'role' and 'content'")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"messages[{index}].role must be a non-empty string")
        if not isinstance(content, str):
            raise ValueError(f"messages[{index}].content must be a string")
        out.append({"role": role.strip().lower(), "content": content})
    return out


def validate_timeout(timeout: float | None, default: float) -> float:
    """Return a positive timeout in seconds (``None`` selects ``default``)."""
    value: Any = default if timeout is None else timeout
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout must be a positive number of seconds")
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")) or value <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    return value


def safe_url(url: str) -> str:
    """Drop userinfo, query and fragment so a URL is safe to show in errors."""
    parts = urlsplit(url)
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def redact(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove secrets and bearer tokens, collapse whitespace, truncate."""
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(secret, "[redacted]")
    out = _BEARER_RE.sub("Bearer [redacted]", out)
    out = " ".join(out.split())
    if len(out) > MAX_ERROR_DETAIL_CHARS:
        out = out[:MAX_ERROR_DETAIL_CHARS].rstrip() + "..."
    return out


def http_error_detail(exc: Any, secrets: Sequence[str] = ()) -> str:
    """Extract a short, redacted error message from an HTTPError body."""
    raw: bytes = b""
    try:
        raw = exc.read(MAX_ERROR_DETAIL_CHARS * 4) or b""
    except Exception:
        raw = b""
    finally:
        close = getattr(exc, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
    text = ""
    if raw:
        decoded = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        try:
            payload = json.loads(decoded)
        except (json.JSONDecodeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, str):
                text = err
            elif isinstance(err, dict) and isinstance(err.get("message"), str):
                text = err["message"]
            elif isinstance(payload.get("message"), str):
                text = payload["message"]
        if not text:
            text = decoded
    return redact(text, secrets)


def read_json_response(response: Any, *, label: str, url: str) -> Any:
    """Read (bounded), status-check, close and JSON-decode a provider response."""
    provider_id = label.lower()
    try:
        try:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        except (OSError, http.client.HTTPException) as exc:
            raise ProviderError(
                f"{label} response from {safe_url(url)} could not be read: {exc.__class__.__name__}",
                provider=provider_id,
            ) from None
        if raw is None:
            raw = b""
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ProviderError(
                f"{label} response from {safe_url(url)} exceeded the size limit",
                provider=provider_id,
            )
        status = getattr(response, "status", None)
        if status is None:
            getcode = getattr(response, "getcode", None)
            if callable(getcode):
                status = getcode()
        if status is not None and int(status) != 200:
            raise ProviderError(
                f"{label} request to {safe_url(url)} failed: HTTP {int(status)}",
                provider=provider_id,
            )
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ProviderError(
            f"{label} returned a malformed response from {safe_url(url)} (not valid JSON)",
            provider=provider_id,
        ) from None
