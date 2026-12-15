"""Local Reflex provider: Ollama ``POST /api/chat`` over stdlib urllib.

No GPU/VRAM management, no model loading or eviction, no streaming and no
network destination other than ``host``. The default opener bypasses
environment HTTP proxies so localhost traffic stays on the machine.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

from .base import (
    ProviderError,
    ProviderResult,
    http_error_detail,
    normalize_messages,
    read_json_response,
    redact,
    safe_url,
    validate_timeout,
)

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e4b"
# Cold-load of gemma4:e4b measured ~273 s; keep headroom for slower machines.
DEFAULT_TIMEOUT = 420.0


def _direct_open() -> Any:
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class LocalOllamaProvider:
    """Local Reflex chat on a user-managed Ollama server (zero API cost)."""

    provider = "ollama"

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        opener: Any = None,
    ) -> None:
        if not isinstance(host, str) or not host.strip().lower().startswith(("http://", "https://")):
            raise ValueError("host must be an http:// or https:// URL")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self.host = host.strip().rstrip("/")
        self.model = model.strip()
        self.timeout = validate_timeout(timeout, DEFAULT_TIMEOUT)
        self.url = self.host + "/api/chat"
        if opener is None:
            self._open = _direct_open()
        elif callable(getattr(opener, "open", None)):
            self._open = opener.open
        elif callable(opener):
            self._open = opener
        else:
            raise TypeError("opener must be a callable or an object with an open(request, timeout=...) method")

    def __repr__(self) -> str:
        return f"LocalOllamaProvider(host={self.host!r}, model={self.model!r}, timeout={self.timeout!r})"

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        timeout: float | None = None,
    ) -> ProviderResult:
        payload_messages = normalize_messages(messages)
        effective_timeout = validate_timeout(timeout, self.timeout)
        body = json.dumps(
            {"model": self.model, "messages": payload_messages, "stream": False}
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        shown = safe_url(self.url)
        try:
            response = self._open(request, timeout=effective_timeout)
        except urllib.error.HTTPError as exc:
            detail = http_error_detail(exc)
            message = f"Ollama request to {shown} failed: HTTP {exc.code}"
            if detail:
                message += f": {detail}"
            raise ProviderError(message, provider=self.provider) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderError(
                    f"Ollama request to {shown} timed out after {effective_timeout:g}s",
                    provider=self.provider,
                ) from None
            raise ProviderError(
                f"Ollama is not reachable at {shown}: {redact(str(exc.reason))}",
                provider=self.provider,
            ) from None
        except TimeoutError:
            raise ProviderError(
                f"Ollama request to {shown} timed out after {effective_timeout:g}s",
                provider=self.provider,
            ) from None
        except http.client.HTTPException as exc:
            raise ProviderError(
                f"Ollama returned an invalid HTTP response from {shown}: {exc.__class__.__name__}",
                provider=self.provider,
            ) from None
        except OSError as exc:
            raise ProviderError(
                f"Ollama connection error at {shown}: {redact(str(exc))}",
                provider=self.provider,
            ) from None

        data = read_json_response(response, label="Ollama", url=self.url)
        if not isinstance(data, dict):
            raise ProviderError(
                "Ollama returned a malformed response: expected a JSON object",
                provider=self.provider,
            )
        message_obj = data.get("message")
        content = message_obj.get("content") if isinstance(message_obj, dict) else None
        if not isinstance(content, str):
            raise ProviderError(
                "Ollama returned a malformed response: missing message.content",
                provider=self.provider,
            )
        usage = None
        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        if _is_count(prompt_tokens) and _is_count(completion_tokens):
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        returned_model = data.get("model")
        model = returned_model if isinstance(returned_model, str) and returned_model.strip() else self.model
        return ProviderResult(text=content, provider=self.provider, model=model, usage=usage)
