"""Cloud DeepSeek provider using the user's own API key (stdlib urllib).

This module performs the HTTP call only; it does not enforce budget caps.
The Thalamus/budget layer must approve and reserve before calling it.

The API key is kept in a private attribute, is sent only in the Authorization
header, never appears in ``repr`` and is redacted from every error message.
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

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_TIMEOUT = 120.0
_MISSING_KEY_MESSAGE = (
    "DeepSeek API key is missing: configure the user's own DeepSeek API key; no request was made"
)


class DeepSeekProvider:
    """DeepSeek chat-completions client for deep reasoning / tool work."""

    provider = "deepseek"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        opener: Any = None,
    ) -> None:
        key = api_key.strip() if isinstance(api_key, str) else ""
        if not key:
            raise ProviderError(_MISSING_KEY_MESSAGE, provider=self.provider)
        if not isinstance(base_url, str) or not base_url.strip().lower().startswith(("http://", "https://")):
            raise ValueError("base_url must be an http:// or https:// URL")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self._api_key = key
        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.url = self.base_url + "/chat/completions"
        self.timeout = validate_timeout(timeout, DEFAULT_TIMEOUT)
        if opener is None:
            self._open = urllib.request.urlopen
        elif callable(getattr(opener, "open", None)):
            self._open = opener.open
        elif callable(opener):
            self._open = opener
        else:
            raise TypeError("opener must be a callable or an object with an open(request, timeout=...) method")

    def __repr__(self) -> str:
        # Deliberately excludes the API key.
        return (
            f"DeepSeekProvider(model={self.model!r}, base_url={self.base_url!r}, "
            f"timeout={self.timeout!r})"
        )

    def _require_key(self) -> str:
        key = self._api_key.strip() if isinstance(self._api_key, str) else ""
        if not key:
            raise ProviderError(_MISSING_KEY_MESSAGE, provider=self.provider)
        return key

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        timeout: float | None = None,
    ) -> ProviderResult:
        key = self._require_key()
        payload_messages = normalize_messages(messages)
        effective_timeout = validate_timeout(timeout, self.timeout)
        body = json.dumps(
            {"model": self.model, "messages": payload_messages, "stream": False}
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        shown = safe_url(self.url)
        try:
            response = self._open(request, timeout=effective_timeout)
        except urllib.error.HTTPError as exc:
            detail = http_error_detail(exc, secrets=(key,))
            message = f"DeepSeek request to {shown} failed: HTTP {exc.code}"
            if detail:
                message += f": {detail}"
            if exc.code in (401, 403):
                message += " (authentication failed: check the DeepSeek API key)"
            raise ProviderError(message, provider=self.provider) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderError(
                    f"DeepSeek request to {shown} timed out after {effective_timeout:g}s",
                    provider=self.provider,
                ) from None
            reason = redact(str(exc.reason), (key,))
            raise ProviderError(
                f"DeepSeek is not reachable at {shown}: {reason}",
                provider=self.provider,
            ) from None
        except TimeoutError:
            raise ProviderError(
                f"DeepSeek request to {shown} timed out after {effective_timeout:g}s",
                provider=self.provider,
            ) from None
        except http.client.HTTPException as exc:
            raise ProviderError(
                f"DeepSeek returned an invalid HTTP response from {shown}: {exc.__class__.__name__}",
                provider=self.provider,
            ) from None
        except OSError as exc:
            # Only the exception class is echoed: raw OS errors may embed URLs.
            raise ProviderError(
                f"DeepSeek connection error at {shown}: {exc.__class__.__name__}",
                provider=self.provider,
            ) from None

        data = read_json_response(response, label="DeepSeek", url=self.url)
        if not isinstance(data, dict):
            raise ProviderError(
                "DeepSeek returned a malformed response: expected a JSON object",
                provider=self.provider,
            )
        choices = data.get("choices")
        message_obj = None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message_obj = choices[0].get("message")
        content = message_obj.get("content") if isinstance(message_obj, dict) else None
        if not isinstance(content, str):
            raise ProviderError(
                "DeepSeek returned a malformed response: missing choices[0].message.content",
                provider=self.provider,
            )
        usage_raw = data.get("usage")
        usage = dict(usage_raw) if isinstance(usage_raw, dict) else None
        returned_model = data.get("model")
        model = returned_model if isinstance(returned_model, str) and returned_model.strip() else self.model
        return ProviderResult(text=content, provider=self.provider, model=model, usage=usage)
