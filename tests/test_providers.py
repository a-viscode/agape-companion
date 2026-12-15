"""Slice 3 tests: providers via localhost HTTP stub and fake openers (no real network/keys)."""

from __future__ import annotations

import http.client
import http.server
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agape_companion.providers import (
    DeepSeekProvider,
    LocalOllamaProvider,
    Provider,
    ProviderError,
    ProviderResult,
)

FAKE_KEY = "sk-test-placeholder-0123456789abcdef"


class _StubHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw_body = self.rfile.read(length) if length else b""
        request = {
            "path": self.path,
            "headers": {key.lower(): value for key, value in self.headers.items()},
            "body": raw_body,
        }
        self.server.requests.append(request)
        try:
            status, payload = self.server.responder(request)
        except Exception:
            status, payload = 500, {"error": "stub responder failed"}
        if isinstance(payload, (bytes, bytearray)):
            data = bytes(payload)
        else:
            data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


class _StubServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list[dict[str, Any]] = []
        self.responder: Any = lambda request: (200, {})

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass


class _FakeResponse:
    def __init__(self, payload: Any, status: int = 200, raw: bytes | None = None) -> None:
        self._data = raw if raw is not None else json.dumps(payload).encode("utf-8")
        self.status = status
        self.closed = False

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            return self._data
        return self._data[:n]

    def close(self) -> None:
        self.closed = True


def _raiser(exc: BaseException) -> Any:
    def opener(request: Any, timeout: float | None = None) -> Any:
        raise exc

    return opener


class ProviderTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _StubServer(("127.0.0.1", 0), _StubHandler)
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        # Never consult environment proxies when testing against localhost.
        self.no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _stop_server(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def respond(self, status: int, payload: Any) -> None:
        self.server.responder = lambda request: (status, payload)

    def last_body(self) -> dict[str, Any]:
        return json.loads(self.server.requests[-1]["body"].decode("utf-8"))


class LocalOllamaProviderTests(ProviderTestBase):
    def test_chat_sends_expected_request_and_parses_result(self) -> None:
        self.respond(
            200,
            {
                "model": "gemma4:e4b",
                "message": {"role": "assistant", "content": "Hello from Ollama"},
                "prompt_eval_count": 12,
                "eval_count": 4,
            },
        )
        provider = LocalOllamaProvider(host=self.base_url + "/", timeout=5)
        messages = [
            {"role": "system", "content": "Be honest, convey it well."},
            {"role": "user", "content": "Hi"},
        ]
        result = provider.chat(messages)
        self.assertIsInstance(result, ProviderResult)
        self.assertEqual(result.text, "Hello from Ollama")
        self.assertEqual(result.provider, "ollama")
        self.assertEqual(result.model, "gemma4:e4b")
        self.assertEqual(result.usage, {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16})
        self.assertEqual(len(self.server.requests), 1)
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/api/chat")
        self.assertEqual(request["headers"].get("content-type"), "application/json")
        self.assertNotIn("authorization", request["headers"])
        self.assertEqual(self.last_body(), {"model": "gemma4:e4b", "messages": messages, "stream": False})

    def test_default_host_and_model(self) -> None:
        provider = LocalOllamaProvider()
        self.assertEqual(provider.host, "http://localhost:11434")
        self.assertEqual(provider.model, "gemma4:e4b")
        self.assertEqual(provider.url, "http://localhost:11434/api/chat")
        self.assertEqual(provider.timeout, 420.0)
        self.assertTrue(isinstance(provider, Provider))
        self.assertIn("LocalOllamaProvider", repr(provider))

    def test_timeout_override_and_custom_model_are_used(self) -> None:
        captured: dict[str, Any] = {}
        response = _FakeResponse({"message": {"content": "ok"}})

        def opener(request: Any, timeout: float | None = None) -> Any:
            captured["timeout"] = timeout
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return response

        provider = LocalOllamaProvider(model="custom:latest", timeout=30, opener=opener)
        result = provider.chat([{"role": "user", "content": "hi"}], timeout=2.5)
        self.assertEqual(captured["timeout"], 2.5)
        self.assertEqual(captured["url"], "http://localhost:11434/api/chat")
        self.assertEqual(captured["body"]["model"], "custom:latest")
        self.assertEqual(captured["body"]["stream"], False)
        # Response omitted "model" and usage counters: requested model is the fallback.
        self.assertEqual(result.model, "custom:latest")
        self.assertIsNone(result.usage)
        self.assertTrue(response.closed)

    def test_http_error_maps_to_provider_error_with_detail(self) -> None:
        self.respond(404, {"error": "model 'gemma4:e4b' not found, try pulling it first"})
        provider = LocalOllamaProvider(host=self.base_url, timeout=5)
        with self.assertRaises(ProviderError) as ctx:
            provider.chat([{"role": "user", "content": "hi"}])
        message = str(ctx.exception)
        self.assertIn("Ollama", message)
        self.assertIn("HTTP 404", message)
        self.assertIn("not found", message)
        self.assertEqual(ctx.exception.provider, "ollama")

    def test_connection_error_timeout_and_invalid_http_map_to_provider_error(self) -> None:
        cases = [
            (urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")), "not reachable"),
            (TimeoutError("timed out"), "timed out"),
            (urllib.error.URLError(TimeoutError("timed out")), "timed out"),
            (http.client.RemoteDisconnected("closed"), "invalid HTTP response"),
        ]
        for exc, needle in cases:
            with self.subTest(exc=type(exc).__name__):
                provider = LocalOllamaProvider(host=self.base_url, timeout=1.5, opener=_raiser(exc))
                with self.assertRaises(ProviderError) as ctx:
                    provider.chat([{"role": "user", "content": "hi"}])
                message = str(ctx.exception)
                self.assertIn("Ollama", message)
                self.assertIn(needle, message)
                self.assertEqual(ctx.exception.provider, "ollama")
        self.assertEqual(self.server.requests, [])

    def test_malformed_responses_map_to_provider_error(self) -> None:
        cases: list[tuple[int, Any, str]] = [
            (200, b"<html>not json</html>", "malformed"),
            (200, [1, 2, 3], "expected a JSON object"),
            (200, {"error": "no message"}, "missing message.content"),
            (200, {"message": {"content": 7}}, "missing message.content"),
            (200, {"message": None}, "missing message.content"),
            (500, {"message": {"content": "ok"}}, "HTTP 500"),
        ]
        provider = LocalOllamaProvider(host=self.base_url, timeout=5)
        for status, payload, needle in cases:
            with self.subTest(status=status, payload=payload):
                self.respond(status, payload)
                with self.assertRaises(ProviderError) as ctx:
                    provider.chat([{"role": "user", "content": "hi"}])
                self.assertIn(needle, str(ctx.exception))
        self.respond(200, {"message": {"content": ""}})
        self.assertEqual(provider.chat([{"role": "user", "content": "hi"}]).text, "")

    def test_invalid_messages_and_timeout_make_no_request(self) -> None:
        provider = LocalOllamaProvider(host=self.base_url, timeout=5)
        bad_messages: list[Any] = [
            [],
            "hi",
            [{"role": "user"}],
            [{"role": "", "content": "x"}],
            [{"role": "user", "content": 1}],
            [{"role": "user", "content": "x"}, "not-a-mapping"],
            None,
        ]
        for bad in bad_messages:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    provider.chat(bad)
        for bad_timeout in (0, -1, float("nan"), float("inf"), "5", True):
            with self.subTest(timeout=bad_timeout):
                with self.assertRaises(ValueError):
                    provider.chat([{"role": "user", "content": "hi"}], timeout=bad_timeout)  # type: ignore[arg-type]
        self.assertEqual(self.server.requests, [])

    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            LocalOllamaProvider(host="ftp://localhost:11434")
        with self.assertRaises(ValueError):
            LocalOllamaProvider(host="")
        with self.assertRaises(ValueError):
            LocalOllamaProvider(model="   ")
        with self.assertRaises(ValueError):
            LocalOllamaProvider(timeout=0)
        with self.assertRaises(TypeError):
            LocalOllamaProvider(opener=42)


class DeepSeekProviderTests(ProviderTestBase):
    def provider(self, **overrides: Any) -> DeepSeekProvider:
        params: dict[str, Any] = {
            "api_key": FAKE_KEY,
            "base_url": self.base_url,
            "timeout": 5,
            "opener": self.no_proxy_opener,
        }
        params.update(overrides)
        return DeepSeekProvider(**params)

    def test_chat_sends_bearer_and_parses_result(self) -> None:
        self.respond(
            200,
            {
                "model": "deepseek-chat",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Deep answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )
        provider = self.provider()
        messages = [
            {"role": "system", "content": "Be honest."},
            {"role": "user", "content": "Prove it."},
        ]
        result = provider.chat(messages)
        self.assertIsInstance(result, ProviderResult)
        self.assertEqual(result.text, "Deep answer")
        self.assertEqual(result.provider, "deepseek")
        self.assertEqual(result.model, "deepseek-chat")
        self.assertEqual(result.usage, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        self.assertEqual(len(self.server.requests), 1)
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/chat/completions")
        self.assertEqual(request["headers"].get("authorization"), f"Bearer {FAKE_KEY}")
        self.assertEqual(request["headers"].get("content-type"), "application/json")
        self.assertEqual(self.last_body(), {"model": "deepseek-chat", "messages": messages, "stream": False})

    def test_custom_base_url_model_and_timeout(self) -> None:
        captured: dict[str, Any] = {}
        response = _FakeResponse({"choices": [{"message": {"content": "ok"}}]})

        def opener(request: Any, timeout: float | None = None) -> Any:
            captured["timeout"] = timeout
            captured["url"] = request.full_url
            captured["authorization"] = request.get_header("Authorization")
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return response

        provider = DeepSeekProvider(
            api_key=FAKE_KEY,
            model="deepseek-reasoner",
            base_url="https://api.example.test/v1/",
            timeout=30,
            opener=opener,
        )
        result = provider.chat([{"role": "user", "content": "hi"}], timeout=4.5)
        self.assertEqual(captured["url"], "https://api.example.test/v1/chat/completions")
        self.assertEqual(captured["timeout"], 4.5)
        self.assertEqual(captured["authorization"], f"Bearer {FAKE_KEY}")
        self.assertEqual(captured["body"]["model"], "deepseek-reasoner")
        self.assertEqual(captured["body"]["stream"], False)
        self.assertEqual(result.model, "deepseek-reasoner")
        self.assertEqual(result.text, "ok")
        self.assertIsNone(result.usage)

    def test_defaults_and_repr_do_not_expose_key(self) -> None:
        provider = DeepSeekProvider(api_key=FAKE_KEY)
        self.assertEqual(provider.model, "deepseek-chat")
        self.assertEqual(provider.base_url, "https://api.deepseek.com")
        self.assertEqual(provider.url, "https://api.deepseek.com/chat/completions")
        self.assertTrue(isinstance(provider, Provider))
        self.assertNotIn(FAKE_KEY, repr(provider))
        self.assertNotIn(FAKE_KEY, str(provider))
        self.assertIn("DeepSeekProvider", repr(provider))
        self.assertTrue(issubclass(ProviderError, RuntimeError))

    def test_missing_or_blank_key_fails_before_network_or_opener(self) -> None:
        calls: list[str] = []

        def never_called(request: Any, timeout: float | None = None) -> Any:
            calls.append("opener")
            raise AssertionError("opener must not be called without a key")

        for key in (None, "", "   ", "\t\n", 123, object()):
            with self.subTest(key=key):
                with self.assertRaises(ProviderError) as ctx:
                    DeepSeekProvider(api_key=key, base_url=self.base_url, opener=never_called)  # type: ignore[arg-type]
                message = str(ctx.exception)
                self.assertIn("key", message.lower())
                self.assertIn("no request", message)
                self.assertEqual(ctx.exception.provider, "deepseek")
        with self.assertRaises(ProviderError):
            DeepSeekProvider()
        self.assertEqual(calls, [])
        self.assertEqual(self.server.requests, [])

    def test_cleared_key_attribute_is_checked_before_network(self) -> None:
        provider = self.provider(opener=_raiser(AssertionError("opener must not be called")))
        provider._api_key = "   "
        with self.assertRaises(ProviderError) as ctx:
            provider.chat([{"role": "user", "content": "hi"}])
        self.assertIn("no request", str(ctx.exception))
        self.assertEqual(self.server.requests, [])

    def test_http_error_redacts_key_and_authorization(self) -> None:
        key = "sk-test-secret-key-ABC123"
        cases: list[tuple[int, Any]] = [
            (
                401,
                {
                    "error": {
                        "message": (
                            f"Authentication Fails, Your api key: {key} is invalid. "
                            f"Header was Authorization: Bearer {key}"
                        )
                    }
                },
            ),
            (500, f"upstream failed for Authorization: Bearer {key}".encode("utf-8")),
            (403, {"error": f"bad key {key}"}),
            (429, {"error": {"message": "rate limit reached"}}),
        ]
        for status, payload in cases:
            with self.subTest(status=status):
                self.respond(status, payload)
                provider = DeepSeekProvider(
                    api_key=key,
                    base_url=self.base_url,
                    timeout=5,
                    opener=self.no_proxy_opener,
                )
                with self.assertRaises(ProviderError) as ctx:
                    provider.chat([{"role": "user", "content": "hi"}])
                message = str(ctx.exception)
                self.assertIn(f"HTTP {status}", message)
                self.assertIn("DeepSeek", message)
                self.assertNotIn(key, message)
                self.assertNotIn(f"Bearer {key}", message)
                self.assertNotIn("sk-test", message)
                self.assertEqual(ctx.exception.provider, "deepseek")
                # Raised "from None": the original HTTPError (with auth request) is suppressed.
                self.assertIsNone(ctx.exception.__cause__)
                self.assertTrue(ctx.exception.__suppress_context__)
                if status in (401, 403):
                    self.assertIn("[redacted]", message)
                if status == 401:
                    self.assertIn("authentication failed", message)
                if status == 429:
                    self.assertIn("rate limit reached", message)

    def test_network_errors_and_timeouts_do_not_leak_key(self) -> None:
        key = "sk-test-network-secret-xyz"
        cases: list[tuple[BaseException, str]] = [
            (
                urllib.error.URLError(f"proxy rejected Authorization: Bearer {key}"),
                "not reachable",
            ),
            (urllib.error.URLError(TimeoutError("timed out")), "timed out"),
            (TimeoutError("timed out"), "timed out"),
            (OSError(f"boom {key} Bearer {key}"), "connection error"),
            (http.client.BadStatusLine("garbage"), "invalid HTTP response"),
        ]
        for exc, needle in cases:
            with self.subTest(exc=type(exc).__name__, needle=needle):
                provider = DeepSeekProvider(
                    api_key=key,
                    base_url=self.base_url,
                    timeout=1,
                    opener=_raiser(exc),
                )
                with self.assertRaises(ProviderError) as ctx:
                    provider.chat([{"role": "user", "content": "hi"}])
                message = str(ctx.exception)
                self.assertIn("DeepSeek", message)
                self.assertIn(needle, message)
                self.assertNotIn(key, message)
                self.assertNotIn(f"Bearer {key}", message)
                self.assertNotIn("sk-test", message)
                self.assertIsNone(ctx.exception.__cause__)
                self.assertTrue(ctx.exception.__suppress_context__)
        self.assertEqual(self.server.requests, [])

    def test_malformed_responses_map_to_provider_error(self) -> None:
        key = "sk-test-malformed-key-987"
        provider = self.provider(api_key=key, model="deepseek-chat")
        cases: list[Any] = [
            [],
            {},
            {"choices": []},
            {"choices": [{}]},
            {"choices": [{"message": None}]},
            {"choices": [{"message": {"content": None}}]},
            {"choices": [{"message": {"content": 5}}]},
            {"choices": "nope"},
            {"choices": {"message": {"content": "x"}}},
            b"<html>oops</html>",
            b"\xff\xfe\xfd",
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                self.respond(200, payload)
                with self.assertRaises(ProviderError) as ctx:
                    provider.chat([{"role": "user", "content": "hi"}])
                message = str(ctx.exception)
                self.assertIn("malformed", message)
                self.assertNotIn(key, message)
                self.assertEqual(ctx.exception.provider, "deepseek")
        # Structurally valid empty content is accepted, not treated as malformed.
        self.respond(200, {"choices": [{"message": {"content": ""}}]})
        self.assertEqual(provider.chat([{"role": "user", "content": "hi"}]).text, "")

    def test_invalid_messages_and_timeout_make_no_request(self) -> None:
        provider = self.provider()
        bad_messages: list[Any] = [
            [],
            "hi",
            [{"role": "user"}],
            [{"content": "x"}],
            [{"role": "user", "content": None}],
            [None],
        ]
        for bad in bad_messages:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    provider.chat(bad)
        for bad_timeout in (0, -1, float("nan"), float("inf"), "5", True):
            with self.subTest(timeout=bad_timeout):
                with self.assertRaises(ValueError):
                    provider.chat([{"role": "user", "content": "hi"}], timeout=bad_timeout)  # type: ignore[arg-type]
        self.assertEqual(self.server.requests, [])

    def test_constructor_validation_without_network(self) -> None:
        with self.assertRaises(ValueError):
            DeepSeekProvider(api_key=FAKE_KEY, base_url="api.deepseek.com")
        with self.assertRaises(ValueError):
            DeepSeekProvider(api_key=FAKE_KEY, model="   ")
        with self.assertRaises(ValueError):
            DeepSeekProvider(api_key=FAKE_KEY, timeout=0)
        with self.assertRaises(TypeError):
            DeepSeekProvider(api_key=FAKE_KEY, opener=42)
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
