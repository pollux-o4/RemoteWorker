from __future__ import annotations

import io
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import remoteworker.core.transport as transport

LOCAL = "http://127.0.0.1:8188"


class _FakeResponse:
    def __init__(self, body: bytes = b"{}") -> None:
        self._body = body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self, limit: int | None = None) -> bytes:
        return self._body[:limit] if limit is not None else self._body


class TokenTableTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)

    def use_table(self, content: str, name: str = "tokens.json") -> Path:
        path = self.tmp / name
        path.write_text(content, encoding="utf-8")
        os.environ["RW_TOKENS_FILE"] = str(path)
        return path

    def sent_token(self, server_url: str = LOCAL, path: str = "/history/1") -> str | None:
        api = transport.HttpComfyApi(server_url, timeout_seconds=5)
        with patch.object(transport, "urlopen", return_value=_FakeResponse()) as mock_open:
            api._json(path)
        return mock_open.call_args.args[0].get_header("X-rw-token")

    def test_attaches_token_header_for_matching_origin(self) -> None:
        self.use_table(
            json.dumps(
                {
                    LOCAL: "secret-local",
                    "http://example.com": "secret-http",
                    "https://secure.example.com": "secret-https",
                }
            )
        )
        cases = [
            (LOCAL, "secret-local"),
            ("http://EXAMPLE.COM:80", "secret-http"),
            ("https://Secure.Example.Com:443", "secret-https"),
        ]
        for server_url, expected in cases:
            with self.subTest(server_url=server_url):
                self.assertEqual(self.sent_token(server_url, "/object_info/CLIPLoader"), expected)

    def test_omits_token_header_when_origin_not_in_table(self) -> None:
        self.use_table(json.dumps({"http://other.host:8188": "secret-other"}))
        self.assertIsNone(self.sent_token())

    def test_uses_default_config_path_when_env_unset(self) -> None:
        os.environ.pop("RW_TOKENS_FILE", None)
        default_file = self.tmp / ".config" / "remoteworker" / "tokens.json"
        default_file.parent.mkdir(parents=True)
        default_file.write_text(json.dumps({LOCAL: "default-secret"}), encoding="utf-8")
        with patch.object(Path, "home", return_value=self.tmp):
            self.assertEqual(self.sent_token(), "default-secret")

    def test_reloads_only_when_file_mtime_changes(self) -> None:
        tokens_file = self.use_table(json.dumps({LOCAL: "token-v1"}))
        os.utime(tokens_file, (1_700_000_000, 1_700_000_000))
        api = transport.HttpComfyApi(LOCAL, timeout_seconds=5)
        real_loads = json.loads
        parse_calls = 0

        def counting_loads(s: str, *args: object, **kwargs: object) -> object:
            nonlocal parse_calls
            if "token-v" in s:
                parse_calls += 1
            return real_loads(s, *args, **kwargs)

        with (
            patch.object(transport.json, "loads", side_effect=counting_loads),
            patch.object(transport, "urlopen", return_value=_FakeResponse()) as mock_open,
        ):
            api._json("/history/1")
            api._json("/history/2")
            self.assertEqual(parse_calls, 1)
            self.assertEqual(mock_open.call_args.args[0].get_header("X-rw-token"), "token-v1")

            tokens_file.write_text(json.dumps({LOCAL: "token-v2"}), encoding="utf-8")
            os.utime(tokens_file, (1_700_000_010, 1_700_000_010))
            api._json("/history/3")
            self.assertEqual(parse_calls, 2)
            self.assertEqual(mock_open.call_args.args[0].get_header("X-rw-token"), "token-v2")

    def test_missing_tokens_file_proceeds_without_token_and_logs_once(self) -> None:
        os.environ["RW_TOKENS_FILE"] = str(self.tmp / "does-not-exist.json")
        api = transport.HttpComfyApi(LOCAL, timeout_seconds=5)
        with (
            self.assertLogs(transport.__name__, logging.INFO) as logs,
            patch.object(transport, "urlopen", return_value=_FakeResponse()) as mock_open,
        ):
            api._json("/history/1")
            api._json("/history/2")
        self.assertIsNone(mock_open.call_args.args[0].get_header("X-rw-token"))
        self.assertEqual(len(logs.records), 1)

    def test_corrupted_tokens_file_proceeds_without_token_and_does_not_leak_content(self) -> None:
        secret = "SUPER_SECRET_TOKEN_VALUE_12345"
        self.use_table(f'{{"{LOCAL}": "{secret}"')
        api = transport.HttpComfyApi(LOCAL, timeout_seconds=5)
        with (
            self.assertLogs(transport.__name__, logging.WARNING) as logs,
            patch.object(transport, "urlopen", return_value=_FakeResponse()) as mock_open,
        ):
            api._json("/history/1")
        self.assertIsNone(mock_open.call_args.args[0].get_header("X-rw-token"))
        self.assertEqual(len(logs.records), 1)
        self.assertNotIn(secret, "\n".join(logs.output))

    def test_token_value_never_appears_in_http_or_url_errors(self) -> None:
        secret = "NEVER_LOG_THIS_TOKEN_98765"
        self.use_table(json.dumps({LOCAL: secret}))
        api = transport.HttpComfyApi(LOCAL, timeout_seconds=5)
        http_err = HTTPError(f"{LOCAL}/history/1", 401, "Unauthorized", None, io.BytesIO(b"Unauthorized"))
        logger = logging.getLogger(transport.__name__)
        records: list[logging.LogRecord] = []
        handler = logging.Handler(logging.DEBUG)
        handler.emit = records.append
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)
        old_level = logger.level
        logger.setLevel(logging.DEBUG)
        self.addCleanup(logger.setLevel, old_level)

        with patch.object(transport, "urlopen", side_effect=http_err), self.assertRaises(transport.RemoteHttpError) as http_exc:
            api._json("/history/1")
        self.assertNotIn(secret, str(http_exc.exception))
        with patch.object(transport, "urlopen", side_effect=URLError("connection refused")), self.assertRaises(RuntimeError) as url_exc:
            api._json("/history/1")
        self.assertNotIn(secret, str(url_exc.exception))
        self.assertFalse(any(secret in r.getMessage() for r in records))


if __name__ == "__main__":
    unittest.main()
