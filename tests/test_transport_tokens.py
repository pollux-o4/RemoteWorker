from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

import remoteworker.core.transport as transport


class _FakeResponse:
    def __init__(self, body: bytes = b"{}") -> None:
        self._body = body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self, limit: int | None = None) -> bytes:
        return self._body[:limit] if limit is not None else self._body


def test_attaches_token_header_for_matching_origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens_file = tmp_path / "tokens.json"
    tokens_file.write_text(
        json.dumps(
            {
                "http://127.0.0.1:8188": "secret-local",
                "http://example.com": "secret-http",
                "https://secure.example.com": "secret-https",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RW_TOKENS_FILE", str(tokens_file))

    cases = [
        ("http://127.0.0.1:8188", "secret-local"),
        ("http://EXAMPLE.COM:80", "secret-http"),
        ("https://Secure.Example.Com:443", "secret-https"),
    ]
    for server_url, expected_token in cases:
        api = transport.HttpComfyApi(server_url, timeout_seconds=5)
        with patch.object(transport, "urlopen", return_value=_FakeResponse(b'{"ok":true}')) as mock_open:
            api._json("/object_info/CLIPLoader")
        req = mock_open.call_args.args[0]
        assert req.get_header("X-rw-token") == expected_token


def test_omits_token_header_when_origin_not_in_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens_file = tmp_path / "tokens.json"
    tokens_file.write_text(json.dumps({"http://other.host:8188": "secret-other"}), encoding="utf-8")
    monkeypatch.setenv("RW_TOKENS_FILE", str(tokens_file))

    api = transport.HttpComfyApi("http://127.0.0.1:8188", timeout_seconds=5)
    with patch.object(transport, "urlopen", return_value=_FakeResponse(b"{}")) as mock_open:
        api._json("/history/abc")

    req = mock_open.call_args.args[0]
    assert req.get_header("X-rw-token") is None


def test_uses_default_config_path_when_env_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RW_TOKENS_FILE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    default_file = tmp_path / ".config" / "remoteworker" / "tokens.json"
    default_file.parent.mkdir(parents=True)
    default_file.write_text(json.dumps({"http://127.0.0.1:8188": "default-secret"}), encoding="utf-8")

    api = transport.HttpComfyApi("http://127.0.0.1:8188", timeout_seconds=5)
    with patch.object(transport, "urlopen", return_value=_FakeResponse(b"{}")) as mock_open:
        api._json("/history/abc")

    req = mock_open.call_args.args[0]
    assert req.get_header("X-rw-token") == "default-secret"


def test_reloads_only_when_file_mtime_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens_file = tmp_path / "tokens.json"
    tokens_file.write_text(json.dumps({"http://127.0.0.1:8188": "token-v1"}), encoding="utf-8")
    os.utime(tokens_file, (1_700_000_000, 1_700_000_000))
    monkeypatch.setenv("RW_TOKENS_FILE", str(tokens_file))

    api = transport.HttpComfyApi("http://127.0.0.1:8188", timeout_seconds=5)
    real_loads = json.loads
    parse_calls = 0

    def counting_loads(s: str, *args: object, **kwargs: object) -> object:
        nonlocal parse_calls
        if "token-v" in s:
            parse_calls += 1
        return real_loads(s, *args, **kwargs)

    with (
        patch.object(transport.json, "loads", side_effect=counting_loads),
        patch.object(transport, "urlopen", return_value=_FakeResponse(b"{}")) as mock_open,
    ):
        api._json("/history/1")
        api._json("/history/2")
        assert parse_calls == 1
        assert mock_open.call_args.args[0].get_header("X-rw-token") == "token-v1"

        tokens_file.write_text(json.dumps({"http://127.0.0.1:8188": "token-v2"}), encoding="utf-8")
        os.utime(tokens_file, (1_700_000_010, 1_700_000_010))

        api._json("/history/3")
        assert parse_calls == 2
        assert mock_open.call_args.args[0].get_header("X-rw-token") == "token-v2"


def test_missing_tokens_file_proceeds_without_token_and_logs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    missing = tmp_path / "does-not-exist.json"
    monkeypatch.setenv("RW_TOKENS_FILE", str(missing))

    api = transport.HttpComfyApi("http://127.0.0.1:8188", timeout_seconds=5)
    with caplog.at_level(logging.INFO, logger=transport.__name__):
        with patch.object(transport, "urlopen", return_value=_FakeResponse(b"{}")) as mock_open:
            api._json("/history/1")
            api._json("/history/2")

    req = mock_open.call_args.args[0]
    assert req.get_header("X-rw-token") is None
    assert len(caplog.records) == 1


def test_corrupted_tokens_file_proceeds_without_token_and_does_not_leak_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret_marker = "SUPER_SECRET_TOKEN_VALUE_12345"
    bad_file = tmp_path / "tokens.json"
    bad_file.write_text(f'{{"http://127.0.0.1:8188": "{secret_marker}"', encoding="utf-8")
    monkeypatch.setenv("RW_TOKENS_FILE", str(bad_file))

    api = transport.HttpComfyApi("http://127.0.0.1:8188", timeout_seconds=5)
    with caplog.at_level(logging.WARNING, logger=transport.__name__):
        with patch.object(transport, "urlopen", return_value=_FakeResponse(b"{}")) as mock_open:
            api._json("/history/1")

    req = mock_open.call_args.args[0]
    assert req.get_header("X-rw-token") is None
    assert len(caplog.records) == 1
    assert secret_marker not in caplog.text


def test_token_value_never_appears_in_http_or_url_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    secret_marker = "NEVER_LOG_THIS_TOKEN_98765"
    tokens_file = tmp_path / "tokens.json"
    tokens_file.write_text(json.dumps({"http://127.0.0.1:8188": secret_marker}), encoding="utf-8")
    monkeypatch.setenv("RW_TOKENS_FILE", str(tokens_file))

    api = transport.HttpComfyApi("http://127.0.0.1:8188", timeout_seconds=5)
    http_err = HTTPError(
        "http://127.0.0.1:8188/history/1",
        401,
        "Unauthorized",
        None,
        io.BytesIO(b"Unauthorized"),
    )
    with caplog.at_level(logging.DEBUG, logger=transport.__name__):
        with patch.object(transport, "urlopen", side_effect=http_err):
            with pytest.raises(transport.RemoteHttpError) as exc_info:
                api._json("/history/1")
        assert secret_marker not in str(exc_info.value)

        with patch.object(transport, "urlopen", side_effect=URLError("connection refused")):
            with pytest.raises(RuntimeError) as url_exc_info:
                api._json("/history/1")
        assert secret_marker not in str(url_exc_info.value)

    assert secret_marker not in caplog.text
