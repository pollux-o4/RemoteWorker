"""OpenAI-compatible chat API adapter: turn a short request into an image prompt with any hosted LLM."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from ..defaults import LOCAL_SETTINGS
from .profiles import DEFAULT_PROFILE


def _base_url(value: str) -> str:
    url = value.strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("base_url must be an absolute HTTP(S) URL, e.g. https://api.example.com/v1")
    return url


def chat(base_url: str, api_key: str, model: str, system_prompt: str, prompt: str, timeout: int) -> str:
    """POST {base_url}/chat/completions and return the first answer's text."""
    if not model.strip():
        raise ValueError("model is required")
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    messages = [{"role": "system", "content": system_prompt}] if system_prompt.strip() else []
    messages.append({"role": "user", "content": prompt})
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    # 빈 입력이면 로컬 설정 키: 워크플로에 비밀값을 남기지 않는 기본 경로.
    key = api_key.strip() or LOCAL_SETTINGS.get("api_key", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(
        f"{_base_url(base_url)}/chat/completions",
        data=json.dumps({"model": model.strip(), "messages": messages}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"OpenAI-compatible API HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
    except URLError as exc:
        raise RuntimeError(f"OpenAI-compatible API connection failed: {exc.reason}") from exc
    try:
        text = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("OpenAI-compatible API returned no choices") from exc
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("OpenAI-compatible API returned an empty answer")
    return text.strip()


class OpenAIPromptEnhancer:
    """Enhance a prompt through any OpenAI-compatible /chat/completions endpoint."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "base_url": ("STRING", {"default": "https://api.openai.com/v1"}),
                "model": ("STRING", {"default": ""}),
                "system_prompt": ("STRING", {"multiline": True, "default": DEFAULT_PROFILE.system_prompt}),
                "timeout_seconds": ("INT", {"default": 120, "min": 5, "max": 1800}),
            },
            # 비우면 RemoteWorker 로컬 설정의 api_key를 쓴다.
            "optional": {"api_key": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "run"
    CATEGORY = "conditioning/remote"

    @classmethod
    def IS_CHANGED(cls, **_kwargs: Any) -> float:
        return float("nan")

    def run(
        self,
        prompt: str,
        base_url: str,
        model: str,
        system_prompt: str,
        timeout_seconds: int,
        api_key: str = "",
    ) -> tuple[str]:
        return (chat(base_url, api_key, model, system_prompt, prompt, timeout_seconds),)
