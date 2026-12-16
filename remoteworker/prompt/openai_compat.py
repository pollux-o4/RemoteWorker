"""OpenAI-compatible chat API adapter: turn a short request into an image prompt with any hosted LLM."""

from __future__ import annotations

import json
import re
import time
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


# 서버 설정 없이 OpenAI 호환 모델을 쓸 때의 지시문. 로컬 설정 prompt_profile.system_prompt가 있으면 그것을 쓴다.
GENERIC_SYSTEM_PROMPT = (
    "Rewrite the user's request as one concise English visual prompt for an image or video generator. "
    "Keep every requested subject, action, composition, style, and constraint; add only useful visual detail. "
    "Return only the prompt text: no headings, quotation marks, Markdown, or explanation."
)
_PROBE_TTL_SECONDS = 600.0
# 모델 이름 규칙의 유일한 원본(경로가 걸러 보내고 브라우저는 믿는다). 프로필 id(Rust validate_profile_id_native)보다 넓다.
_MODEL_ID = re.compile(r"^[^\s\x00-\x1f]{1,200}$")


def is_model_id(value: object) -> bool:
    return isinstance(value, str) and _MODEL_ID.fullmatch(value) is not None


_probe_cache: dict[tuple[str, str], tuple[float, str | None]] = {}


class ServerUnreachable(RuntimeError):
    """주소에 닿지 못했다(이름 풀이·연결·시간 초과): 다른 경로를 더 물어도 소용없다."""


class ApiKeyRejected(RuntimeError):
    """OpenAI 호환 서버가 키를 거부했다: 서버 종류는 맞고 인증만 틀림."""


def _key(api_key: str) -> str:
    # 빈 입력이면 로컬 설정 키: 워크플로에 비밀값을 남기지 않는 기본 경로.
    return api_key.strip() or LOCAL_SETTINGS.get("api_key", "")


def _headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    key = _key(api_key)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _candidates(server_url: str) -> list[str]:
    """주소 그대로 또는 /v1을 붙인 주소. 사용자는 보통 도메인만 적는다."""
    url = _base_url(server_url)
    return [url] if url.endswith("/v1") else [f"{url}/v1", url]


def _get_models(base: str, api_key: str, timeout: float) -> list[dict[str, Any]] | None:
    """{base}/models가 OpenAI 목록이면 그 항목, 아니면 None. 키 거부는 예외."""
    request = Request(f"{base}/models", headers=_headers(api_key), method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise ApiKeyRejected(f"API 키가 거부됨(HTTP {exc.code}). 키를 확인하세요.") from exc
        return None
    except (URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise ServerUnreachable(f"서버에 연결하지 못함({reason}). 주소와 네트워크를 확인하세요.") from exc
    except ValueError:
        return None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return None
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()]


def list_models(server_url: str, api_key: str, timeout: float) -> tuple[str, list[dict[str, Any]]] | None:
    """OpenAI 호환 서버면 (실제 base, 모델 목록), 아니면 None."""
    for base in _candidates(server_url):
        models = _get_models(base, api_key, timeout)
        if models is not None:
            _probe_cache[(server_url, _key(api_key))] = (time.monotonic(), base)
            return base, models
    _probe_cache[(server_url, _key(api_key))] = (time.monotonic(), None)
    return None


def openai_base(server_url: str, api_key: str, timeout: float) -> str | None:
    """실행 경로 판별: OpenAI 호환이면 base, RemoteWorker 서버면 None. 결과는 잠시 기억한다."""
    cached = _probe_cache.get((server_url, _key(api_key)))
    if cached and time.monotonic() - cached[0] < _PROBE_TTL_SECONDS:
        return cached[1]
    found = list_models(server_url, api_key, min(timeout, 15))
    return found[0] if found else None


def system_prompt() -> str:
    profile = LOCAL_SETTINGS.get("prompt_profile")
    text = profile.get("system_prompt") if isinstance(profile, dict) else None
    return text if isinstance(text, str) and text.strip() else GENERIC_SYSTEM_PROMPT


def chat(base_url: str, api_key: str, model: str, system_prompt: str, prompt: str, timeout: int) -> str:
    """POST {base_url}/chat/completions and return the first answer's text."""
    if not model.strip():
        raise ValueError("model is required")
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    messages = [{"role": "system", "content": system_prompt}] if system_prompt.strip() else []
    messages.append({"role": "user", "content": prompt})
    headers = _headers(api_key)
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
    """Enhance a prompt through any OpenAI-compatible /chat/completions endpoint.

    통합 Prompt Enhancer(RemotePromptEnhancer)가 같은 일을 서버 종류 판별로 한다. 저장된 워크플로용으로만 남긴다.
    """

    # shortcut: 통합 노드로 옮긴 뒤에도 저장된 워크플로가 이 노드를 쓸 수 있어 남김, 저장된 워크플로에서 OpenAIPromptEnhancer 사용처가 0이면 제거
    DEPRECATED = True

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
