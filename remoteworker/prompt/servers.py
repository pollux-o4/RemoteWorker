"""Prompt server kinds behind one address: list choices and enhance a prompt (Strategy).

주소 하나로 OpenAI 호환(/v1/models 응답)인지 RemoteWorker 피어인지 정한다. 경로와 노드가 같은 resolve_server를 쓴다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.transport import RemoteHttpError
from . import openai_compat
from .profiles import validate_profile_payload
from .transport import PromptComfyApi

ModelsLister = Callable[[str, str, float], "tuple[str, list[dict[str, Any]]] | None"]


class PromptServer(Protocol):
    kind: str

    def list_options(self) -> list[dict[str, Any]]: ...

    def enhance(self, prompt: str, profile_id: str, system_prompt: str, media: dict[str, Any]) -> str: ...


def _model_option(model: dict[str, Any]) -> dict[str, Any]:
    """OpenAI 모델을 프로필 선택지 모양으로: 설명은 제공자, 미디어 참조는 받지 않음."""
    owner = model.get("owned_by")
    description = f"{owner} 모델" if isinstance(owner, str) and owner.strip() else "OpenAI 호환 모델"
    return {"id": model["id"].strip(), "description": description, "accepted_media": []}


@dataclass(frozen=True)
class OpenAICompatServer:
    base: str
    api_key: str
    timeout: int
    models: list[dict[str, Any]] = field(default_factory=list)
    kind: str = "openai"

    def list_options(self) -> list[dict[str, Any]]:
        options: dict[str, dict[str, Any]] = {}
        for model in self.models:
            option = _model_option(model)
            if openai_compat.is_model_id(option["id"]):
                options.setdefault(option["id"], option)
        return list(options.values())

    def enhance(self, prompt: str, profile_id: str, system_prompt: str, media: dict[str, Any]) -> str:
        # 이미지 참조는 RemoteWorker 프로필 전용이다. OpenAI 호환 모델에는 글만 보낸다.
        instructions = system_prompt.strip() or openai_compat.system_prompt()
        return openai_compat.chat(self.base, self.api_key, profile_id, instructions, prompt, self.timeout)


@dataclass(frozen=True)
class RemoteWorkerServer:
    server_url: str
    api_key: str
    timeout: int
    api_factory: Callable[..., Any] = PromptComfyApi
    kind: str = "remoteworker"

    def list_options(self) -> list[dict[str, Any]]:
        try:
            profiles = self.api_factory(self.server_url, self.timeout, self.api_key).list_prompt_enhancer_profiles()
        except RemoteHttpError as exc:
            if exc.status != 404:
                raise
            raise RuntimeError("이 주소에서 프롬프트 개선 서버를 찾지 못함. OpenAI 호환 서버 주소나 RemoteWorker의 ComfyUI 주소를 적으세요.") from exc
        return [validate_profile_payload(profile).as_public_dict() for profile in profiles]

    def enhance(self, prompt: str, profile_id: str, system_prompt: str, media: dict[str, Any]) -> str:
        # 지시문은 프로필이 가진다. 네이티브 실행기는 노드 입력 이름만 받는다.
        from .._native import encoder_run_native
        from . import service

        inputs = {
            "prompt": prompt,
            "profile_id": profile_id,
            "server_url": self.server_url,
            "timeout_seconds": self.timeout,
            "api_key": self.api_key,
            "media": media,
        }
        return encoder_run_native("prompt", service, inputs)[0]


def resolve_server(
    server_url: str,
    api_key: str,
    timeout: int,
    *,
    probe_timeout: float | None = None,
    lister: ModelsLister | None = None,
    api_factory: Callable[..., Any] = PromptComfyApi,
) -> PromptServer:
    """주소의 서버 종류를 정한다. lister를 주면 새로 묻고 모델 목록을 담으며, 없으면 잠시 기억한 판별을 쓴다."""
    if lister is None:
        base = openai_compat.openai_base(server_url, api_key, timeout)
        if base is not None:
            return OpenAICompatServer(base, api_key, timeout)
    else:
        found = lister(server_url, api_key, timeout if probe_timeout is None else probe_timeout)
        if found is not None:
            return OpenAICompatServer(found[0], api_key, timeout, list(found[1]))
    return RemoteWorkerServer(server_url, api_key, timeout, api_factory)
