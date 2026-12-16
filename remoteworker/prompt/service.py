"""Remote peer text-generation adapter returning an caller-ready STRING prompt."""

from __future__ import annotations

import re

# Rust runtime callback exports.
import uuid as uuid
from typing import Any

from ..core.artifacts import PROMPT_ARTIFACT as PROMPT_ARTIFACT
from ..core.execution import (
    RequestInputs as RequestInputs,
)
from ..core.execution import (
    completed_artifacts as completed_artifacts,
)
from ..core.media import encode_image_frame_png as encode_image_frame_png
from ..defaults import DEFAULT_SERVER_URL
from ..prompt.transport import PromptComfyApi as PromptComfyApi
from .profiles import DEFAULT_PROFILE, PromptEnhancerProfile

_MAX_PROMPT_BYTES = 128 * 1024
_DYNAMIC_MEDIA_NAME = re.compile(r"^(image|video)_([0-9]+)$")
_MAX_IMAGE_REFERENCES = 8
# Match MiniMax H3 Ref2VA's official ref_video_0..2 contract.  The tokenizer
# itself preserves each batch as an independent <Video N> reference.
_MAX_VIDEO_REFERENCES = 3
_MAX_VIDEO_FRAMES = 32


def build_generation_prompt(prompt: str, system_prompt: str = DEFAULT_PROFILE.system_prompt) -> str:
    from .._native import generated_prompt

    return generated_prompt(prompt, system_prompt)


def build_workflow(
    profile: PromptEnhancerProfile,
    prompt: str,
    request_id: str,
    *,
    image_refs: list[str] | None = None,
    video_refs: list[list[str]] | None = None,
) -> dict[str, Any]:
    from dataclasses import asdict

    from .._native import workflow_build

    if not isinstance(profile, PromptEnhancerProfile):
        raise ValueError("Remote Prompt Enhancer profile is invalid")
    return workflow_build(
        "prompt",
        dict(
            profile=asdict(profile),
            prompt=prompt,
            request_id=request_id,
            image_refs=image_refs,
            video_refs=video_refs,
        ),
    )


def decode_generated_prompt(data: bytes) -> str:
    from .._native import decode_generated_prompt_native

    return decode_generated_prompt_native(data)


def _ordered_batches(kind: str, media: dict[str, Any], maximum: int) -> list[Any]:
    from .._native import ordered_images_native

    return ordered_images_native(kind, media, True, maximum, True)


def _ordered_media(kind: str, media: dict[str, Any], maximum: int) -> list[Any]:
    return [frame for batch in _ordered_batches(kind, media, maximum) for frame in batch]


def execute(
    *,
    profile_id: str,
    prompt: str,
    request_id: str,
    api: Any,
    images: list[Any] | None = None,
    videos: list[Any] | None = None,
) -> str:
    import sys

    from .._native import encoder_execute_native

    return encoder_execute_native("prompt", sys.modules[__name__], locals())


class DynamicPromptMedia(dict[str, tuple[Any, ...]]):
    """Declare autogrow image/video sockets plus fixed optional inputs; profile policy validates media use."""

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or (isinstance(key, str) and _DYNAMIC_MEDIA_NAME.fullmatch(key) is not None)

    def __getitem__(self, key: str) -> tuple[Any, ...]:
        if super().__contains__(key):
            return super().__getitem__(key)
        if key not in self:
            raise KeyError(key)
        return ("IMAGE",)


_MODEL_ID = re.compile(r"^[^\s\x00-\x1f]{1,200}$")


class RemotePromptEnhancer:
    """Enhance a prompt on whatever server the address points at, and emit plain text for any graph.

    서버 종류는 주소로 판별한다: OpenAI 호환(/v1/models 응답)이면 profile_id가 모델 이름이고
    /chat/completions로 보낸다. 아니면 RemoteWorker 피어의 프로필을 실행한다.
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "profile_id": ([DEFAULT_PROFILE.id],),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "timeout_seconds": ("INT", {"default": 180, "min": 5, "max": 1800}),
            },
            # 비우면 RemoteWorker 로컬 설정의 api_key를 쓴다(외부 피어 인증).
            # system_prompt는 OpenAI 호환 서버에서만 쓴다(RemoteWorker는 프로필이 지시문을 가진다). 비우면 기본 지시문.
            "optional": DynamicPromptMedia(
                api_key=("STRING", {"default": ""}),
                system_prompt=("STRING", {"multiline": True, "default": ""}),
            ),
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "run"
    CATEGORY = "conditioning/remote"

    @classmethod
    def VALIDATE_INPUTS(cls, profile_id: Any, **_kwargs: Any) -> bool | str:
        from .._native import encoder_local_inputs_native

        verdict = encoder_local_inputs_native("prompt", locals())
        # OpenAI 호환 모델 이름(점·슬래시·대문자 포함)은 프로필 id 규칙 밖이다. 어느 쪽인지는 실행 때 주소로 정한다.
        if verdict is not True and isinstance(profile_id, str) and _MODEL_ID.fullmatch(profile_id):
            return True
        return verdict

    @classmethod
    def IS_CHANGED(cls, **_kwargs: Any) -> float:
        return float("nan")

    def run(
        self,
        prompt: str,
        profile_id: str,
        server_url: str = DEFAULT_SERVER_URL,
        timeout_seconds: int = 180,
        api_key: str = "",
        system_prompt: str = "",
        **media: Any,
    ) -> tuple[str]:
        import sys

        from . import openai_compat

        base = openai_compat.openai_base(server_url, api_key, timeout_seconds)
        if base is not None:
            # 이미지 참조는 RemoteWorker 프로필 전용이다. OpenAI 호환 모델에는 글만 보낸다.
            return (
                openai_compat.chat(
                    base,
                    api_key,
                    profile_id,
                    system_prompt.strip() or openai_compat.system_prompt(),
                    prompt,
                    timeout_seconds,
                ),
            )

        from .._native import encoder_run_native

        # 네이티브 실행기는 노드 입력만 받는다: OpenAI 경로에서 생긴 이름은 넘기지 않는다.
        del base, openai_compat, system_prompt
        return encoder_run_native("prompt", sys.modules[__name__], locals())


class RemotePromptGenerate:
    """peer-only worker: turn a system prompt, raw request, and visual refs into text."""

    DEV_ONLY = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True}),
                "system_prompt": ("STRING", {"multiline": True}),
                "media_strategy": (["qwen-image", "minimax-ref2va"],),
                "max_length": ("INT", {"default": 256, "min": 16, "max": 2048}),
            },
            "optional": {
                "image": ("IMAGE",),
                **{f"video_{index}": ("IMAGE",) for index in range(_MAX_VIDEO_REFERENCES)},
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "conditioning/remote/internal"

    def run(
        self,
        clip: Any,
        prompt: str,
        system_prompt: str,
        media_strategy: str,
        max_length: int,
        image: Any = None,
        **media: Any,
    ) -> tuple[str]:
        import sys

        from .._native import prompt_generate_native

        return prompt_generate_native(
            sys.modules[__name__],
            clip,
            prompt,
            system_prompt,
            media_strategy,
            max_length,
            image,
            media,
        )


from .openai_compat import OpenAIPromptEnhancer  # noqa: E402

NODE_CLASS_MAPPINGS = {
    "RemotePromptEnhancer": RemotePromptEnhancer,
    "OpenAIPromptEnhancer": OpenAIPromptEnhancer,
    "RemotePromptGenerate": RemotePromptGenerate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RemotePromptEnhancer": "Prompt Enhancer",
    "OpenAIPromptEnhancer": "Prompt Enhancer (OpenAI-compatible)",
    "RemotePromptGenerate": "Remote Prompt Generate (internal)",
}
