"""Remote MOSS Image Edit conditioning: peer encodes, caller samples."""

from __future__ import annotations

import io
import sys
import uuid as uuid
from typing import Any

from .._native import workflow_build
from ..core.artifacts import RemoteArtifactSpec
from ..core.execution import (
    RequestInputs as RequestInputs,
)
from ..core.execution import (
    completed_artifacts as completed_artifacts,
)
from ..core.media import encode_image_frame_png as encode_image_frame_png
from ..core.protocol import (
    DEFAULT_PEER_MEMORY_POLICY,
    ClipSelection,
)
from ..core.protocol import (
    resolve_peer_model_name as resolve_peer_model_name,
)
from ..core.protocol import (
    validate_cleanup_capability as validate_cleanup_capability,
)
from ..core.transport import HttpComfyApi as HttpComfyApi
from ..defaults import DEFAULT_SERVER_URL, default_value
from ..preparation.capabilities import Preparation

try:
    from comfy_api.latest import io as comfy_io
except ImportError:  # Unit tests exercise the transport service without ComfyUI.
    comfy_io = None

MOSS_ENCODER = "TextEncodeMOSSImageEdit"
POSITIVE_ARTIFACT = RemoteArtifactSpec("positive", "save_positive", "conditioning", ".cond")
NEGATIVE_ARTIFACT = RemoteArtifactSpec("negative", "save_negative", "conditioning", ".cond")
DEFAULT_MOSS_CLIP = default_value("moss_clip", "")
DEFAULT_MOSS_VAE = default_value("moss_vae", "")
_IMAGE_INPUTS = tuple(f"image_{index}" for index in range(1, 5))


def _validate_connection(server_url: Any, timeout_seconds: Any, remote_text_encoder: Any, vae_name: Any):
    from .._native import qwen_connection_native

    return qwen_connection_native(server_url, timeout_seconds, remote_text_encoder, vae_name, "Remote MOSS Image Edit")


def _validate_choice(name: str, value: Any) -> str:
    from .._native import clean_model_name_native

    return clean_model_name_native(value, "Remote MOSS Image Edit", name, False)


def _validate_models(remote_text_encoder: Any, device: Any, vae_name: Any) -> bool | str:
    from .._native import encoder_local_inputs_native

    return encoder_local_inputs_native("moss", locals())


def _ordered_moss_frames(**images: Any) -> list[Any]:
    original = images.get("image_1")
    if original is None:
        raise ValueError("Remote MOSS Image Edit requires image_1")
    frames = []
    for name in _IMAGE_INPUTS:
        image = images.get(name)
        if image is None:
            continue
        shape = tuple(getattr(image, "shape", ()))
        if len(shape) != 4 or shape[0] != 1 or shape[1] <= 0 or shape[2] <= 0 or shape[3] not in (3, 4):
            raise ValueError(f"Remote MOSS Image Edit {name} must be one BHWC image")
        frames.append(image[0])
    return frames


def _validate_moss_capability(info: dict[str, Any]) -> None:
    from .._native import workflow_validate

    workflow_validate("moss", info, "", 0)


def _validate_peer_loaders(api: Any, clip: ClipSelection, vae_name: str):
    from .._native import peer_loaders_native

    return peer_loaders_native("moss", sys.modules[__name__], api, clip, (vae_name,))


def build_workflow(
    *,
    clip: ClipSelection,
    vae_name: str,
    positive_prompt: str,
    negative_prompt: str,
    image_refs: list[str],
    request_id: str,
    peer_memory_policy: str = DEFAULT_PEER_MEMORY_POLICY,
) -> dict[str, Any]:
    return workflow_build("moss", locals())


def execute(
    *,
    clip: ClipSelection,
    vae_name: str,
    positive_prompt: str,
    negative_prompt: str,
    frames: list[Any],
    request_id: str,
    api: Any,
    peer_memory_policy: str = DEFAULT_PEER_MEMORY_POLICY,
) -> tuple[bytes, bytes]:
    from .._native import encoder_execute_native

    return encoder_execute_native("moss", sys.modules[__name__], locals())


def _decode(positive: bytes, negative: bytes) -> tuple[Any, Any]:
    import torch

    return tuple(torch.load(io.BytesIO(data), map_location="cpu", weights_only=False) for data in (positive, negative))


def preparation_inputs(values):
    return dict(values)


class RemoteMOSSImageEditService:
    """Transport service shared by the native Comfy schema and unit tests."""

    REMOTE_PREPARATION = Preparation("encoder", inputs=preparation_inputs)

    def run(
        self,
        positive_prompt: str,
        negative_prompt: str,
        server_url: str,
        timeout_seconds: int,
        remote_text_encoder: str,
        device: str,
        vae_name: str,
        unique_id=None,
        **images: Any,
    ) -> tuple[Any, Any]:
        from .._native import encoder_run_native

        return encoder_run_native("moss", sys.modules[__name__], locals())


if comfy_io is not None:

    class RemoteMOSSImageEditNode(comfy_io.ComfyNode):
        REMOTE_PREPARATION = Preparation("encoder", executor=RemoteMOSSImageEditService, inputs=preparation_inputs)

        @classmethod
        def define_schema(cls):
            return comfy_io.Schema(
                node_id="RemoteMOSSImageEdit",
                hidden=[comfy_io.Hidden.unique_id],
                display_name="Remote MOSS Image Edit",
                category="conditioning/remote",
                description="Edit a source image with up to three ordered references on a peer GPU.",
                inputs=[
                    comfy_io.String.Input("server_url", display_name="Server", default=DEFAULT_SERVER_URL),
                    comfy_io.Int.Input("timeout_seconds", display_name="Timeout (s)", default=600, min=5, max=1800, advanced=True),
                    comfy_io.Combo.Input("remote_text_encoder", display_name="Text encoder", options=[DEFAULT_MOSS_CLIP], default=DEFAULT_MOSS_CLIP),
                    comfy_io.Combo.Input("device", display_name="Encoder device", options=["default"], default="default"),
                    comfy_io.Combo.Input("vae_name", display_name="VAE", options=[DEFAULT_MOSS_VAE], default=DEFAULT_MOSS_VAE),
                    comfy_io.String.Input("positive_prompt", display_name="Positive prompt", multiline=True, dynamic_prompts=True, default=""),
                    comfy_io.String.Input("negative_prompt", display_name="Negative prompt", multiline=True, dynamic_prompts=True, default=""),
                    comfy_io.Image.Input("image_1", display_name="Source image"),
                    comfy_io.Image.Input("image_2", display_name="Reference image 1", optional=True),
                    comfy_io.Image.Input("image_3", display_name="Reference image 2", optional=True),
                    comfy_io.Image.Input("image_4", display_name="Reference image 3", optional=True),
                ],
                outputs=[
                    comfy_io.Conditioning.Output(display_name="Positive conditioning"),
                    comfy_io.Conditioning.Output(display_name="Negative conditioning"),
                ],
            )

        @classmethod
        def validate_inputs(cls, remote_text_encoder: str, device: str, vae_name: str) -> bool | str:
            return _validate_models(remote_text_encoder, device, vae_name)

        @classmethod
        def execute(
            cls,
            server_url: str,
            timeout_seconds: int,
            remote_text_encoder: str,
            device: str,
            vae_name: str,
            positive_prompt: str,
            negative_prompt: str,
            image_1: Any,
            image_2: Any = None,
            image_3: Any = None,
            image_4: Any = None,
        ):
            result = RemoteMOSSImageEditService().run(
                positive_prompt,
                negative_prompt,
                server_url,
                timeout_seconds,
                remote_text_encoder,
                device,
                vae_name,
                unique_id=cls.hidden.unique_id if cls.hidden else None,
                image_1=image_1,
                image_2=image_2,
                image_3=image_3,
                image_4=image_4,
            )
            return comfy_io.NodeOutput(*result)

    NODE_CLASS_MAPPINGS = {"RemoteMOSSImageEdit": RemoteMOSSImageEditNode}
else:
    NODE_CLASS_MAPPINGS = {"RemoteMOSSImageEdit": RemoteMOSSImageEditService}

NODE_DISPLAY_NAME_MAPPINGS = {"RemoteMOSSImageEdit": "MOSS Image Edit 원격 인코더"}
