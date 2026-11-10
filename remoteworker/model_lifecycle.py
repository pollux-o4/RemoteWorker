"""그래프가 지정한 모델의 선택 해제와 ComfyUI 캐시 설정 어댑터."""

from __future__ import annotations

from typing import Any


def configure_model_cache(args, total_ram):
    if args.cache_classic or args.cache_none or args.cache_lru > 0:
        return
    from ._native import model_cache_budgets

    args.cache_ram = list(model_cache_budgets(total_ram, args.cache_ram))


def install():
    try:
        from comfy.cli_args import args
        from comfy.model_management import total_ram
    except ImportError:
        return
    configure_model_cache(args, total_ram)


class RemoteModelRelease:
    RETURN_TYPES = ("*",)
    FUNCTION = "release"
    CATEGORY = "RemoteWorker/Memory"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {"anything": ("*",)},
            "optional": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> float:
        return float("nan")

    def release(self, anything: Any, clip: Any = None, vae: Any = None, audio_vae: Any = None) -> tuple[Any]:
        models = (("clip", clip), ("vae", vae), ("audio_vae", audio_vae))
        selected_patchers = []
        for name, model in models:
            if model is None:
                continue
            patcher = getattr(model, "patcher", None)
            if patcher is None:
                raise ValueError(f"RemoteModelRelease {name} input must expose a valid patcher")
            selected_patchers.append(patcher)

        if not selected_patchers:
            raise ValueError("RemoteModelRelease requires at least one selected model")

        from comfy.model_management import unload_model_and_clones

        for patcher in selected_patchers:
            unload_model_and_clones(patcher)
        return (anything,)


NODE_CLASS_MAPPINGS = {"RemoteModelRelease": RemoteModelRelease}
NODE_DISPLAY_NAME_MAPPINGS = {"RemoteModelRelease": "Remote Model Release"}
