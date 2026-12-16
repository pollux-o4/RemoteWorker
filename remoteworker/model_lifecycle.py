"""그래프가 지정한 모델의 선택 해제와 ComfyUI 캐시 설정 어댑터."""

from __future__ import annotations

from functools import wraps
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
    from execution import PromptExecutor

    execute_async = PromptExecutor.execute_async
    current = execute_async
    while current is not None:
        if getattr(current, "_remoteworker_model_lifecycle", False):
            return
        current = getattr(current, "__wrapped__", None)

    @wraps(execute_async)
    async def execute_with_h3_cache_release(self, prompt, *args, **kwargs):
        from .model_retention import enter_prompt, failed_run, finish_prompt, report_failure

        prompt_id = kwargs.get("prompt_id", args[0] if args else None)
        requirements = []
        unresolved, reasons = True, ()
        try:
            requirements, unresolved, reasons = enter_prompt(self, prompt, prompt_id)
        except Exception as error:
            import logging

            logging.getLogger(__name__).exception("RemoteWorker pre-loader model retention failed")
            extra_data = kwargs.get("extra_data", args[1] if len(args) > 1 else {})
            return report_failure(self, failed_run(prompt_id, extra_data), prompt, error, before_execute=True)
        failure = None
        try:
            result = await execute_async(self, prompt, *args, **kwargs)
        except BaseException as error:
            failure = error
            result = None
        try:
            selected = _h3_release_clip(prompt)
            targets = {item["signature"] for item in requirements if item["node_id"] == selected[0] and item.get("signature")} if selected is not None else None
            finish_prompt(self, targets)
        except Exception as error:
            if failure is not None:
                import logging

                logging.getLogger(__name__).exception("RemoteWorker model retention failed after prompt failure")
            elif result is not None:
                report_failure(self, result, prompt, error)
        if failure is not None:
            raise failure.with_traceback(failure.__traceback__)
        return result

    execute_with_h3_cache_release._remoteworker_model_lifecycle = True
    PromptExecutor.execute_async = execute_with_h3_cache_release


def _h3_release_clip(prompt: Any) -> tuple[str, int] | None:
    if not isinstance(prompt, dict):
        return None
    h3_nodes = {"MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo"}
    clip_link = next(
        (
            node.get("inputs", {}).get("clip")
            for node in prompt.values()
            if isinstance(node, dict) and node.get("class_type") in h3_nodes and isinstance(node.get("inputs"), dict)
        ),
        None,
    )
    if not isinstance(clip_link, (list, tuple)) or len(clip_link) != 2:
        return None
    node_id, output_index = clip_link
    if not isinstance(node_id, str) or not isinstance(output_index, int) or isinstance(output_index, bool) or output_index < 0:
        return None
    loader = prompt.get(node_id)
    if not isinstance(loader, dict) or loader.get("class_type") != "CLIPLoader":
        return None
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") != "RemoteModelRelease":
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict) or inputs.get("release_cpu_cache") is not True:
            continue
        if "clip" not in inputs:
            return node_id, output_index
    return None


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
                "release_cpu_cache": ("BOOLEAN", {"default": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> float:
        return float("nan")

    def release(
        self,
        anything: Any,
        clip: Any = None,
        vae: Any = None,
        audio_vae: Any = None,
        release_cpu_cache: bool = False,
    ) -> tuple[Any]:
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
