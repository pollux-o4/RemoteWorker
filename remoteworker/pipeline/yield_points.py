"""Comfy sampling checkpoints and native CPU-tail admission."""

import sys
from functools import wraps
from pathlib import Path

from .. import _native


class YieldPoints:
    def __init__(self, slots, entry):
        self.slots, self.entry = slots, entry
        self.allowed = {}

    def install(self):
        import comfy.model_management as models
        import comfy.utils as utils
        import comfy_execution.progress as progress
        from comfy_execution.utils import get_executing_context

        nodes = self.entry.nodes
        self.allowed = {"SaveImage": nodes.SaveImage, "PreviewImage": nodes.PreviewImage}
        crop = nodes.NODE_CLASS_MAPPINGS.get("ImageCrop")
        module = sys.modules.get(getattr(crop, "__module__", ""))
        expected = Path(nodes.__file__).resolve().parent / "comfy_extras/nodes_images.py"
        if module is not None and Path(module.__file__).resolve() == expected and getattr(module, "ImageCrop", None) is crop:
            self.allowed["ImageCrop"] = crop
        # shortcut: 사용자 정의 샘플러·영상 tail은 기존 순서 유지, 안전한 체크포인트·CPU 종료 계약 제공 시 확장.
        samplers = {"KSampler": nodes.KSampler, "KSamplerAdvanced": nodes.KSamplerAdvanced}
        original = utils.PROGRESS_BAR_HOOK
        if not callable(original):
            return

        @wraps(original)
        def checkpoint(*args, **kwargs):
            original(*args, **kwargs)
            job = getattr(self.slots.thread, "job", None)
            if job is None or models.DISABLE_SMART_MEMORY:
                return
            context = get_executing_context()
            if context is None or context.prompt_id != job.prompt_id:
                return
            node = progress.global_progress_registry.dynprompt.get_node(context.node_id)
            name = node.get("class_type")
            if name in samplers and nodes.NODE_CLASS_MAPPINGS.get(name) is samplers[name]:
                self.slots.checkpoint(models.synchronize)

        self.hook = checkpoint
        utils.set_progress_bar_global_hook(checkpoint)

    def mark(self, job, dynprompt, decoder, result, outputs):
        job.cpu_tail = False
        values = result.get("result", ()) if isinstance(result, dict) else result
        if not isinstance(values, (list, tuple)) or not values:
            return
        image = values[0]
        cpu_image = getattr(getattr(image, "device", None), "type", None) == "cpu" and getattr(image, "ndim", None) == 4
        job.cpu_tail = cpu_image and _native.pipeline_cpu_tail(self.entry.nodes.NODE_CLASS_MAPPINGS, self.allowed, dynprompt, decoder, outputs)
