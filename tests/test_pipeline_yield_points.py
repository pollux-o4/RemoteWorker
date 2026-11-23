"""Only native sampler safe points may hand off CPU image completion."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from remoteworker.pipeline.yield_points import YieldPoints


class PipelineYieldPoints(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.calls = []
        self.context = SimpleNamespace(prompt_id="A", node_id="sampler")
        self.graph = {
            "sampler": {"class_type": "KSampler", "inputs": {}},
            "decode": {"class_type": "RemoteVAEDecode", "inputs": {}},
            "crop": {"class_type": "ImageCrop", "inputs": {"image": ["decode", 0], "width": 64, "height": 64, "x": 0, "y": 0}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["crop", 0], "filename_prefix": "Lumen"}},
        }
        self.dynprompt = SimpleNamespace(get_node=self.graph.__getitem__)
        self.nodes = SimpleNamespace(__file__=str(self.root / "nodes.py"))
        for name in ("KSampler", "KSamplerAdvanced", "SaveImage", "PreviewImage"):
            setattr(self.nodes, name, type(name, (), {}))
        crop = ModuleType("comfy_extras.nodes_images")
        crop.__file__ = str(self.root / "comfy_extras/nodes_images.py")
        crop.ImageCrop = type("ImageCrop", (), {"__module__": crop.__name__})
        self.nodes.NODE_CLASS_MAPPINGS = {name: getattr(self.nodes, name) for name in ("KSampler", "KSamplerAdvanced", "SaveImage", "PreviewImage")}
        self.nodes.NODE_CLASS_MAPPINGS["ImageCrop"] = crop.ImageCrop
        comfy = ModuleType("comfy")
        comfy.model_management = ModuleType("comfy.model_management")
        comfy.model_management.DISABLE_SMART_MEMORY = False
        comfy.model_management.synchronize = lambda: self.calls.append("synchronize")
        comfy.utils = ModuleType("comfy.utils")
        comfy.utils.PROGRESS_BAR_HOOK = lambda *args, **kwargs: self.calls.append(("progress", args, kwargs))
        comfy.utils.set_progress_bar_global_hook = lambda hook: setattr(comfy.utils, "PROGRESS_BAR_HOOK", hook)
        execution = ModuleType("comfy_execution")
        execution.progress = ModuleType("comfy_execution.progress")
        execution.progress.global_progress_registry = SimpleNamespace(dynprompt=self.dynprompt)
        execution.utils = ModuleType("comfy_execution.utils")
        execution.utils.get_executing_context = lambda: self.context
        modules = {
            "comfy": comfy,
            "comfy.model_management": comfy.model_management,
            "comfy.utils": comfy.utils,
            "comfy_execution": execution,
            "comfy_execution.progress": execution.progress,
            "comfy_execution.utils": execution.utils,
            crop.__name__: crop,
        }
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, modules).start()
        self.utils = comfy.utils
        self.crop_module = crop
        self.sync = comfy.model_management.synchronize
        self.slots = SimpleNamespace(
            thread=SimpleNamespace(job=SimpleNamespace(prompt_id="A", cpu_tail=False)),
            checkpoint=lambda sync: self.calls.append(("checkpoint", sync)),
        )
        self.points = YieldPoints(self.slots, SimpleNamespace(nodes=self.nodes))

    def install_and_tick(self):
        self.points.install()
        self.utils.PROGRESS_BAR_HOOK(3, 25, None, node_id="sampler")

    def mark(self, result):
        job = SimpleNamespace(cpu_tail=False)
        self.points.mark(job, self.dynprompt, "decode", result, ["save"])
        return job.cpu_tail

    def test_original_progress_is_preserved_before_native_sampler_checkpoint(self):
        self.install_and_tick()
        self.assertEqual(self.calls, [("progress", (3, 25, None), {"node_id": "sampler"}), ("checkpoint", self.sync)])
        self.assertIs(self.points.allowed["ImageCrop"], self.crop_module.ImageCrop)

    def test_disabled_smart_memory_keeps_progress_without_checkpoint(self):
        sys.modules["comfy.model_management"].DISABLE_SMART_MEMORY = True
        self.install_and_tick()
        self.assertEqual(self.calls, [("progress", (3, 25, None), {"node_id": "sampler"})])

    def test_invalid_results_clear_previous_cpu_tail_admission(self):
        self.points.install()
        job = SimpleNamespace(cpu_tail=True)
        for result in ({}, (), None, {"result": "invalid"}):
            with self.subTest(result=result):
                job.cpu_tail = True
                self.points.mark(job, self.dynprompt, "decode", result, ["save"])
                self.assertFalse(job.cpu_tail)

    def test_advanced_native_sampler_is_also_eligible(self):
        self.graph["sampler"]["class_type"] = "KSamplerAdvanced"
        self.install_and_tick()
        self.assertEqual(self.calls[-1], ("checkpoint", self.sync))

    def test_custom_sampler_override_does_not_checkpoint(self):
        self.nodes.NODE_CLASS_MAPPINGS["KSampler"] = type("KSampler", (), {})
        self.install_and_tick()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][0], "progress")

    def test_other_prompt_or_missing_context_or_job_does_not_checkpoint(self):
        self.points.install()
        for context, job in (
            (SimpleNamespace(prompt_id="other", node_id="sampler"), SimpleNamespace(prompt_id="A")),
            (None, SimpleNamespace(prompt_id="A")),
            (SimpleNamespace(prompt_id="A", node_id="sampler"), None),
        ):
            with self.subTest(context=context, job=job):
                self.calls.clear()
                self.context = context
                self.slots.thread.job = job
                self.utils.PROGRESS_BAR_HOOK(1, 25)
                self.assertEqual(self.calls, [("progress", (1, 25), {})])

    def test_non_sampler_node_keeps_progress_without_checkpoint(self):
        self.context.node_id = "save"
        self.install_and_tick()
        self.assertEqual(len(self.calls), 1)

    def test_cpu_4d_image_marks_native_tail_for_tuple_or_dict_result(self):
        self.points.install()
        image = SimpleNamespace(device=SimpleNamespace(type="cpu"), ndim=4)
        self.assertTrue(self.mark((image, None)))
        self.assertTrue(self.mark({"result": [image, None]}))

    def test_gpu_wrong_shape_and_invalid_results_are_rejected(self):
        self.points.install()
        for result in (
            (SimpleNamespace(device=SimpleNamespace(type="cuda"), ndim=4),),
            (SimpleNamespace(device=SimpleNamespace(type="cpu"), ndim=3),),
            (object(),),
            {},
            (),
            None,
            {"result": "invalid"},
        ):
            with self.subTest(result=result):
                self.assertFalse(self.mark(result))

    def test_native_identity_and_crop_source_are_required(self):
        image = SimpleNamespace(device=SimpleNamespace(type="cpu"), ndim=4)
        self.points.install()
        self.nodes.NODE_CLASS_MAPPINGS["SaveImage"] = type("SaveImage", (), {})
        self.assertFalse(self.mark((image,)))
        self.nodes.NODE_CLASS_MAPPINGS["SaveImage"] = self.nodes.SaveImage
        self.crop_module.__file__ = str(self.root / "custom_nodes/nodes_images.py")
        self.points.install()
        self.assertNotIn("ImageCrop", self.points.allowed)
        self.assertFalse(self.mark((image,)))

    def test_missing_progress_hook_does_not_install_checkpoint(self):
        self.utils.PROGRESS_BAR_HOOK = None
        self.points.install()
        self.assertIsNone(self.utils.PROGRESS_BAR_HOOK)


if __name__ == "__main__":
    unittest.main()
