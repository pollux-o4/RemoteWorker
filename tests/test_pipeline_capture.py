"""Sampler handoff retains live models and restores the paused prompt's globals."""

import sys
import threading
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from remoteworker.pipeline.host import ComfyHost


class PipelineCapture(unittest.TestCase):
    def setUp(self):
        self.memory = ModuleType("comfy.memory_management")
        self.ram_callback = object()
        self.memory.extra_ram_release_callback = self.ram_callback
        self.memory.RAM_CACHE_HEADROOM = 4096

        def set_ram(callback, headroom):
            self.memory.extra_ram_release_callback = callback
            self.memory.RAM_CACHE_HEADROOM = headroom

        self.memory.set_ram_cache_release_state = set_ram
        self.models = ModuleType("comfy.model_management")
        self.models.interrupt_current_processing = Mock()
        self.progress = ModuleType("comfy_execution.progress")
        self.registry = object()
        self.progress.global_progress_registry = self.registry
        self.builder = SimpleNamespace(_default_prefix_root="B", _default_prefix_call_index=2, _default_prefix_graph_index=3)

        def set_prefix(root, call, graph):
            self.builder._default_prefix_root = root
            self.builder._default_prefix_call_index = call
            self.builder._default_prefix_graph_index = graph

        self.builder.set_default_prefix = set_prefix
        graph_utils = ModuleType("comfy_execution.graph_utils")
        graph_utils.GraphBuilder = self.builder
        comfy = ModuleType("comfy")
        comfy.memory_management, comfy.model_management = self.memory, self.models
        execution = ModuleType("comfy_execution")
        execution.progress, execution.graph_utils = self.progress, graph_utils
        modules = {
            "comfy": comfy,
            "comfy.memory_management": self.memory,
            "comfy.model_management": self.models,
            "comfy_execution": execution,
            "comfy_execution.progress": self.progress,
            "comfy_execution.graph_utils": graph_utils,
        }
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, modules).start()
        self.model = SimpleNamespace(set_in_use_by_current_prompt=Mock())
        self.tracker = SimpleNamespace(models={"model-B": self.model})

        def end():
            for model in self.tracker.models.values():
                model.set_in_use_by_current_prompt(False)
            self.tracker.models.clear()

        self.tracker.end = Mock(side_effect=end)
        self.executor = SimpleNamespace(prompt_model_tracker=self.tracker)
        self.job = SimpleNamespace(prompt_id="B", executor=self.executor, cancel=threading.Event())
        self.host = ComfyHost.__new__(ComfyHost)
        self.host.entry = SimpleNamespace(args=SimpleNamespace(preview_method="latent2rgb"))
        self.host.server = SimpleNamespace(client_id="client-B", last_node_id="sampler-B", last_prompt_id="B", workflow_metadata={"owner": "B"})
        self.host.share_models = Mock()

    def test_sampler_capture_keeps_model_protection_and_references(self):
        saved = self.host.capture_yield(self.job)
        self.tracker.end.assert_not_called()
        self.model.set_in_use_by_current_prompt.assert_not_called()
        self.assertEqual(self.tracker.models, {"model-B": self.model})
        self.assertIs(saved["models"]["model-B"], self.model)
        self.assertIsNot(saved["models"], self.tracker.models)
        self.host.share_models.assert_called_once_with(self.executor)
        self.assertIsNone(self.memory.extra_ram_release_callback)
        self.assertEqual(self.memory.RAM_CACHE_HEADROOM, 0)

    def test_regular_remote_capture_releases_models_but_keeps_restore_snapshot(self):
        saved = self.host.capture(self.job)
        self.tracker.end.assert_called_once_with()
        self.model.set_in_use_by_current_prompt.assert_called_once_with(False)
        self.assertEqual(self.tracker.models, {})
        self.assertIs(saved["models"]["model-B"], self.model)

    def test_paused_sampler_context_and_model_protection_are_restored(self):
        saved = self.host.capture_yield(self.job)
        self.host.server.client_id = "client-A"
        self.host.server.last_node_id = "save-A"
        self.host.server.last_prompt_id = "A"
        self.host.server.workflow_metadata = {"owner": "A"}
        self.progress.global_progress_registry = object()
        self.memory.set_ram_cache_release_state(object(), 17)
        self.host.entry.args.preview_method = "none"
        self.builder.set_default_prefix("A", 9, 10)
        self.tracker.models = {}
        self.job.cancel.set()
        self.host.restore(self.job, saved)
        self.assertEqual(
            vars(self.host.server), {"client_id": "client-B", "last_node_id": "sampler-B", "last_prompt_id": "B", "workflow_metadata": {"owner": "B"}}
        )
        self.assertIs(self.progress.global_progress_registry, self.registry)
        self.assertIs(self.memory.extra_ram_release_callback, self.ram_callback)
        self.assertEqual(self.memory.RAM_CACHE_HEADROOM, 4096)
        self.assertEqual(self.host.entry.args.preview_method, "latent2rgb")
        self.assertEqual((self.builder._default_prefix_root, self.builder._default_prefix_call_index, self.builder._default_prefix_graph_index), ("B", 2, 3))
        self.assertEqual(self.tracker.models, {"model-B": self.model})
        self.model.set_in_use_by_current_prompt.assert_called_once_with(True)
        self.models.interrupt_current_processing.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
