from __future__ import annotations

import asyncio
import gc
import sys
import types
import unittest
import weakref
from unittest.mock import patch

import remoteworker._native


class FakeQueue:
    def __init__(self, pending=()):
        import threading

        self.mutex = threading.Lock()
        self.queue = list(pending)


class Cache:
    def __init__(self, values=(), prompt=None):
        self.cache = {key: value for key, value in values}
        self.initialized = True
        self.used_generation = {key: 1 for key in self.cache}
        self.timestamps = {key: 1 for key in self.cache}
        self.children = {key: [] for key in self.cache}
        prompt = prompt or {}
        dynprompt = types.SimpleNamespace(
            all_node_ids=lambda: prompt.keys(),
            get_node=lambda node_id: prompt[node_id],
        )
        self.cache_key_set = types.SimpleNamespace(
            get_data_key=lambda node_id: f"data:{node_id}",
            all_node_ids=lambda: prompt.keys(),
            dynprompt=dynprompt,
        )

    def _get_cache_for(self, node_id):
        return self

    def get_local(self, node_id):
        return self.cache.get(f"data:{node_id}")


class ModelPatcher:
    def __init__(self, identity, clone_base_uuid=None):
        self.model = identity
        self.model_options = {}
        self.clone_base_uuid = clone_base_uuid


class ModelWrapper:
    def __init__(self, patcher):
        self.patcher = patcher


class CachedNode:
    def __init__(self, model):
        self.loaded_model = model


class CacheEntry:
    def __init__(self, outputs):
        self.outputs = outputs


class Loader:
    RETURN_TYPES = ("CLIP",)


class VaELoader:
    RETURN_TYPES = ("VAE",)


class UnetLoader:
    RETURN_TYPES = ("MODEL",)


class ImageNode:
    RETURN_TYPES = ("IMAGE",)


class ModelPatch:
    RETURN_TYPES = ("MODEL",)


MAPPINGS = {
    "CLIPLoader": Loader,
    "VAELoader": VaELoader,
    "UNETLoader": UnetLoader,
    "MiniMaxH3ReferenceToVideo": type("Encoder", (), {"RETURN_TYPES": ("VIDEO",)}),
    "SaveImage": ImageNode,
    "ModelPatch": ModelPatch,
}


def _clip_prompt(name, encoder="MiniMaxH3ReferenceToVideo"):
    return {
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": name, "type": "minimax", "device": "default"}},
        "encoder": {"class_type": encoder, "inputs": {"clip": ["clip", 0]}},
    }


def _executor(prompt, cache_values, queue=None):
    outputs = Cache((f"data:{node_id}", entry) for node_id, entry in cache_values.items())
    outputs.cache_key_set.dynprompt = types.SimpleNamespace(
        all_node_ids=lambda: prompt.keys(),
        get_node=lambda node_id: prompt[node_id],
    )
    outputs.cache_key_set.all_node_ids = lambda: prompt.keys()
    object_values = {}
    for node_id, entry in cache_values.items():
        values = getattr(entry, "outputs", ())
        model = next(
            (value for part in values for value in (part if isinstance(part, (list, tuple)) else (part,)) if getattr(value, "patcher", None) is not None), None
        )
        if model is not None:
            object_values[f"data:{node_id}"] = model
    objects = Cache(object_values.items())
    objects.cache_key_set.dynprompt = outputs.cache_key_set.dynprompt
    objects.cache_key_set.all_node_ids = lambda: prompt.keys()

    class Executor:
        pass

    executor = Executor()
    executor.caches = types.SimpleNamespace(outputs=outputs, objects=objects)
    executor.prompt_model_tracker = types.SimpleNamespace(models={})
    executor._remoteworker_host = None
    executor.server = types.SimpleNamespace(prompt_queue=queue) if queue is not None else None
    executor.success = True
    executor.status_messages = []
    executor.add_message = lambda *args, **kwargs: None
    return executor


class ModelRequirementTests(unittest.TestCase):
    def test_signatures_use_actual_loader_selection_and_resolve_model_links(self):
        from remoteworker.model_requirements import graph_model_requirements

        first = _clip_prompt("qwen-clip.safetensors")
        same = {**first, "different_id": first["clip"]}
        changed = _clip_prompt("h3-clip.safetensors")
        first_requirements, unknown, reasons = graph_model_requirements(first, MAPPINGS)
        same_requirements, _, _ = graph_model_requirements(same, MAPPINGS)
        changed_requirements, _, _ = graph_model_requirements(changed, MAPPINGS)

        self.assertFalse(unknown)
        self.assertEqual((), reasons)
        self.assertEqual(first_requirements[0]["signature"], same_requirements[0]["signature"])
        self.assertNotEqual(first_requirements[0]["signature"], changed_requirements[0]["signature"])

    def test_unresolved_model_class_is_marked_for_conservative_retention(self):
        from remoteworker.model_requirements import graph_model_requirements

        prompt = {"clip": {"class_type": "CustomLoader", "inputs": {"model": "unknown"}}}
        requirements, unknown, reasons = graph_model_requirements(prompt, {})
        self.assertTrue(unknown)
        self.assertEqual([], requirements)
        self.assertIn("unknown_model_class:CustomLoader", reasons)

    def test_non_json_dynamic_selection_is_unresolved_and_patch_chain_stays_compact(self):
        from remoteworker.model_requirements import graph_model_requirements

        prompt = {"base": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen.safetensors"}}}
        classes = dict(MAPPINGS)
        classes["UNETLoader"] = type("UnresolvedLoader", (), {"RETURN_TYPES": ("MODEL",)})
        prompt["base"]["inputs"]["unet_name"] = object()
        requirements, unknown, reasons = graph_model_requirements(prompt, classes)
        self.assertTrue(unknown)
        self.assertIsNone(requirements[0]["signature"])
        self.assertIn("non_json_selection:UNETLoader", reasons)

        chain = {"base": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen.safetensors"}}}
        for index in range(64):
            chain[f"patch{index}"] = {"class_type": "ModelPatch", "inputs": {"model": ["base" if index == 0 else f"patch{index - 1}", 0], "amount": index}}
        requirements, unknown, _ = graph_model_requirements(chain, MAPPINGS)
        self.assertFalse(unknown)
        self.assertEqual(64, len(requirements[-1]["signature"]))


class NativeModelPlanTests(unittest.TestCase):
    def test_native_planner_preserves_exact_selection_deep_clone_and_unresolved(self):
        candidates = [
            {"key": "old-clip", "signature": "clip:qwen", "lineage": ["patcher:1"], "unresolved": False, "eligible": True},
            {"key": "deep-clone", "signature": "unet:qwen", "lineage": ["clone:shared"], "unresolved": False, "eligible": True},
            {"key": "unresolved", "signature": None, "lineage": [], "unresolved": True, "eligible": True},
            {"key": "idle-vae", "signature": "vae:qwen", "lineage": ["patcher:2"], "unresolved": False, "eligible": True},
            {"key": "current-model", "signature": "current:model", "lineage": ["patcher:3"], "unresolved": False, "eligible": True},
            {"key": "next-model", "signature": "next:model", "lineage": ["patcher:4"], "unresolved": False, "eligible": True},
        ]
        plan = remoteworker._native.plan_model_evictions(
            candidates,
            ["current:model"],
            ["clip:qwen"],
            ["next:model"],
            ["clone:shared"],
        )
        self.assertEqual(["idle-vae"], plan["retired"])
        self.assertIn("clone:shared", plan["preserved_lineage"])


class ModelRetentionTests(unittest.TestCase):
    def setUp(self):
        from remoteworker import model_retention

        model_retention.model_cache._executors.clear()
        model_retention._active.clear()
        model_retention.model_cache._owners.clear()

    def _mock_comfy(self):
        manager = types.ModuleType("comfy.model_management")
        manager.unload_model_and_clones = lambda patcher: None
        manager.cleanup_models_gc = lambda: None
        manager.soft_empty_cache = lambda: None
        comfy = types.ModuleType("comfy")
        comfy.model_management = manager
        return {"comfy": comfy, "comfy.model_management": manager}

    def test_qwen_cache_entries_from_idle_executors_drop_before_h3_loader(self):
        from remoteworker.model_cache import snapshot
        from remoteworker.model_retention import enter_prompt

        selections = {
            "clip": ("qwen-clip.safetensors", "CLIPLoader", "CLIP"),
            "vae": ("qwen-vae.safetensors", "VAELoader", "VAE"),
            "unet": ("qwen-unet.safetensors", "UNETLoader", "MODEL"),
        }
        prompt = {}
        entries = {}
        refs = []
        for node_id, (name, class_type, _) in selections.items():
            prompt[node_id] = {
                "class_type": class_type,
                "inputs": {"clip_name" if class_type == "CLIPLoader" else "vae_name" if class_type == "VAELoader" else "unet_name": name},
            }
            patcher = ModelPatcher(object())
            wrapper = ModelWrapper(patcher)
            wrapper.cycle = wrapper
            refs.extend((weakref.ref(wrapper), weakref.ref(patcher)))
            entries[node_id] = CacheEntry([[wrapper]])
        prompt["image"] = {"class_type": "SaveImage", "inputs": {}}
        entries["image"] = CacheEntry([[object()]])
        old = _executor(prompt, entries)
        old.caches.objects.cache["data:clip"] = CachedNode(entries["clip"].outputs[0][0])
        old._remoteworker_host = types.SimpleNamespace(entry=types.SimpleNamespace(nodes=types.SimpleNamespace(NODE_CLASS_MAPPINGS=MAPPINGS)))
        current_prompt = _clip_prompt("h3-clip.safetensors")
        current = _executor(current_prompt, {})
        current._remoteworker_host = old._remoteworker_host
        objects = self._mock_comfy()
        for key in ("CLIPLoader", "VAELoader", "UNETLoader"):
            MAPPINGS[key].RETURN_TYPES = (selections[{"CLIPLoader": "clip", "VAELoader": "vae", "UNETLoader": "unet"}[key]][2],)

        with patch.dict(sys.modules, objects):
            snapshot(old)
            del wrapper, patcher, entries
            enter_prompt(current, current_prompt, "h3-job")
            gc.collect()

        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual({"data:image"}, set(old.caches.outputs.cache))
        self.assertIn("data:image", old.caches.outputs.used_generation)
        self.assertIn("data:image", old.caches.outputs.timestamps)
        self.assertIn("data:image", old.caches.outputs.children)
        self.assertEqual({}, old.caches.objects.cache)
        self.assertEqual({}, old.caches.objects.used_generation)
        self.assertEqual({}, old.caches.objects.timestamps)
        self.assertEqual({}, old.caches.objects.children)

    def test_pending_exact_model_and_suspended_clone_lineage_are_protected(self):
        from remoteworker.model_cache import snapshot
        from remoteworker.model_retention import enter_prompt

        old_prompt = _clip_prompt("same-clip.safetensors")
        patcher = ModelPatcher(object(), "deep-clone-base")
        wrapper = ModelWrapper(patcher)
        old = _executor(old_prompt, {"clip": CacheEntry([[wrapper]])})
        old._remoteworker_host = types.SimpleNamespace(entry=types.SimpleNamespace(nodes=types.SimpleNamespace(NODE_CLASS_MAPPINGS=MAPPINGS)))
        pending = _clip_prompt("same-clip.safetensors")
        current_prompt = _clip_prompt("new-clip.safetensors")
        queue = FakeQueue(
            [
                (10, "lower-priority", _clip_prompt("unrelated.safetensors"), {}, {}, {}),
                (0, "queued", pending, {}, {}, {}),
            ]
        )
        current = _executor(current_prompt, {}, queue)
        current._remoteworker_host = old._remoteworker_host
        with patch.dict(sys.modules, self._mock_comfy()):
            snapshot(old)
            enter_prompt(current, current_prompt, "h3-job")

        self.assertIn("data:clip", old.caches.outputs.cache)

    def test_suspended_graph_signature_protects_model_without_tracker_reference(self):
        from remoteworker.model_cache import snapshot
        from remoteworker.model_requirements import graph_model_requirements
        from remoteworker.model_retention import _active, enter_prompt

        old_prompt = _clip_prompt("same-clip.safetensors")
        wrapper = ModelWrapper(ModelPatcher(object()))
        old = _executor(old_prompt, {"clip": CacheEntry([[wrapper]])})
        old._remoteworker_host = types.SimpleNamespace(entry=types.SimpleNamespace(nodes=types.SimpleNamespace(NODE_CLASS_MAPPINGS=MAPPINGS)))
        suspended = _executor(old_prompt, {})
        suspended._remoteworker_host = old._remoteworker_host
        _active[suspended] = (graph_model_requirements(old_prompt, MAPPINGS)[0], False, ())
        current_prompt = _clip_prompt("new-clip.safetensors")
        current = _executor(current_prompt, {})
        current._remoteworker_host = old._remoteworker_host
        with patch.dict(sys.modules, self._mock_comfy()):
            snapshot(old)
            enter_prompt(current, current_prompt, "new")

        self.assertIn("data:clip", old.caches.outputs.cache)

    def test_suspended_deep_clone_uuid_protects_model_with_different_patcher_and_weights(self):
        from remoteworker.model_cache import snapshot
        from remoteworker.model_retention import _active, enter_prompt

        old_prompt = _clip_prompt("same-clip.safetensors")
        wrapper = ModelWrapper(ModelPatcher(object(), "deep-clone-base"))
        old = _executor(old_prompt, {"clip": CacheEntry([[wrapper]])})
        old._remoteworker_host = types.SimpleNamespace(entry=types.SimpleNamespace(nodes=types.SimpleNamespace(NODE_CLASS_MAPPINGS=MAPPINGS)))
        current_prompt = _clip_prompt("new-clip.safetensors")
        current = _executor(current_prompt, {})
        current._remoteworker_host = old._remoteworker_host
        suspended = _executor({}, {})
        suspended.prompt_model_tracker.models["model"] = ModelWrapper(ModelPatcher(object(), "deep-clone-base"))
        _active[suspended] = ([], False, ())
        with patch.dict(sys.modules, self._mock_comfy()):
            snapshot(old)
            enter_prompt(current, current_prompt, "h3-job")

        self.assertIn("data:clip", old.caches.outputs.cache)

    def test_unused_wrapper_cache_misses_without_unloading_shared_base_clone(self):
        from remoteworker.model_retention import enter_prompt

        old_prompt = {
            "base": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen-unet.safetensors"}},
            "wrapper": {"class_type": "ModelPatch", "inputs": {"model": ["base", 0], "strength": 0.5}},
        }
        base = ModelWrapper(ModelPatcher(object(), "same-clone"))
        wrapper = ModelWrapper(ModelPatcher(object(), "same-clone"))
        executor = _executor(old_prompt, {"base": CacheEntry([[base]]), "wrapper": CacheEntry([[wrapper]])})
        executor._remoteworker_host = types.SimpleNamespace(entry=types.SimpleNamespace(nodes=types.SimpleNamespace(NODE_CLASS_MAPPINGS=MAPPINGS)))
        current_prompt = {"base": old_prompt["base"]}
        unloaded = []
        manager = types.ModuleType("comfy.model_management")
        manager.unload_model_and_clones = lambda patcher: unloaded.append(weakref.ref(patcher))
        manager.cleanup_models_gc = lambda: None
        manager.soft_empty_cache = lambda: None
        comfy = types.ModuleType("comfy")
        comfy.model_management = manager

        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": manager}):
            enter_prompt(executor, current_prompt, "next-base")

        self.assertIn("data:base", executor.caches.outputs.cache)
        self.assertNotIn("data:wrapper", executor.caches.outputs.cache)
        self.assertIn("data:base", executor.caches.objects.cache)
        self.assertNotIn("data:wrapper", executor.caches.objects.cache)
        self.assertEqual([], unloaded)

    def test_h3_exit_drops_only_selected_clip_and_preserves_pending_same_clip(self):
        from remoteworker.model_requirements import graph_model_requirements
        from remoteworker.model_retention import finish_prompt

        prompt = _clip_prompt("h3-clip.safetensors")
        wrapper = ModelWrapper(ModelPatcher(object()))
        executor = _executor(prompt, {"clip": CacheEntry([[wrapper]])}, FakeQueue([(0, "next", prompt, {}, {}, {})]))
        executor._remoteworker_host = types.SimpleNamespace(entry=types.SimpleNamespace(nodes=types.SimpleNamespace(NODE_CLASS_MAPPINGS=MAPPINGS)))
        signature = graph_model_requirements(prompt, MAPPINGS)[0][0]["signature"]
        with patch.dict(sys.modules, self._mock_comfy()):
            finish_prompt(executor, {signature})
        self.assertIn("data:clip", executor.caches.outputs.cache)

    def test_h3_exit_releases_selected_model_and_keeps_vae_and_result_cache_metadata(self):
        from remoteworker.model_requirements import graph_model_requirements
        from remoteworker.model_retention import finish_prompt

        prompt = {
            "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "h3-clip.safetensors", "type": "minimax"}},
            "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "shared-vae.safetensors"}},
            "save": {"class_type": "SaveImage", "inputs": {}},
        }
        clip = ModelWrapper(ModelPatcher(object(), "shared-h3-lineage"))
        vae = ModelWrapper(ModelPatcher(object(), "shared-h3-lineage"))
        executor = _executor(
            prompt,
            {
                "clip": CacheEntry([[clip]]),
                "vae": CacheEntry([[vae]]),
                "save": CacheEntry([[object()]]),
            },
        )
        executor._remoteworker_host = types.SimpleNamespace(entry=types.SimpleNamespace(nodes=types.SimpleNamespace(NODE_CLASS_MAPPINGS=MAPPINGS)))
        signatures = graph_model_requirements(prompt, MAPPINGS)[0]
        clip_signature = next(item["signature"] for item in signatures if item["node_id"] == "clip")
        comfy_modules = self._mock_comfy()
        unloaded = []
        comfy_modules["comfy.model_management"].unload_model_and_clones = lambda patcher: unloaded.append(patcher)
        with patch.dict(sys.modules, comfy_modules):
            finish_prompt(executor, {clip_signature})

        self.assertNotIn("data:clip", executor.caches.outputs.cache)
        self.assertNotIn("data:clip", executor.caches.outputs.used_generation)
        self.assertNotIn("data:clip", executor.caches.outputs.timestamps)
        self.assertNotIn("data:clip", executor.caches.outputs.children)
        self.assertIn("data:vae", executor.caches.outputs.cache)
        self.assertIn("data:save", executor.caches.outputs.cache)
        self.assertIn("data:vae", executor.caches.outputs.used_generation)
        self.assertIn("data:save", executor.caches.outputs.timestamps)
        self.assertEqual([], unloaded)

    def test_unknown_pending_graph_prevents_guessed_model_eviction(self):
        from remoteworker.model_retention import _queue_head

        executor = _executor({}, {}, FakeQueue([(0, "queued", {"unknown": "shape"})]))
        self.assertEqual(({"unknown": "shape"}, False), _queue_head(executor))

    def test_failed_entry_releases_active_lease(self):
        from remoteworker import model_retention

        executor = _executor(_clip_prompt("qwen.safetensors"), {})
        with patch.object(model_retention, "_evict", side_effect=RuntimeError("planner failed")):
            with self.assertRaisesRegex(RuntimeError, "planner failed"):
                model_retention.enter_prompt(executor, _clip_prompt("qwen.safetensors"), "failed")
        self.assertNotIn(executor, model_retention._active)
        self.assertIsNone(executor._remoteworker_current_prompt_id)

    def test_post_execution_cleanup_failure_keeps_saved_outputs(self):
        from remoteworker.model_retention import report_failure

        executor = _executor({}, {})
        executor.history_result = {"outputs": {"saved": {"filename": "conditioning/latent.cond"}}}
        report_failure(executor, {}, "job", RuntimeError("cleanup failed"))
        self.assertFalse(executor.success)
        self.assertEqual({"outputs": {"saved": {"filename": "conditioning/latent.cond"}}}, executor.history_result)

    def test_pre_loader_retention_failure_marks_prompt_failed_and_next_prompt_runs(self):
        from remoteworker import model_lifecycle, model_retention

        calls = []

        class Executor:
            success = True
            status_messages = [("execution_success", {})]
            outputs = {"previous-job": "stale"}
            history_result = {"outputs": {"previous-job": {"text": "private prior result"}}}
            server = types.SimpleNamespace(last_prompt_id="previous", last_node_id="save", client_id="old-client", workflow_metadata={"old": True})

            async def execute_async(self, prompt, prompt_id, extra_data=None, execute_outputs=None):
                calls.append(prompt_id)
                return prompt_id

            def add_message(self, event, data, broadcast):
                self.status_messages.append((event, data))

        execution = types.ModuleType("execution")
        execution.PromptExecutor = Executor
        manager = types.ModuleType("comfy.model_management")
        manager.total_ram = 32768
        comfy = types.ModuleType("comfy")
        comfy.model_management = manager
        cli_args = types.ModuleType("comfy.cli_args")
        cli_args.args = types.SimpleNamespace(cache_classic=False, cache_none=False, cache_lru=0, cache_ram=[])
        comfy.cli_args = cli_args
        prompt = {"out": {"class_type": "SaveImage", "inputs": {}}}
        executor = Executor()
        with (
            patch.object(model_retention, "enter_prompt", side_effect=[RuntimeError("cache eviction failed"), ([], False, ())]),
            patch.object(model_retention, "finish_prompt"),
            patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": manager, "comfy.cli_args": cli_args, "execution": execution}),
        ):
            model_lifecycle.install()
            self.assertTrue(getattr(Executor.execute_async, "_remoteworker_model_lifecycle", False))
            with self.assertLogs("remoteworker.model_lifecycle", level="ERROR"):
                self.assertIsNone(asyncio.run(executor.execute_async(prompt, "failed")))
            self.assertFalse(executor.success)
            self.assertEqual(["execution_start", "execution_error"], [message[0] for message in executor.status_messages])
            self.assertEqual({}, executor.outputs)
            self.assertEqual({"outputs": {}}, executor.history_result)
            self.assertEqual("failed", executor.server.last_prompt_id)
            self.assertIsNone(executor.server.last_node_id)
            self.assertIsNone(executor.server.client_id)
            self.assertEqual({}, executor.server.workflow_metadata)
            executor.success = True
            self.assertEqual("next", asyncio.run(executor.execute_async(prompt, "next")))
        self.assertEqual(["next"], calls)
