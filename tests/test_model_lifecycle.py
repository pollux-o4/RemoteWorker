from __future__ import annotations

import gc
import sys
import types
import unittest
import weakref
from unittest.mock import Mock, patch


class ModelCachePolicyTests(unittest.TestCase):
    def test_default_preserves_inactive_models_until_actual_ram_pressure(self):
        from remoteworker.model_lifecycle import configure_model_cache

        args = types.SimpleNamespace(cache_classic=False, cache_none=False, cache_lru=0, cache_ram=[])
        configure_model_cache(args, 32768)
        self.assertEqual([3.2, 3.2], args.cache_ram)
        args.cache_ram = [4.0]
        configure_model_cache(args, 32768)
        self.assertEqual([4.0, 4.0], args.cache_ram)
        args.cache_ram = [4.0, 8.0]
        configure_model_cache(args, 32768)
        self.assertEqual([4.0, 8.0], args.cache_ram)

    def test_explicit_alternative_cache_modes_are_unchanged(self):
        from remoteworker.model_lifecycle import configure_model_cache

        for flag in ("cache_classic", "cache_none", "cache_lru"):
            args = types.SimpleNamespace(cache_classic=False, cache_none=False, cache_lru=0, cache_ram=[])
            setattr(args, flag, 1)
            configure_model_cache(args, 32768)
            self.assertEqual([], args.cache_ram)


class RemoteModelReleaseTests(unittest.TestCase):
    def setUp(self):
        from remoteworker.model_lifecycle import RemoteModelRelease

        self.node = RemoteModelRelease()

    def test_registered_node_has_typed_optional_model_inputs(self):
        schema = self.node.INPUT_TYPES()
        self.assertEqual(("*",), schema["required"]["anything"])
        self.assertEqual(("CLIP",), schema["optional"]["clip"])
        self.assertEqual(("VAE",), schema["optional"]["vae"])
        self.assertEqual(("VAE",), schema["optional"]["audio_vae"])
        self.assertEqual(("BOOLEAN", {"default": False}), schema["optional"]["release_cpu_cache"])
        self.assertEqual(("*",), self.node.RETURN_TYPES)
        self.assertTrue(self.node.OUTPUT_NODE)
        self.assertEqual("release", self.node.FUNCTION)
        self.assertEqual("RemoteWorker/Memory", self.node.CATEGORY)
        self.assertTrue(self.node.IS_CHANGED() != self.node.IS_CHANGED())

    def test_policy_default_is_keep_and_schema_uses_shared_default(self):
        from remoteworker.core.protocol import DEFAULT_PEER_MEMORY_POLICY
        from remoteworker.vae.schema import memory_input

        self.assertEqual("keep", DEFAULT_PEER_MEMORY_POLICY)
        options, config = memory_input()
        self.assertEqual(["release_after_result", "keep"], options)
        self.assertEqual("keep", config["default"])

    def test_release_unloads_only_selected_patchers_and_returns_passthrough(self):
        unload = Mock()
        manager = types.ModuleType("comfy.model_management")
        manager.unload_model_and_clones = unload
        comfy = types.ModuleType("comfy")
        comfy.model_management = manager
        passthrough = object()
        clip_patcher, vae_patcher, audio_vae_patcher = object(), object(), object()

        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": manager}):
            result = self.node.release(
                anything=passthrough,
                clip=types.SimpleNamespace(patcher=clip_patcher),
                vae=types.SimpleNamespace(patcher=vae_patcher),
                audio_vae=types.SimpleNamespace(patcher=audio_vae_patcher),
            )

        self.assertEqual((passthrough,), result)
        self.assertEqual(
            [((clip_patcher,), {}), ((vae_patcher,), {}), ((audio_vae_patcher,), {})],
            [(call.args, call.kwargs) for call in unload.call_args_list],
        )

    def test_release_accepts_vae_only_and_rejects_empty_or_invalid_targets(self):
        unload = Mock()
        manager = types.ModuleType("comfy.model_management")
        manager.unload_model_and_clones = unload
        comfy = types.ModuleType("comfy")
        comfy.model_management = manager
        vae_patcher = object()

        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": manager}):
            self.assertEqual(("done",), self.node.release(anything="done", vae=types.SimpleNamespace(patcher=vae_patcher)))
            self.assertEqual([((vae_patcher,), {})], [(call.args, call.kwargs) for call in unload.call_args_list])
            unload.reset_mock()
            with self.assertRaisesRegex(ValueError, "at least one selected model"):
                self.node.release(anything="done")
            with self.assertRaisesRegex(ValueError, "clip.*patcher"):
                self.node.release(anything=None, clip=object())

        unload.assert_not_called()


class H3CacheReleaseTests(unittest.TestCase):
    def test_model_cache_provider_keeps_only_weak_output_references(self):
        from remoteworker._native import WeakModelCache

        class Model:
            pass

        model = Model()
        model_ref = weakref.ref(model)
        cache = WeakModelCache()
        cache.remember(("CLIPLoader", "same-inputs"), [model])
        del model
        gc.collect()

        self.assertIsNone(model_ref())
        self.assertIsNone(cache.recall(("CLIPLoader", "same-inputs")))


if __name__ == "__main__":
    unittest.main()
