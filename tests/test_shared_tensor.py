"""Actual shared tensor worker/storage/consumer; replace only HTTP and native VAE decode."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from peer_fixtures import release_capability

from remoteworker import _native
from remoteworker.vae import (
    codec,
    delivery,
    service,
)
from remoteworker.vae import (
    shared_store as store,
)
from remoteworker.vae import (
    shared_tensor as transfer,
)


class Peer:
    fail_history = False
    fail_cleanup = False

    def require_node(self, name):
        if name == "SharedVAETensorWorker":
            return {"input": {"optional": {"vae": ["VAE"]}}}
        if name == "RemoteModelRelease":
            return release_capability()
        return {"input": {"required": {"vae_name": [["test.vae"]]}}}

    def _json(self, path, *, payload):
        return delivery.receive_probe(**payload)

    def submit(self, graph):
        self.graph = graph
        return "shared-job"

    def wait_for_history(self, prompt_id):
        worker_inputs = dict(self.graph["save"]["inputs"])
        if worker_inputs.get("vae") == ["vae", 0]:
            worker_inputs["vae"] = self.vae
        result = transfer.SharedVAETensorWorker().run(**worker_inputs)
        if self.fail_history:
            raise TimeoutError("lost history")
        status = "error" if self.fail_cleanup else "success"
        return {
            prompt_id: {
                "status": {"status_str": status},
                "outputs": {"save": result["ui"]},
            }
        }

    def cancel_prompt(self, prompt_id):
        self.cancelled = prompt_id


class SharedTensorContracts(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, REMOTEWORKER_SHARED_VAE_DIR=str(self.root)))
        self.peer = Peer()
        self.peer.vae = object()
        self.native = self.enterContext(patch("remoteworker.vae.worker.decode"))
        self.enterContext(
            patch.dict(
                "sys.modules",
                nodes=SimpleNamespace(VAELoader=lambda: SimpleNamespace(load_vae=lambda name: (object(),))),
            )
        )
        self.samples = {"samples": torch.ones(1, 16, 1, 8, 8)}
        self.options = transfer.options("test.vae", "image")

    def run_transfer(self, kind="image", request_id="", memory_policy="keep"):
        return transfer.execute(
            self.peer,
            self.samples,
            "test.vae",
            kind,
            "http://peer",
            memory_policy,
            {},
            request_id,
        )

    def test_image_batch_transfers_exactly_without_final_media_or_http_budget(self):
        # A batch must remain a batch of images, never become an MP4.
        expected = torch.rand(3, 32, 48, 3)
        self.native.return_value = expected
        with patch.object(codec, "MAX_BYTES", 1):
            actual = self.run_transfer()
        self.assertEqual(["vae", 0], self.peer.graph["save"]["inputs"]["vae"])
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(self.native.call_args.kwargs["transfer"])
        self.assertEqual(list(self.root.rglob("*.pt")), [])
        self.assertEqual(list(self.root.rglob("*.json")), [])
        self.assertEqual(list(self.root.glob("outputs/**/*")), [])

    def test_injected_vae_is_used_without_calling_local_loader(self):
        from remoteworker.vae import worker

        vae = object()
        loaded = []

        def encode_tensor(samples, path, settings, load_vae, decode):
            loaded.append(load_vae(settings["vae_name"]))

        with (
            patch.object(transfer._native, "vae_encode_tensor", side_effect=encode_tensor),
            patch.object(worker, "_load_vae", side_effect=AssertionError("VAELoader fallback must not run")),
        ):
            transfer.encode(self.samples, self.root / "encoded.pt", self.options, vae)

        self.assertEqual([vae], loaded)

    def test_old_worker_capability_fails_before_submission(self):
        class LegacyPeer(Peer):
            def require_node(self, name):
                if name == "SharedVAETensorWorker":
                    return {"input": {"optional": {}}}
                return super().require_node(name)

        peer = LegacyPeer()
        with self.assertRaisesRegex(RuntimeError, "typed optional vae"):
            transfer.execute(peer, self.samples, "test.vae", "image", "http://peer", "keep", {})
        self.assertIsNone(getattr(peer, "graph", None))

    def test_tensor_worker_schema_has_only_primary_vae_target(self):
        optional = transfer.SharedVAETensorWorker.INPUT_TYPES()["optional"]
        self.assertEqual(("VAE",), optional["vae"])
        self.assertNotIn("audio_vae", optional)

    def test_release_graph_targets_primary_vae_without_audio_target(self):
        self.native.return_value = torch.zeros(1, 8, 8, 3)
        self.run_transfer(memory_policy="release_after_result")
        self.assertEqual(["vae", 0], self.peer.graph["cleanup"]["inputs"]["vae"])
        self.assertNotIn("audio_vae", self.peer.graph["cleanup"]["inputs"])

    def test_audio_returns_waveform_and_sample_rate_without_wav(self):
        expected = {"waveform": torch.rand(1, 2, 80), "sample_rate": 32000}
        self.native.return_value = expected
        actual = self.run_transfer("audio")
        self.assertTrue(torch.equal(actual["waveform"], expected["waveform"]))
        self.assertEqual(actual["sample_rate"], 32000)
        self.assertEqual(list(self.root.rglob("*.wav")), [])
        self.assertEqual(list(self.root.rglob("*.pt")), [])

    def test_lost_history_preserves_retry_and_reuses_decoded_tensor(self):
        self.native.return_value = torch.rand(1, 32, 48, 3)
        request_id = store.save_latent(self.samples)
        self.peer.fail_history = True
        with self.assertRaisesRegex(RuntimeError, request_id):
            self.run_transfer(request_id=request_id)
        self.assertTrue(store.media_path(request_id, self.options).is_file())
        self.assertTrue(store.request_path("temp", request_id, "latent.pt").is_file())
        self.peer.fail_history = False
        self.assertTrue(torch.equal(self.run_transfer(request_id=request_id), self.native.return_value))
        self.assertEqual(self.native.call_count, 1)
        self.assertEqual(list(self.root.rglob("*.pt")), [])

    def test_invalid_tensor_never_acknowledges_or_deletes_input(self):
        request_id = store.save_latent(self.samples)

        def bad(samples, path, settings):
            _native.tensor_save_file(torch.ones(3), str(path))
            return {}

        receipt = store.publish(request_id, self.options, bad)
        with self.assertRaisesRegex(ValueError, "invalid image"):
            transfer.consume(request_id, receipt, self.options)
        self.assertTrue(store.request_path("temp", request_id, "latent.pt").exists())
        self.assertTrue(store.media_path(request_id, self.options).exists())

    def test_changed_receipt_or_settings_never_consumes_input(self):
        self.native.return_value = torch.rand(1, 32, 48, 3)
        request_id = store.save_latent(self.samples)
        receipt = transfer.SharedVAETensorWorker().run(request_id, "test.vae", "image")["ui"]["shared_tensor"][0]
        for reported, settings in (
            (receipt | {"bytes": 1}, self.options),
            (receipt, self.options | {"tiled": True}),
        ):
            with self.assertRaises(ValueError):
                transfer.consume(request_id, reported, settings)
            self.assertTrue(store.request_path("temp", request_id, "latent.pt").exists())

    def test_cleanup_failure_preserves_shared_transfer_for_retry(self):
        self.native.return_value = torch.rand(1, 32, 48, 3)
        request_id = store.save_latent(self.samples)
        self.peer.fail_cleanup = True
        with self.assertRaises(RuntimeError):
            self.run_transfer(request_id=request_id)
        self.assertTrue(store.media_path(request_id, self.options).exists())

    def test_public_shared_output_is_tensor_and_legacy_file_socket_is_blocked(self):
        import sys

        class Blocker:
            def __init__(self, message):
                self.message = message

        self.native.return_value = torch.rand(1, 32, 48, 3)
        with (
            patch.object(service, "peer_api", return_value=self.peer),
            patch.dict(
                sys.modules,
                {"comfy_execution.graph_utils": SimpleNamespace(ExecutionBlocker=Blocker)},
            ),
        ):
            output = service.RemoteVAEDecode().run(self.samples, "test.vae", output_mode="shared", memory_policy="keep")
        self.assertTrue(torch.equal(output["result"][0], self.native.return_value))
        self.assertIsInstance(output["result"][1], Blocker)
        self.assertEqual(output["ui"], {"shared_transfer": ["image"]})
