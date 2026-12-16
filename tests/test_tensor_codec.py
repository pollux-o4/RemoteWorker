"""Tensor tree codec: pickle-free safetensors transport for CONDITIONING·LATENT·VAE values."""

import io
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from remoteworker import _native


class Nested:
    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True

    def unbind(self):
        return self.tensors


def _nested_module():
    module = types.ModuleType("comfy.nested_tensor")
    module.NestedTensor = Nested
    return {"comfy": types.ModuleType("comfy"), "comfy.nested_tensor": module}


class TensorCodecTests(unittest.TestCase):
    def test_conditioning_tree_round_trips_with_shared_views_and_nested_latent(self):
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        value = {
            "cond": [[base, {"pooled_output": base[1], "mask": base[:, ::2], "steps": 3, "scale": math.inf, "name": None}]],
            "samples": Nested([torch.ones(1, 2), torch.zeros(2, 1, dtype=torch.bfloat16)]),
            "pair": (base, True),
            "shape": torch.Size([2, 3]),
        }
        with patch.dict(sys.modules, _nested_module()):
            data = _native.tensor_dumps(value)
            restored = _native.tensor_loads(data)
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / "value.cond"
                _native.tensor_save_file(value, str(path))
                from_file = _native.tensor_load_file(str(path))

        for got in (restored, from_file):
            cond, meta = got["cond"][0]
            self.assertTrue(torch.equal(cond, base))
            self.assertTrue(torch.equal(meta["pooled_output"], base[1]))
            self.assertTrue(torch.equal(meta["mask"], base[:, ::2]))
            self.assertEqual((3, math.inf, None), (meta["steps"], meta["scale"], meta["name"]))
            self.assertIsInstance(got["samples"], Nested)
            self.assertEqual(torch.bfloat16, got["samples"].tensors[1].dtype)
            self.assertIsInstance(got["pair"], tuple)
            self.assertIs(True, got["pair"][1])
            self.assertIsInstance(got["shape"], torch.Size)

    def test_pickle_and_unknown_objects_are_refused(self):
        buffer = io.BytesIO()
        torch.save({"x": torch.ones(1)}, buffer)
        with self.assertRaisesRegex(ValueError, "not a RemoteWorker tensor artifact"):
            _native.tensor_loads(buffer.getvalue())
        with self.assertRaisesRegex(TypeError, r"unsupported object at \$\.hook"):
            _native.tensor_dumps({"hook": object()})

    def test_transfer_limit_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "transfer limit"):
            _native.tensor_dumps(torch.ones(1024), 1024)


if __name__ == "__main__":
    unittest.main()
