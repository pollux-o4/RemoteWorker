"""CPU terminal handoff admits native crop/save chains without graph-wide rescans."""

import unittest
from types import SimpleNamespace

from remoteworker import _native


class PipelineCpuTails(unittest.TestCase):
    def setUp(self):
        self.allowed = {name: type(name, (), {}) for name in ("ImageCrop", "SaveImage", "PreviewImage")}
        self.classes = dict(self.allowed)
        self.graph = {
            "d": {"class_type": "RemoteVAEDecode", "inputs": {}},
            "crop": {"class_type": "ImageCrop", "inputs": {"image": ["d", 0], "width": 64, "height": 64, "x": 0, "y": 0}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["crop", 0], "filename_prefix": "Lumen"}},
        }

    def check(self, outputs=("save",)):
        return _native.pipeline_cpu_tail(self.classes, self.allowed, SimpleNamespace(get_node=self.graph.__getitem__), "d", list(outputs))

    def test_crop_then_save_and_multiple_outputs(self):
        self.assertTrue(self.check())
        self.graph["preview"] = {"class_type": "PreviewImage", "inputs": {"images": ["crop", 0]}}
        self.assertTrue(self.check(("save", "preview")))

    def test_direct_save(self):
        self.graph["save"]["inputs"]["images"] = ["d", 0]
        self.assertTrue(self.check())

    def test_gpu_node_and_custom_class_override_are_rejected(self):
        self.graph["crop"]["class_type"] = "ImageUpscaleWithModel"
        self.assertFalse(self.check())
        self.graph["crop"]["class_type"] = "ImageCrop"
        self.classes["ImageCrop"] = type("ImageCrop", (), {})
        self.assertFalse(self.check())

    def test_external_links_and_other_decoder_are_rejected(self):
        self.graph["crop"]["inputs"]["width"] = ["external", 0]
        self.assertFalse(self.check())
        self.graph["crop"]["inputs"]["width"] = 64
        self.graph["crop"]["inputs"]["image"] = ["external", 0]
        self.assertFalse(self.check())

    def test_all_outputs_must_be_supported(self):
        self.assertTrue(self.check(("save", "d")))
        self.assertFalse(self.check(("save", "crop")))
        self.assertFalse(self.check(()))

    def test_completed_decoder_outputs_do_not_block_native_requested_outputs(self):
        for outputs in (("d", "save"), ("d",)):
            with self.subTest(outputs=outputs):
                self.assertTrue(self.check(outputs))
        self.assertFalse(self.check(("d", "crop")))
        self.graph["other"] = {"class_type": "CustomOutput", "inputs": {"images": ["d", 0]}}
        self.assertFalse(self.check(("d", "other")))

    def test_cycle_is_rejected(self):
        self.graph["crop"]["inputs"]["image"] = ["crop", 0]
        self.assertFalse(self.check())

    def test_hidden_inputs_and_nonzero_image_slots_are_rejected(self):
        self.graph["save"]["inputs"]["prompt"] = "hidden override"
        self.assertFalse(self.check())
        del self.graph["save"]["inputs"]["prompt"]
        for slot in (1, True, -1, "0"):
            with self.subTest(slot=slot):
                self.graph["save"]["inputs"]["images"] = ["crop", slot]
                self.assertFalse(self.check())

    def test_output_nodes_cannot_supply_images_to_other_nodes(self):
        self.graph["crop"]["inputs"]["image"] = ["save", 0]
        self.assertFalse(self.check())

    def test_long_shared_chain_visits_each_node_once(self):
        previous = "d"
        for i in range(1500):
            key = f"crop-{i}"
            self.graph[key] = {"class_type": "ImageCrop", "inputs": {"image": [previous, 0], "width": 64, "height": 64, "x": 0, "y": 0}}
            previous = key
        outputs = []
        for i in range(10):
            key = f"save-{i}"
            self.graph[key] = {"class_type": "SaveImage", "inputs": {"images": [previous, 0]}}
            outputs.append(key)
        calls = []

        def get_node(key):
            calls.append(key)
            return self.graph[key]

        self.assertTrue(_native.pipeline_cpu_tail(self.classes, self.allowed, SimpleNamespace(get_node=get_node), "d", outputs))
        self.assertEqual(len(calls), 1510)


if __name__ == "__main__":
    unittest.main()
