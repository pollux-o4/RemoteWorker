from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import torch
from peer_fixtures import release_capability

import remoteworker.moss.service as moss
from remoteworker import _native


def encoder_capability():
    return {
        "input": {
            "required": {
                "clip": ["CLIP", {}],
                "prompt": ["STRING", {"multiline": True}],
                "edit_format": ["COMBO", {"options": ["ai-toolkit", "Moss-Image-Edit"]}],
                "images": [
                    "COMFY_AUTOGROW_V3",
                    {
                        "template": {
                            "input": {"required": {"image": ["IMAGE", {}]}},
                            "prefix": "image_",
                            "min": 1,
                            "max": 10,
                        }
                    },
                ],
                "image_strength": ["FLOAT", {"default": 1.0}],
            },
            "optional": {"vae": ["VAE", {}]},
        },
        "output": ["CONDITIONING"],
    }


class FakeFrame:
    shape = (1, 64, 96, 3)

    def __getitem__(self, index):
        return self


class FakeApi:
    def __init__(self):
        self.events = []
        self.workflow = None

    def require_node(self, name):
        self.events.append(("capability", name))
        if name == moss.MOSS_ENCODER:
            return encoder_capability()
        if name == "VAELoader":
            return {"input": {"required": {"vae_name": [["moss-vae.safetensors"]]}}}
        if name == "RemoteModelRelease":
            return release_capability()
        raise AssertionError(name)

    def clip_loader_options(self):
        return {
            "clip_name": ["moss-clip.safetensors"],
            "clip_type": ["moss_image"],
            "device": ["default", "cpu"],
        }

    def upload_image(self, **kwargs):
        self.events.append(("upload", kwargs["index"]))
        return f"remote-conditioning/request-1/image-{kwargs['index']:04d}.png [temp]"

    def submit(self, workflow):
        self.workflow = workflow
        return "prompt-1"

    def wait_for_history(self, _prompt_id):
        base = "remote-conditioning/request-1"
        return {
            "prompt-1": {
                "status": {"status_str": "success"},
                "outputs": {
                    "save_positive": {"conditioning": [f"{base}/positive_00001_.cond"]},
                    "save_negative": {"conditioning": [f"{base}/negative_00001_.cond"]},
                },
            }
        }

    def download_artifact(self, path):
        return path.encode()

    def discard_inputs(self, request_id):
        self.events.append(("discard", request_id))


class RemoteMOSSImageEditTests(unittest.TestCase):
    def test_workflow_uses_fixed_native_contract_and_same_ordered_images(self):
        refs = [f"remote-conditioning/request-1/image-{i:04d}.png [temp]" for i in range(1, 5)]
        workflow = moss.build_workflow(
            clip=moss.ClipSelection("moss-clip.safetensors", "moss_image", "cpu"),
            vae_name="moss-vae.safetensors",
            positive_prompt="positive",
            negative_prompt="negative",
            image_refs=refs,
            request_id="request-1",
        )
        for key, prompt in (("positive", "positive"), ("negative", "negative")):
            node = workflow[key]
            self.assertEqual("TextEncodeMOSSImageEdit", node["class_type"])
            inputs = node["inputs"]
            self.assertEqual(prompt, inputs["prompt"])
            self.assertEqual("Moss-Image-Edit", inputs["edit_format"])
            self.assertEqual(1.0, inputs["image_strength"])
            self.assertEqual(["vae", 0], inputs["vae"])
            self.assertEqual([[f"image_{i}_loader", 0] for i in range(4)], [inputs[f"images.image_{i}"] for i in range(4)])
        self.assertEqual("moss_image", workflow["clip"]["inputs"]["type"])
        self.assertEqual("cpu", workflow["clip"]["inputs"]["device"])
        self.assertEqual(["save_positive", 0], workflow["save_negative"]["inputs"]["dependency"])
        self.assertEqual("SaveRemoteConditioning", workflow["save_positive"]["class_type"])
        self.assertEqual("SaveRemoteConditioning", workflow["save_negative"]["class_type"])

    def test_capability_requires_autogrow_zero_based_images_and_native_fields(self):
        from remoteworker._native import workflow_validate

        workflow_validate("moss", encoder_capability(), "", 0)
        invalid = encoder_capability()
        invalid["input"]["required"]["images"][1]["template"]["max"] = 3
        with self.assertRaisesRegex(RuntimeError, "at least 4"):
            workflow_validate("moss", invalid, "", 0)

    def test_execute_uploads_in_order_and_returns_two_scoped_artifacts(self):
        api = FakeApi()
        with patch.object(moss, "encode_image_frame_png", return_value=b"png"):
            outputs = moss.execute(
                clip=moss.ClipSelection("moss-clip.safetensors", "moss_image", "cpu"),
                vae_name="moss-vae.safetensors",
                positive_prompt="positive",
                negative_prompt="negative",
                frames=[FakeFrame() for _ in range(4)],
                request_id="request-1",
                api=api,
            )
        self.assertEqual(
            (b"remote-conditioning/request-1/positive_00001_.cond", b"remote-conditioning/request-1/negative_00001_.cond"),
            outputs,
        )
        self.assertEqual([("upload", 1), ("upload", 2), ("upload", 3), ("upload", 4)], [event for event in api.events if event[0] == "upload"])
        self.assertEqual(("discard", "request-1"), api.events[-1])
        self.assertEqual("cpu", api.workflow["clip"]["inputs"]["device"])

    def test_master_service_decodes_both_conditionings(self):
        values = []
        reference_latents = [torch.full((1, 4, 2, 2), value) for value in (3.0, 7.0)]
        conditionings = [
            [[torch.full((1, 2, 3), 1.0), {"reference_latents": reference_latents, "reference_latents_method": "append", "positive_marker": "kept"}]],
            [[torch.full((1, 2, 3), 2.0), {"reference_latents": reference_latents, "reference_latents_method": "append", "negative_marker": "kept"}]],
        ]
        for item in conditionings:
            stream = io.BytesIO()
            stream.write(_native.tensor_dumps(item))
            values.append(stream.getvalue())
        with (
            patch.object(moss, "HttpComfyApi", return_value=object()),
            patch.object(moss, "execute", return_value=tuple(values)) as execute,
        ):
            result = moss.RemoteMOSSImageEditService().run(
                "positive",
                "negative",
                "http://127.0.0.1:8188",
                30,
                "moss-clip.safetensors",
                "default",
                "moss-vae.safetensors",
                image_1=FakeFrame(),
            )
        for branch, marker in zip(result, ("positive_marker", "negative_marker"), strict=True):
            metadata = branch[0][1]
            self.assertEqual("kept", metadata[marker])
            self.assertEqual("append", metadata["reference_latents_method"])
            self.assertEqual(2, len(metadata["reference_latents"]))
            for actual, expected in zip(metadata["reference_latents"], reference_latents, strict=True):
                self.assertTrue(torch.equal(actual, expected))
        self.assertEqual("moss_image", execute.call_args.kwargs["clip"].clip_type)
        self.assertEqual("default", execute.call_args.kwargs["clip"].device)
        self.assertEqual(1, len(execute.call_args.kwargs["frames"]))


if __name__ == "__main__":
    unittest.main()
