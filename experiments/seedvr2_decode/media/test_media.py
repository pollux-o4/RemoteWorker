import json
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from media.blend import Compositor
from media.encode import encode_video
from media.metadata import inspect_latent, resolve_spec


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.latent = self.root / "sample.latent"
        save_file({"latent_tensor": np.zeros((1, 16, 10, 8, 8), dtype=np.float32), "latent_format_version_0": np.empty(0, dtype=np.float32)}, str(self.latent))

    def tearDown(self):
        self.temp.cleanup()

    def test_arbitrary_length_and_fractional_fps(self):
        spec = resolve_spec(self.latent, fps="30000/1001", width=33, height=49)
        self.assertEqual((spec["frames"], spec["width"], spec["height"]), (37, 33, 49))
        self.assertEqual(Fraction(spec["time_base"]), Fraction(1001, 30000))
        self.assertEqual(spec["pts"][-1], 36)

    def test_metadata_is_required_and_invalid_crop_rejected(self):
        with self.assertRaisesRegex(ValueError, "FPS"):
            resolve_spec(self.latent)
        with self.assertRaises(ValueError):
            resolve_spec(self.latent, fps=24, frames=38)
        with self.assertRaises(ValueError):
            resolve_spec(self.latent, fps=24, width=65)
        with self.assertRaises(ValueError):
            resolve_spec(self.latent, fps="0/0")

    def test_empty_version_marker_and_bad_shape(self):
        self.assertEqual(inspect_latent(self.latent)["max_frames"], 37)
        bad = self.root / "bad.latent"
        save_file({"latent_tensor": np.zeros((1, 4, 1, 2, 2), dtype=np.float32), "latent_format_version_0": np.empty(0, dtype=np.float32)}, str(bad))
        with self.assertRaises(ValueError):
            inspect_latent(bad)

    def _tiles(self, frames=4):
        tasks = []
        for index, (core, region) in enumerate([((0, 4, 0, 8), (0, 6, 0, 8)), ((4, 8, 0, 8), (2, 8, 0, 8))]):
            y0, y1, x0, x1 = region
            data = np.zeros((frames, (y1 - y0) * 8, (x1 - x0) * 8, 3), dtype=np.float16)
            for frame in range(frames):
                data[frame, :, :, 0] = np.arange(y0 * 8, y1 * 8)[:, None] / 64
                data[frame, :, :, 1] = frame / frames
            path = self.root / f"{index}.npy"
            np.save(path, data)
            tasks.append({"id": str(index), "core": core, "region": region, "frames": frames, "path": str(path)})
        return tasks

    def test_partition_blends_global_gradient_without_missing_rows(self):
        tasks = self._tiles()
        spec = resolve_spec(self.latent, fps=24, frames=4, width=63, height=61)
        merge = Compositor(tasks, spec, overlap=32, rows=7)
        try:
            result = merge.frame(2)
            expected = np.floor(np.arange(61) / 64 * 255).astype(np.uint8)
            np.testing.assert_allclose(result[:, 0, 0], expected, atol=1)
            self.assertEqual(result.shape, (61, 63, 3))
        finally:
            merge.close()

    def test_vfr_odd_dimensions_and_actual_encoded_timestamps(self):
        metadata = {"width": 33, "height": 49, "frames": 4, "fps": "25", "time_base": "1/1000", "pts": [0, 40, 150, 210], "durations": [40, 110, 60, 40]}
        Path(str(self.latent) + ".json").write_text(json.dumps(metadata))
        spec = resolve_spec(self.latent)
        output = self.root / "vfr.mp4"
        encode_video(self._tiles(), spec, output, overlap=32)
        data = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_frames",
                    "-show_entries",
                    "frame=best_effort_timestamp_time:stream=width,height,nb_frames",
                    "-of",
                    "json",
                    str(output),
                ]
            )
        )
        self.assertEqual((data["streams"][0]["width"], data["streams"][0]["height"]), (33, 49))
        self.assertEqual(int(data["streams"][0]["nb_frames"]), 4)
        np.testing.assert_allclose([float(f["best_effort_timestamp_time"]) for f in data["frames"]], [0, 0.04, 0.15, 0.21], atol=0.0001)
        other = self.root / "without-sidecar.latent"
        other.write_bytes(self.latent.read_bytes())
        referenced = resolve_spec(other, source_video=output, width=33, height=49)
        tb = Fraction(referenced["time_base"])
        np.testing.assert_allclose([float(p * tb) for p in referenced["pts"]], [0, 0.04, 0.15, 0.21], atol=0.0001)

    def test_nonmonotonic_timestamps_rejected(self):
        Path(str(self.latent) + ".json").write_text(json.dumps({"fps": 24, "frames": 2, "pts": [10, 10], "time_base": "1/1000"}))
        with self.assertRaises(ValueError):
            resolve_spec(self.latent)

    def test_cfr_fraction_is_preserved_in_real_container(self):
        spec = resolve_spec(self.latent, fps="30000/1001", frames=3)
        self.assertIsInstance(spec["pts"], range)
        output = self.root / "fraction.mp4"
        encode_video(self._tiles(3), spec, output, overlap=32)
        data = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,nb_frames", "-of", "json", str(output)]
            )
        )
        self.assertEqual(data["streams"][0]["avg_frame_rate"], "30000/1001")
        self.assertEqual(int(data["streams"][0]["nb_frames"]), 3)


if __name__ == "__main__":
    unittest.main()
