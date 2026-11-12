import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from .stream import flush_output_chunk, output_frames, temporal_slices, validate_frame_count


class StreamPlanTests(unittest.TestCase):
    def test_done_event_remains_on_protocol_stdout(self):
        from runtime import worker

        stdout, stderr = io.StringIO(), io.StringIO()
        torch = mock.Mock()
        ready = {"event": "ready"}

        def execute(*args):
            print("native model diagnostic")
            return {"event": "done", "id": "test"}

        with (
            mock.patch.object(worker, "load_runtime", return_value=({}, torch, None, None, ready)),
            mock.patch.object(worker, "execute", side_effect=execute),
            mock.patch.object(worker.sys, "argv", ["worker", "amd", "latent", "settings"]),
            mock.patch.object(worker.sys, "stdin", io.StringIO('{"op":"decode"}\n{"op":"stop"}\n')),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(worker.main(), 0)
        self.assertEqual([json.loads(line)["event"] for line in stdout.getvalue().splitlines()], ["ready", "done"])
        self.assertIn("native model diagnostic", stderr.getvalue())

    def test_temporal_plan_uses_each_latent_once(self):
        for backend, slice_size in (("amd", 2), ("nvidia", 1)):
            for count in (1, 2, 7, 10, 33, 169):
                chunks = temporal_slices(count, slice_size)
                indices = [i for start, end, _ in chunks for i in range(start, end)]
                self.assertEqual(indices, list(range(count)), (backend, count))
                self.assertEqual(chunks[0][2], "INITIALIZING")
                self.assertTrue(all(state == "ACTIVE" for _, _, state in chunks[1:]))

    def test_output_length_and_all_trims(self):
        for count in (1, 2, 7, 10, 33, 169):
            expected = 4 * count - 3
            self.assertEqual(output_frames(count), expected)
            self.assertEqual(validate_frame_count(1, count), expected)
            for frames in range(1, expected + 1):
                self.assertEqual(validate_frame_count(frames, count), expected)
            cursor = 0
            for start, end, state in temporal_slices(count, 2):
                cursor += 4 * (end - start) - (3 if state == "INITIALIZING" else 0)
            self.assertEqual(cursor, expected)
        self.assertEqual(output_frames(169), 673)
        self.assertEqual(validate_frame_count(26, 10), 37)

    def test_memmap_output_bounds_resident_write_buffer(self):
        frames, height, width = 673, 64, 96
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "frames.npy"
            output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(frames, height, width, 3))
            max_write_bytes = 0
            chunk_frames = 8
            for start in range(0, frames, chunk_frames):
                end = min(start + chunk_frames, frames)
                chunk = np.full((end - start, height, width, 3), start, dtype=np.float16)
                output[start:end] = chunk
                max_write_bytes = max(max_write_bytes, chunk.nbytes)
                flush_output_chunk(output)
            self.assertIsInstance(output, np.memmap)
            self.assertEqual(output.shape, (frames, height, width, 3))
            self.assertLessEqual(max_write_bytes, chunk_frames * height * width * 3 * np.dtype(np.float16).itemsize)
            output._mmap.close()
            reopened = np.load(path, mmap_mode="r")
            self.assertTrue(np.all(reopened[0] == 0))
            self.assertTrue(np.all(reopened[8] == 8))
            self.assertTrue(np.all(reopened[-1] == 672))

    def test_flush_uses_madvise_when_available(self):
        mapping = mock.Mock()
        output = mock.Mock(_mmap=mapping)
        with mock.patch("runtime.stream.mmap.MADV_DONTNEED", 4, create=True):
            flush_output_chunk(output)
        output.flush.assert_called_once()
        mapping.madvise.assert_called_once_with(4)


if __name__ == "__main__":
    unittest.main()
