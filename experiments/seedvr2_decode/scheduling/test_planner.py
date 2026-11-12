import json
import tempfile
import unittest
from pathlib import Path

from scheduling.domain import Device, Task
from scheduling.planner import choose_task, plan, split_task, update_speed
from scheduling.profiles import read_profiles, record_profile


def cells(tasks):
    return [(y, x) for task in tasks for y in range(task.core[0], task.core[1]) for x in range(task.core[2], task.core[3])]


class SchedulingTests(unittest.TestCase):
    def assert_plan(self, height, width, frames, devices, overlap=64):
        tasks = plan(height, width, frames, devices, overlap)
        covered = cells(tasks)
        self.assertEqual(len(covered), height * width)
        self.assertEqual(len(set(covered)), height * width)
        for task in tasks:
            y0, y1, x0, x1 = task.core
            ry0, ry1, rx0, rx1 = task.region
            self.assertLessEqual(0, ry0)
            self.assertLessEqual(ry0, y0)
            self.assertLessEqual(y1, ry1)
            self.assertLessEqual(ry1, height)
            self.assertLessEqual(rx0, x0)
            self.assertLessEqual(x1, rx1)
            self.assertLessEqual(rx1, width)
            self.assertTrue(any((ry1 - ry0) * (rx1 - rx0) * 64 <= d.max_pixels for d in devices))
        return tasks

    def test_geometry_and_capacity_property_cases(self):
        cases = [
            (1, 1, 1, [Device("nvidia", "n", 64, 1)]),
            (2, 15, 5, [Device("amd", "a", 2048, 1)]),
            (27, 9, 33, [Device("nvidia", "n", 9000, 2)]),
            (16, 16, 100, [Device("amd", "a", 8192, 1), Device("nvidia", "n", 16384, 2)]),
            (270, 480, 25, [Device("amd", "a", 4_300_000, 1), Device("nvidia", "n", 8_500_000, 2)]),
            (40, 80, 401, [Device("amd", "a", 150_000, 1), Device("nvidia", "n", 300_000, 1.5)]),
        ]
        for height, width, frames, devices in cases:
            with self.subTest(shape=(height, width, frames)):
                self.assert_plan(height, width, frames, devices)

    def test_estimator_reserves_large_gpu_for_largest_region(self):
        tasks = self.assert_plan(240, 136, 22, [Device("amd", "a", 2_396_793, 538_540, 3), Device("nvidia", "n", 778_693, 194_285, 1)])
        self.assertEqual(len(tasks), 2)

    def test_large_video_needs_more_than_candidate_limit(self):
        tasks = self.assert_plan(540, 960, 673, [Device("amd", "a", 300_000, 1)])
        self.assertGreater(len(tasks), 64)

    def test_regions_clip_to_video_edges(self):
        tasks = plan(12, 20, 1, [Device("amd", "a", 100_000, 1), Device("nvidia", "n", 100_000, 1)])
        self.assertTrue(any(t.region[0] == 0 for t in tasks))
        self.assertTrue(any(t.region[1] == 12 for t in tasks))
        self.assertTrue(any(t.region[2] == 0 for t in tasks))
        self.assertTrue(any(t.region[3] == 20 for t in tasks))

    def test_oom_resplitting_preserves_coverage_and_terminates(self):
        task = Task("root", (0, 16, 0, 16), (0, 16, 0, 16), 17)
        pending = [task]
        while True:
            oversized = next((item for item in pending if (item.region[1] - item.region[0]) * (item.region[3] - item.region[2]) * 64 > 1024), None)
            if oversized is None:
                break
            pending.remove(oversized)
            children = split_task(oversized, overlap_pixels=0)
            self.assertEqual(len(children), 2)
            pending.extend(children)
        self.assertEqual(len(cells(pending)), 16 * 16)
        self.assertEqual(len(set(cells(pending))), 16 * 16)
        self.assertEqual(split_task(Task("tiny", (0, 1, 0, 1), (0, 1, 0, 1), 1)), [])

    def test_choose_task_and_measured_speed_updates(self):
        device = Device("nvidia", "n", 20_000, 2.0)
        pending = [Task("small", (0, 1, 0, 1), (0, 1, 0, 1), 1), Task("large", (0, 2, 0, 2), (0, 2, 0, 2), 4)]
        self.assertEqual(choose_task(pending, device).id, "large")
        self.assertEqual([task.id for task in pending], ["small"])
        measured_task = Task("m", (0, 4, 0, 4), (0, 4, 0, 4), 10)
        measured = 16 * 64 * 10 / 2
        updated = update_speed(device, measured_task, measured)
        self.assertAlmostEqual(updated.speed, 2.0)
        faster = update_speed(Device("amd", "a", 100_000, 1, 1), measured_task, measured / 4)
        self.assertGreater(faster.speed, updated.speed)
        self.assertGreater(faster.speed, 1)

    def test_small_device_waits_when_task_fits_only_larger_device(self):
        task = Task("large", (0, 2, 0, 2), (0, 2, 0, 2), 10)
        pending = [task]
        cached_fast_small = Device("amd", "a", 64, 1000, 8)
        slower_large = Device("nvidia", "n", 256, 1, 1)
        self.assertIsNone(choose_task(pending, cached_fast_small))
        self.assertEqual(choose_task(pending, slower_large), task)
        self.assertEqual(pending, [])

    def test_faster_device_gets_more_weighted_stripe_area(self):
        tasks = self.assert_plan(100, 400, 25, [Device("amd", "a", 3_000_000, 1, 2), Device("nvidia", "n", 3_000_000, 3, 2)], 0)
        areas = sorted((t.core[1] - t.core[0]) * (t.core[3] - t.core[2]) for t in tasks)
        self.assertGreater(areas[-1], areas[0])

    def test_measured_speed_increase_changes_future_work_share(self):
        measured_task = Task("m", (0, 4, 0, 4), (0, 4, 0, 4), 10)
        slow = Device("amd", "a", 3_000_000, 1, 1)
        fast = Device("nvidia", "n", 3_000_000, 1, 1)
        calibrated = update_speed(fast, measured_task, 16 * 64 * 10 / 4)
        initial = plan(1, 400, 25, [slow, fast], 0)
        after = plan(1, 400, 25, [slow, calibrated], 0)
        self.assertLessEqual(max(t.core[3] - t.core[2] for t in initial), 200)
        self.assertGreater(max(t.core[3] - t.core[2] for t in after), 200)

    def test_profile_atomic_api_shape_and_sample_count(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "nested" / "profiles.json"
            self.assertEqual(read_profiles(path), {})
            record_profile(path, "gpu/model/v1:25f", 12.5)
            record_profile(path, "gpu/model/v1:25f", 15.0)
            self.assertEqual(read_profiles(path), {"gpu/model/v1:25f": {"speed": 15.0, "samples": 2}})
            lock_path = Path(str(path) + ".lock")
            lock_inode = lock_path.stat().st_ino
            record_profile(path, "gpu/model/v1:25f", 16.0)
            self.assertEqual(lock_path.stat().st_ino, lock_inode)
            self.assertEqual(read_profiles(path)["gpu/model/v1:25f"]["samples"], 3)

    def test_profiles_ignore_corruption_stale_versions_and_invalid_entries(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "profiles.json"
            path.write_text("not-json")
            self.assertEqual(read_profiles(path), {})
            path.write_text(json.dumps({"version": 0, "profiles": {"old": {"speed": 5, "samples": 1}}}))
            self.assertEqual(read_profiles(path), {})
            path.write_text(
                json.dumps(
                    {"version": 1, "profiles": {"good": {"speed": 5, "samples": 1}, "zero": {"speed": 0, "samples": 3}, "bad": {"speed": "fast", "samples": 3}}}
                )
            )
            self.assertEqual(read_profiles(path), {"good": {"speed": 5.0, "samples": 1}})
            record_profile(path, "new", 2.5)
            self.assertEqual(read_profiles(path), {"good": {"speed": 5.0, "samples": 1}, "new": {"speed": 2.5, "samples": 1}})


if __name__ == "__main__":
    unittest.main()
