import pathlib
import tempfile
import unittest

from scheduling import controller

FAKE = pathlib.Path(__file__).with_name("fake_worker.py")


def settings(tmp_path, backends=("amd", "nvidia"), **overrides):
    value = {"runtime_root": str(tmp_path), "vae_path": "unused", "backends": list(backends), "overlap": 1, "max_spool_bytes": 1 << 30}
    value.update(overrides)
    return value


def spec(height=16, width=10, frames=1):
    return {
        "latent_shape": [1, 16, 1, height, width],
        "native_width": width * 8,
        "native_height": height * 8,
        "width": width * 8,
        "height": height * 8,
        "frames": frames,
        "fps": "24",
    }


def run(tmp_path, config, shape=None):
    latent = tmp_path / "latent.safetensors"
    latent.write_text("fake")
    return controller.run_jobs(latent, shape or spec(), config, tmp_path, FAKE)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp_path = pathlib.Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def invoke_controller(self, config, shape=None):
        return run(self.tmp_path, config, shape)

    def test_json_protocol_and_completion_driven_heterogeneous_distribution(self):
        tmp_path = self.tmp_path
        video_spec = spec(16, 16)
        video_spec["pts"] = range(5)
        result = self.invoke_controller(
            settings(tmp_path, fake_workers={"amd": {"delay": 0.001, "max_pixels": 5000}, "nvidia": {"delay": 0.04, "max_pixels": 5000}}), video_spec
        )
        counts = {backend: sum(row["backend"] == backend for row in result["tasks"]) for backend in ("amd", "nvidia")}
        self.assertGreater(counts["amd"], counts["nvidia"])
        self.assertGreaterEqual(len(result["tasks"]), 3)
        self.assertTrue(all(pathlib.Path(row["path"]).is_file() for row in result["tasks"]))
        self.assertTrue(result["devices"] and result["seconds"] > 0)

    def test_unknown_device_is_not_starved_by_one_cached_speed(self):
        from scheduling.profiles import record_profile

        profiles = self.tmp_path / "speeds.json"
        record_profile(profiles, "amd:frames-1-1", 100_000)
        result = self.invoke_controller(settings(self.tmp_path, profile_path=str(profiles), fake_workers={"nvidia": {"max_pixels": 200_000}}), spec(100, 100))
        self.assertIn("nvidia", {row["backend"] for row in result["tasks"]})

    def test_cached_fast_nvidia_takes_larger_first_job(self):
        from scheduling.profiles import record_profile

        profiles = self.tmp_path / "speeds.json"
        record_profile(profiles, "amd:frames-1-1", 1)
        record_profile(profiles, "nvidia:frames-1-1", 4)
        result = self.invoke_controller(settings(self.tmp_path, profile_path=str(profiles)), spec(100, 100))
        areas = {}
        for row in result["tasks"]:
            y0, y1, x0, x1 = row["core"]
            areas[row["backend"]] = areas.get(row["backend"], 0) + (y1 - y0) * (x1 - x0)
        self.assertGreater(areas.get("nvidia", 0), areas.get("amd", 0))

    def test_latent_output_spool_uses_its_actual_channel_and_time_size(self):
        result = self.invoke_controller(
            settings(self.tmp_path, backends=("amd",), max_spool_bytes=10_000, spool_bytes_per_latent_pixel=169 * 16 * 2), spec(1, 1, 673)
        )
        self.assertEqual(len(result["tasks"]), 1)

    def test_oom_splits_without_losing_core_coverage(self):
        tmp_path = self.tmp_path
        result = self.invoke_controller(settings(tmp_path, backends=("amd",), fake_workers={"amd": {"oom_pixels": 60}}))
        covered = set()
        for row in result["tasks"]:
            y0, y1, x0, x1 = row["core"]
            covered.update((y, x) for y in range(y0, y1) for x in range(x0, x1))
        self.assertEqual(covered, {(y, x) for y in range(16) for x in range(10)})
        self.assertGreater(result["retries"], 0)

    def test_startup_failure_falls_back_and_all_unavailable_errors(self):
        tmp_path = self.tmp_path
        result = self.invoke_controller(settings(tmp_path, fake_workers={"amd": {"startup_error": True}, "nvidia": {}}))
        self.assertTrue(result["tasks"] and {row["backend"] for row in result["tasks"]} == {"nvidia"})
        with self.assertRaisesRegex(RuntimeError, "no available backend"):
            self.invoke_controller(settings(tmp_path, fake_workers={"amd": {"startup_error": True}, "nvidia": {"startup_error": True}}))

    def test_worker_crash_requeues_job_on_surviving_backend(self):
        tmp_path = self.tmp_path
        result = self.invoke_controller(settings(tmp_path, fake_workers={"amd": {"crash_once": True}, "nvidia": {}}), spec(16, 16))
        self.assertTrue(result["tasks"])
        self.assertTrue(all(row["backend"] == "nvidia" for row in result["tasks"]))
        self.assertGreater(result["retries"], 0)

    def test_hung_worker_times_out_only_when_positive_limit_is_set(self):
        tmp_path = self.tmp_path
        config = settings(tmp_path, backends=("amd",), worker_timeout_seconds=0.05, fake_workers={"amd": {"hang": True}})
        with self.assertRaisesRegex(RuntimeError, "no available backend"):
            self.invoke_controller(config)

    def test_non_oom_error_is_reported_and_spool_budget_checked_before_dispatch(self):
        tmp_path = self.tmp_path
        with self.assertRaisesRegex(RuntimeError, "fake failure"):
            self.invoke_controller(settings(tmp_path, backends=("amd",), fake_workers={"amd": {"error": True}}))
        with self.assertRaisesRegex(OSError, "insufficient spool space"):
            self.invoke_controller(settings(tmp_path, backends=("amd",), max_spool_bytes=1))

    def test_oom_split_rechecks_spool_bytes_before_redispatch(self):
        tmp_path = self.tmp_path
        with self.assertRaisesRegex(OSError, "insufficient spool space"):
            self.invoke_controller(
                settings(tmp_path, backends=("amd",), overlap=64, max_spool_bytes=400_000, fake_workers={"amd": {"oom_pixels": 900}}), spec(32, 32)
            )

    def test_keyboard_interrupt_stops_worker_and_removes_temporary_files(self):
        tmp_path = self.tmp_path
        processes = []
        original_init = controller.Worker.__init__

        def track_init(worker, *args, **kwargs):
            original_init(worker, *args, **kwargs)
            processes.append(worker.process)

        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        old_init, old_assign = controller.Worker.__init__, controller.assign
        controller.Worker.__init__ = track_init
        controller.assign = interrupt
        try:
            with self.assertRaises(KeyboardInterrupt):
                self.invoke_controller(settings(tmp_path, backends=("amd",)))
        finally:
            controller.Worker.__init__, controller.assign = old_init, old_assign
        self.assertTrue(processes and all(process.poll() is not None for process in processes))
        self.assertFalse(list(tmp_path.glob("scheduler-*")))
