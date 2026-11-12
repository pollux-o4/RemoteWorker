import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from configuration import SETTINGS_ENV, bootstrap_python, selected_python
from configuration import load_settings as load_config
from run import load_settings


def args(**overrides):
    values = {"settings": None, "runtime_root": None, "vae_path": None, "profile_path": None, "backends": None, "max_tile_mp": None, "worker_timeout": None}
    values.update(overrides)
    return argparse.Namespace(**values)


class CliSettingsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        local = patch("configuration.LOCAL_SETTINGS", Path(temporary.name) / "settings.local.json")
        local.start()
        self.addCleanup(local.stop)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(SETTINGS_ENV, None)
        os.environ.pop("REMOTEWORKER_EXPERIMENT_PYTHON", None)

    def test_local_external_cli_and_repeated_settings_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local, first, last = (root / name for name in ("local.json", "first.json", "last.json"))
            local.write_text(json.dumps({"overlap": 12, "runtime_root": "local"}))
            first.write_text(json.dumps({"overlap": 20, "runtime_root": "first", "controller_python": "/first/python"}))
            last.write_text(json.dumps({"overlap": 30, "runtime_root": "last", "controller_python": "/last/python"}))
            with patch("configuration.LOCAL_SETTINGS", local):
                self.assertEqual(load_config(environ={})["overlap"], 12)
                self.assertEqual(load_config(first, {SETTINGS_ENV: str(local)})["overlap"], 20)
                self.assertEqual(
                    load_settings(
                        args(settings=last, runtime_root=Path("cli")),
                        validate_runtime=True,
                    )["runtime_root"],
                    str(Path("cli").resolve()),
                )
                self.assertEqual(bootstrap_python(["--settings", str(first), "--settings", str(last)], {}), "/last/python")

    def test_settings_path_must_be_an_existing_json_object(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                load_config(root / "missing.json", {})
            invalid = root / "array.json"
            invalid.write_text("[]")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_config(invalid, {})

    def test_runtime_path_validation_is_execution_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"runtime_root": "", "vae_path": ""}))
            self.assertEqual(load_settings(args(settings=path))["runtime_root"], "")
            with self.assertRaisesRegex(ValueError, "runtime_root"):
                load_settings(args(settings=path), validate_runtime=True)

    def test_cli_tuning_options_preserve_bounds_and_override_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"worker_timeout_seconds": 30, "max_task_pixels": 100}))
            loaded = load_settings(args(settings=path, max_tile_mp=0.25, worker_timeout=0))
            self.assertEqual(loaded["max_task_pixels"], 250_000)
            self.assertEqual(loaded["worker_timeout_seconds"], 0)
            self.assertEqual(load_settings(args(max_tile_mp=0.000001))["max_task_pixels"], 64)
            for value in (0, -1, float("inf"), float("nan")):
                with self.subTest(option="max_tile_mp", value=value):
                    with self.assertRaises(ValueError):
                        load_settings(args(max_tile_mp=value))
            for value in (-1, float("inf"), float("nan")):
                with self.subTest(option="worker_timeout", value=value):
                    with self.assertRaises(ValueError):
                        load_settings(args(worker_timeout=value))

    def test_interpreter_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "settings.json"
            local.write_text(json.dumps({"controller_python": "/configured/python"}))
            with patch("configuration.LOCAL_SETTINGS", local):
                self.assertEqual(selected_python(environ={}), "/configured/python")
                self.assertEqual(selected_python(environ={"REMOTEWORKER_EXPERIMENT_PYTHON": "/env/python"}), "/env/python")
                self.assertEqual(selected_python(environ={}), "/configured/python")

    def test_profile_cache_defaults_to_xdg_user_cache(self):
        with patch.dict(os.environ, {"XDG_CACHE_HOME": "/tmp/seedvr-xdg"}, clear=False):
            settings = load_settings(args())
        self.assertEqual(settings["profile_path"], "/tmp/seedvr-xdg/remoteworker/seedvr2_decode/profiles.json")


if __name__ == "__main__":
    unittest.main()
