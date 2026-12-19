"""표준 라이브러리만 사용하는 실험 설정 선택기."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SETTINGS = ROOT / "runtime" / "settings.json"
LOCAL_SETTINGS = ROOT / "runtime" / "settings.local.json"
SETTINGS_ENV = "REMOTEWORKER_SEEDVR_SETTINGS"


def load_defaults():
    return json.loads(DEFAULT_SETTINGS.read_text(encoding="utf-8"))


DEFAULT_OVERLAP = load_defaults()["overlap"]


def selected_settings_path(cli_path=None, environ=None):
    environ = os.environ if environ is None else environ
    selected = cli_path or environ.get(SETTINGS_ENV)
    if selected:
        path = Path(selected).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"설정 파일이 없습니다: {path}")
        return path
    return LOCAL_SETTINGS if LOCAL_SETTINGS.is_file() else None


def load_settings(cli_path=None, environ=None):
    settings = load_defaults()
    path = selected_settings_path(cli_path, environ)
    if path is not None:
        overlay = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(overlay, dict):
            raise ValueError("설정 파일은 JSON object여야 합니다")
        settings.update(overlay)
    return settings


def selected_python(cli_path=None, environ=None):
    environ = os.environ if environ is None else environ
    explicit = environ.get("REMOTEWORKER_EXPERIMENT_PYTHON")
    if explicit:
        return explicit
    settings = load_settings(cli_path, environ)
    configured = settings.get("controller_python")
    if configured is not None:
        if not isinstance(configured, str) or not configured.strip():
            raise ValueError("controller_python은 비어 있지 않은 문자열이어야 합니다")
        return configured
    return "python3"


def bootstrap_python(argv=None, environ=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--settings")
    args, _ = parser.parse_known_args(argv)
    return selected_python(args.settings, environ)


if __name__ == "__main__":
    print(bootstrap_python(sys.argv[1:]))
