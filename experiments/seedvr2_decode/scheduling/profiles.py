"""장치별 실측 속도를 잠금과 원자적 교체로 저장한다."""

import fcntl
import json
import math
import os
import tempfile
from pathlib import Path

FORMAT_VERSION = 1


def _read_locked(path):
    try:
        document = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(document, dict) or document.get("version") != FORMAT_VERSION or not isinstance(document.get("profiles"), dict):
        return {}
    profiles = {}
    for key, value in document["profiles"].items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        speed, samples = value.get("speed"), value.get("samples")
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            continue
        try:
            speed = float(speed)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(speed) or speed <= 0 or isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
            continue
        profiles[key] = {"speed": speed, "samples": samples}
    return profiles


def read_profiles(path) -> dict:
    path = Path(path)
    if not path.parent.exists():
        return {}
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if not path.exists():
            return {}
        return _read_locked(path)


def record_profile(path, key: str, speed: float) -> None:
    if isinstance(speed, bool):
        raise ValueError("key and speed must be valid and positive")
    try:
        speed = float(speed)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("key and speed must be valid and positive") from None
    if not isinstance(key, str) or not key or not math.isfinite(speed) or speed <= 0:
        raise ValueError("key and speed must be valid and positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        profiles = _read_locked(path) if path.exists() else {}
        samples = profiles.get(key, {}).get("samples", 0) + 1
        profiles[key] = {"speed": speed, "samples": samples}
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump({"version": FORMAT_VERSION, "profiles": profiles}, stream, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
