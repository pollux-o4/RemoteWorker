"""컨트롤러 장애·재배정 검증을 위한 CPU JSONL 워커."""

import json
import os
import pathlib
import sys
import time


def main():
    backend, _latent, settings_file = sys.argv[1:]
    settings = json.loads(pathlib.Path(settings_file).read_text())
    mode = settings.get("fake_workers", {}).get(backend, {})
    if mode.get("startup_error"):
        print(json.dumps({"event": "error", "error": "startup failed"}), flush=True)
        return
    print(
        json.dumps(
            {
                "event": "ready",
                "backend": backend,
                "key": mode.get("key", backend),
                "gpu_name": "CPU fake",
                "free_bytes": 1 << 30,
                "total_bytes": 1 << 30,
                "max_pixels": mode.get("max_pixels", 1000000),
            }
        ),
        flush=True,
    )
    oom_once = set()
    for line in sys.stdin:
        command = json.loads(line)
        if command.get("op") == "stop":
            return
        region = command["region"]
        if mode.get("crash_once"):
            mode["crash_once"] = False
            os._exit(17)
        if mode.get("hang"):
            while True:
                time.sleep(1)
        pixels = (region[1] - region[0]) * (region[3] - region[2])
        limit = mode.get("oom_pixels")
        if limit and pixels > limit and command["id"] not in oom_once:
            oom_once.add(command["id"])
            print(json.dumps({"event": "oom", "id": command["id"], "error": "fake OOM"}), flush=True)
            continue
        if mode.get("error"):
            print(json.dumps({"event": "error", "id": command["id"], "error": "fake failure"}), flush=True)
            continue
        delay = float(mode.get("delay", 0.001))
        time.sleep(delay)
        output = pathlib.Path(command["out"])
        output.write_bytes(b"fake output")
        seconds = max(delay, 0.0001) * float(mode.get("seconds_multiplier", 1))
        print(
            json.dumps(
                {"event": "done", "id": command["id"], "path": str(output), "seconds": seconds, "peak_bytes": 0, "frames": command["frames"], "region": region}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
