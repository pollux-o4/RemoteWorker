"""디코딩 워커 프로세스와 작업 배정 보조 함수."""

from __future__ import annotations

import json
import os
import selectors
import subprocess
import time

from . import domain as _domain
from . import planner as _planner
from . import profiles as _profiles


class Worker:
    def __init__(self, backend, command, latent, settings_path, log_path, timeout):
        self.backend = backend
        self.log = log_path.open("w", encoding="utf-8")
        env = os.environ.copy()
        if backend == "amd":
            env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
        else:
            env.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)
        try:
            self.process = subprocess.Popen(
                command + [backend, str(latent), str(settings_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                bufsize=1,
                env=env,
            )
        except OSError:
            self.log.close()
            raise
        self.started = time.monotonic()
        self.active = None
        self.device = None
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    def send(self, message):
        self.process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        self.process.stdin.flush()

    def stop(self):
        if self.process.poll() is None:
            try:
                self.send({"op": "stop"})
                self.process.wait(timeout=2)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        self.selector.close()
        self.log.close()

    def read_event(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"{self.backend} worker timed out")
        if not self.selector.select(remaining):
            if self.process.poll() is not None:
                return {"event": "eof"}
            return None
        line = self.process.stdout.readline()
        if not line:
            return {"event": "eof"}
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return {"event": "protocol_error", "line": line.rstrip()}


def _area(task):
    region = task.region
    return (region[1] - region[0]) * (region[3] - region[2])


def task_dict(task):
    return task.to_dict() if hasattr(task, "to_dict") else dict(task)


def as_dict(device):
    if hasattr(device, "to_dict"):
        return device.to_dict()
    return {name: getattr(device, name) for name in ("backend", "key", "max_pixels", "speed", "samples")}


def load_profiles(path):
    try:
        return _profiles.read_profiles(path) if path else {}
    except OSError:
        return {}


def save_profile(path, key, speed):
    if path:
        try:
            _profiles.record_profile(path, key, speed)
        except OSError:
            pass


def profile_key(key, frames):
    start = frames if frames < 5 else (frames // 4) * 4
    end = start if frames < 5 else start + 3
    return f"{key}:frames-{start}-{end}"


def make_device(backend, key, max_pixels, speed, samples):
    return _domain.Device(backend, key, max_pixels, speed, samples)


def replace_device(devices, updated):
    for index, item in enumerate(devices):
        if item.key == updated.key:
            devices[index] = updated
            return


def remove_device(devices, key):
    devices[:] = [item for item in devices if item.key != key]


def pick(pending, device):
    return _planner.choose_task(pending, device)


def split(task, overlap):
    return _planner.split_task(task, overlap)


def plan(spec, devices, overlap):
    return _planner.plan(spec["latent_shape"][3], spec["latent_shape"][4], spec["frames"], devices, overlap)


def update_device_speed(device, task, seconds):
    return _planner.update_speed(device, task, seconds)


def assign(worker, task, workdir, retries):
    output = workdir / f"{task.id.replace('/', '_')}-{retries}-{time.monotonic_ns()}.npy"
    worker.active = (task, output, time.monotonic())
    try:
        worker.send({"op": "decode", "id": task.id, "core": list(task.core), "region": list(task.region), "frames": task.frames, "out": str(output)})
    except (BrokenPipeError, OSError):
        # 전송 중 죽은 워커도 EOF 경로에서 남은 GPU에 재배정한다.
        if worker.process.poll() is None:
            worker.process.kill()


def region_area(task):
    return _area(task)


def area_fit(task, device):
    return region_area(task) * 64 <= device.max_pixels


def check_spool(pending, workers, results, frames, limit, extra=None, bytes_per_pixel=None):
    areas = [region_area(task) for task in pending]
    if extra is not None:
        areas.append(region_area(extra))
    areas.extend(region_area(worker.active[0]) for worker in workers if worker.active)
    areas.extend((row["region"][1] - row["region"][0]) * (row["region"][3] - row["region"][2]) for row in results)
    scale = frames * 64 * 3 * 2 if bytes_per_pixel is None else bytes_per_pixel
    if scale <= 0:
        raise ValueError("출력 바이트 배율은 양수여야 합니다")
    required = sum(areas) * scale
    if required > limit:
        raise OSError(f"insufficient spool space: need {required} bytes, limit {limit} bytes")


def split_unfittable(pending, devices, overlap, workers, results, frames, limit, bytes_per_pixel=None):
    index = 0
    while index < len(pending):
        task = pending[index]
        if any(area_fit(task, device) for device in devices):
            index += 1
            continue
        children = split(task, overlap)
        if not children:
            raise RuntimeError(f"job {task.id} cannot fit any available backend")
        pending[index : index + 1] = children
        check_spool(pending, workers, results, frames, limit, bytes_per_pixel=bytes_per_pixel)
