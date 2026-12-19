"""상주 워커 풀과 완료 순서 기반 디코딩 스케줄러."""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile
import time
from statistics import median

from configuration import load_defaults

from .controller_runtime import (
    Worker,
    area_fit,
    as_dict,
    assign,
    check_spool,
    load_profiles,
    make_device,
    pick,
    plan,
    profile_key,
    region_area,
    remove_device,
    replace_device,
    save_profile,
    split,
    split_unfittable,
    task_dict,
    update_device_speed,
)


# shortcut: 실험 Python 스케줄러 정책, 정식 노드 승격 전 실행 순서·잠금·원자 I/O를 Rust로 이관
def run_jobs(latent_path, spec: dict, settings: dict, temp_dir: pathlib.Path, worker_script: pathlib.Path | None = None) -> dict:
    """GPU별 모델을 상주시켜 latent 공간 영역 작업을 실행한다."""
    started = time.monotonic()
    settings = {**load_defaults(), **settings}
    temp_dir = pathlib.Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="scheduler-", dir=temp_dir))
    settings_path = workdir / "settings.json"
    overlap = int(settings["overlap"])
    timeout = float(settings["worker_timeout_seconds"])
    profiles_path = settings.get("profile_path", workdir / "profiles.json")
    workers, devices, pending, results = [], [], [], []
    retries = 0
    startup_errors = {}
    try:
        settings_path.write_text(json.dumps(settings), encoding="utf-8")
        profile_data = load_profiles(profiles_path)
        for backend in settings.get("backends", []):
            log_path = workdir / f"{backend}.log"
            if worker_script is None:
                command = [
                    str(pathlib.Path(settings["runtime_root"]) / "venvs" / backend / "bin" / "python"),
                    str(settings.get("worker_script", pathlib.Path(__file__).resolve().parent.parent / "runtime" / "worker.py")),
                ]
            else:
                command = [sys.executable, str(pathlib.Path(worker_script).resolve())]
            try:
                worker = Worker(backend, command, pathlib.Path(latent_path).resolve(), settings_path, log_path, timeout)
                workers.append(worker)
            except OSError:
                continue

        # GPU별 준비 상태를 따로 받아 사용 가능한 장치만 남긴다.
        waiting = set(workers)
        while waiting:
            progressed = False
            for worker in list(waiting):
                event = worker.read_event(time.monotonic() + 0.05)
                if event is None:
                    if timeout > 0 and time.monotonic() - worker.started > timeout:
                        worker.process.kill()
                        worker.process.wait()
                        waiting.remove(worker)
                    continue
                progressed = True
                if event.get("event") == "ready":
                    if event.get("backend") != worker.backend:
                        raise RuntimeError(f"worker backend mismatch for {worker.backend}")
                    key = str(event["key"])
                    profile = profile_data.get(profile_key(key, spec["frames"]), {})
                    initial_speed = settings.get("initial_speeds", {}).get(worker.backend, 1.0)
                    initial_samples = int(worker.backend in settings.get("initial_speeds", {}))
                    device = make_device(
                        worker.backend, key, int(event["max_pixels"]), float(profile.get("speed", initial_speed)), int(profile.get("samples", initial_samples))
                    )
                    worker.device = device
                    devices.append(device)
                    waiting.remove(worker)
                else:
                    startup_errors[worker.backend] = event.get("error", str(event))
                    waiting.remove(worker)
            if not progressed and all(w.process.poll() is not None for w in waiting):
                waiting.clear()
        if not devices:
            details = "\n".join(f"{w.backend}: {startup_errors.get(w.backend, 'startup timeout')}" for w in workers)
            raise RuntimeError(f"no available backend{': ' + details if details else ''}")

        # 한 GPU만 기록이 있어도 미측정 GPU를 속도 1로 취급해 영구 배제하지 않는다.
        known = [device.speed for device in devices if device.samples]
        initial_speed = median(known) if known else 1.0
        for worker in workers:
            if worker.device and not worker.device.samples:
                device = worker.device
                worker.device = make_device(device.backend, device.key, device.max_pixels, initial_speed, 0)
                replace_device(devices, worker.device)
        pending = list(plan(spec, devices, overlap))
        spool_scale = settings.get("spool_bytes_per_latent_pixel")
        max_spool = int(settings.get("max_spool_bytes", max(0, shutil.disk_usage(temp_dir).free - 256 * 1024 * 1024)))
        check_spool(pending, workers, results, spec["frames"], max_spool, bytes_per_pixel=spool_scale)
        for worker in sorted(workers, key=lambda w: w.device.speed if w.device else 0, reverse=True):
            if worker.device:
                task = pick(pending, worker.device)
                if task is not None:
                    assign(worker, task, workdir, retries)

        while pending or any(w.active is not None for w in workers):
            progressed = False
            for worker in workers:
                if worker.device is None:
                    continue
                if timeout > 0 and worker.active and time.monotonic() - worker.active[2] > timeout:
                    worker.process.kill()
                    worker.process.wait()
                event = worker.read_event(time.monotonic() + 0.02) if worker.active else None
                if event is None:
                    continue
                progressed = True
                if event.get("event") == "done":
                    task, output, began = worker.active
                    event_path = pathlib.Path(event.get("path", "")).resolve()
                    if event.get("id") != task.id or event_path != output.resolve() or not event_path.is_file():
                        raise RuntimeError(f"{worker.backend} returned invalid completion for {task.id}")
                    elapsed = float(event["seconds"])
                    updated = update_device_speed(worker.device, task, elapsed)
                    replace_device(devices, updated)
                    worker.device = updated
                    save_profile(profiles_path, profile_key(updated.key, spec["frames"]), updated.speed)
                    row = task_dict(task)
                    row.update(path=str(pathlib.Path(event["path"]).resolve()), backend=worker.backend, seconds=elapsed)
                    results.append(row)
                    worker.active = None
                elif event.get("event") == "oom":
                    task, output, _ = worker.active
                    if event.get("id") != task.id:
                        raise RuntimeError(f"{worker.backend} returned invalid OOM for {task.id}")
                    pathlib.Path(output).unlink(missing_ok=True)
                    worker.active = None
                    reduced = min(worker.device.max_pixels - 1, max(64, region_area(task) * 64 // 2))
                    worker.device = make_device(worker.device.backend, worker.device.key, reduced, worker.device.speed, worker.device.samples)
                    replace_device(devices, worker.device)
                    children = split(task, overlap)
                    if children:
                        pending[0:0] = children
                        retries += 1
                        check_spool(pending, workers, results, spec["frames"], max_spool, bytes_per_pixel=spool_scale)
                    elif not any(d.backend != worker.backend and area_fit(task, d) for d in devices):
                        raise RuntimeError(f"job {task.id} cannot be split or assigned to another backend: {event.get('error', 'OOM')}")
                    else:
                        pending.insert(0, task)
                        retries += 1
                elif event.get("event") in ("error", "protocol_error"):
                    task = worker.active[0]
                    raise RuntimeError(f"{worker.backend} failed job {task.id}: {event.get('error', event)}")
                elif event.get("event") == "eof":
                    task, output, _ = worker.active
                    pathlib.Path(output).unlink(missing_ok=True)
                    worker.active = None
                    pending.insert(0, task)
                    remove_device(devices, worker.device.key)
                    worker.device = None
                    retries += 1
                else:
                    raise RuntimeError(f"{worker.backend} returned unknown event: {event}")
            for worker in sorted(workers, key=lambda w: w.device.speed if w.device else 0, reverse=True):
                if worker.device and worker.active is None:
                    split_unfittable(pending, devices, overlap, workers, results, spec["frames"], max_spool, spool_scale)
                    task = pick(pending, worker.device)
                    if task is not None:
                        check_spool(pending, workers, results, spec["frames"], max_spool, task, spool_scale)
                        assign(worker, task, workdir, retries)
            if pending and not any(w.device and w.active for w in workers) and not any(w.device for w in workers):
                raise RuntimeError("no available backend for remaining jobs")
            if pending and not any(w.active for w in workers) and not any(area_fit(task, device) for task in pending for device in devices):
                raise RuntimeError("no available backend can handle remaining jobs")
            if pending and not progressed:
                time.sleep(0.005)
        return {"tasks": results, "devices": [as_dict(d) for d in devices], "seconds": time.monotonic() - started, "retries": retries}
    except BaseException:
        for worker in workers:
            if worker.active:
                pathlib.Path(worker.active[1]).unlink(missing_ok=True)
        raise
    finally:
        for worker in workers:
            worker.stop()
        if sys.exc_info()[0]:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            for path in workdir.glob("*.log"):
                path.unlink(missing_ok=True)
            settings_path.unlink(missing_ok=True)
            if profiles_path == workdir / "profiles.json":
                pathlib.Path(profiles_path).unlink(missing_ok=True)
                pathlib.Path(str(profiles_path) + ".lock").unlink(missing_ok=True)
            try:
                workdir.rmdir()
            except OSError:
                pass
