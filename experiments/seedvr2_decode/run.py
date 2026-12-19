"""SeedVR2 latent 분산 디코더 실험 CLI."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from configuration import load_settings as load_config

HERE = Path(__file__).resolve().parent


def argument_parser():
    parser = argparse.ArgumentParser(description="SeedVR2 latent 분산 디코딩 실험")
    parser.add_argument("latent_file", nargs="?")
    parser.add_argument("output_mp4", nargs="?")
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--vae-path", type=Path)
    parser.add_argument("--profile-path", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--backends", help="amd,nvidia 또는 단일 backend")
    parser.add_argument("--max-tile-mp", type=float, help="GPU 작업당 최대 공간 MP")
    parser.add_argument("--worker-timeout", type=float, help="작업 무응답 제한 초, 0은 무제한")
    parser.add_argument("--frames", type=int, help="원본 프레임 수; 패딩 프레임 제거")
    parser.add_argument("--width", type=int, help="출력 크롭 너비")
    parser.add_argument("--height", type=int, help="출력 크롭 높이")
    parser.add_argument("--fps", help="CFR FPS, 예: 30000/1001")
    parser.add_argument("--source-video", help="원본 FPS와 프레임 간 PTS를 읽을 영상")
    parser.add_argument("--metadata", help="latent sidecar JSON")
    parser.add_argument("--plan-only", action="store_true", help="GPU를 실행하지 않는 추정 계획")
    parser.add_argument("--self-test", action="store_true")
    return parser


def _path_value(value, name):
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError(f"{name} 경로가 비어 있거나 잘못되었습니다")
    return Path(value).expanduser().resolve()


def load_settings(args, environ=None, *, validate_runtime=False):
    settings = load_config(args.settings, environ)
    if args.runtime_root is not None:
        settings["runtime_root"] = str(args.runtime_root)
    if args.vae_path is not None:
        settings["vae_path"] = str(args.vae_path)
    if args.profile_path is not None:
        settings["profile_path"] = str(args.profile_path)
    if args.backends is not None:
        settings["backends"] = args.backends.split(",")
    if args.max_tile_mp is not None:
        if not math.isfinite(args.max_tile_mp) or args.max_tile_mp <= 0:
            raise ValueError("max-tile-mp는 유한 양수여야 합니다")
        settings["max_task_pixels"] = max(64, int(args.max_tile_mp * 1_000_000))
    if args.worker_timeout is not None:
        if not math.isfinite(args.worker_timeout) or args.worker_timeout < 0:
            raise ValueError("worker-timeout은 0 이상의 유한 값이어야 합니다")
        settings["worker_timeout_seconds"] = args.worker_timeout

    backends = settings.get("backends")
    if not isinstance(backends, list) or not backends or any(backend not in {"amd", "nvidia"} for backend in backends) or len(set(backends)) != len(backends):
        raise ValueError("backends는 중복 없이 amd,nvidia 중 하나 이상이어야 합니다")
    overlap = settings.get("overlap")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap은 0 이상의 정수여야 합니다")
    for key in ("reserve_vram_gb", "worker_timeout_seconds"):
        value = settings.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key}는 0 이상의 유한 수여야 합니다")
    for key in ("runtime_root", "vae_path"):
        if validate_runtime and key in settings:
            settings[key] = str(_path_value(settings[key], key))
    if "profile_path" in settings:
        settings["profile_path"] = str(_path_value(settings["profile_path"], "profile_path"))
    else:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
        settings["profile_path"] = str((cache_root / "remoteworker" / "seedvr2_decode" / "profiles.json").resolve())
    return settings


def self_test():
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test*.py", top_level_dir=str(HERE))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)


def preflight(spec, output, settings):
    runtime_root = _path_value(settings.get("runtime_root"), "runtime_root")
    vae_path = _path_value(settings.get("vae_path"), "vae_path")
    if not runtime_root.is_dir():
        raise FileNotFoundError(f"runtime_root 디렉터리가 없습니다: {runtime_root}")
    if not vae_path.is_file():
        raise FileNotFoundError(f"VAE 파일이 없습니다: {vae_path}")
    for backend in settings["backends"]:
        interpreter = runtime_root / "venvs" / backend / "bin" / "python"
        if not interpreter.is_file():
            raise FileNotFoundError(f"backend Python이 없습니다: {interpreter}")
        if not (runtime_root / f"comfyui-{backend}").is_dir():
            raise FileNotFoundError(f"ComfyUI runtime이 없습니다: {runtime_root / f'comfyui-{backend}'}")
    if output.exists():
        raise FileExistsError(f"출력 파일이 이미 있습니다: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise OSError("FFmpeg와 FFprobe가 필요합니다")
    free = shutil.disk_usage(output.parent).free - 256 * 1024**2
    minimum = spec["native_width"] * spec["native_height"] * spec["frames"] * 6
    if minimum > free:
        raise OSError(f"디코딩 임시 디스크 부족: 최소 {minimum} bytes, 여유 {free} bytes")
    settings["max_spool_bytes"] = min(settings.get("max_spool_bytes", free), free)
    import psutil

    if spec["width"] * spec["height"] * 8 > psutil.virtual_memory().available // 2:
        raise OSError("최종 프레임을 합성할 RAM이 부족합니다")
    from fractions import Fraction

    import av

    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height = spec["width"], spec["height"]
    codec.pix_fmt = "yuv420p" if codec.width % 2 == codec.height % 2 == 0 else "yuv444p"
    codec.time_base = Fraction(spec["time_base"])
    codec.framerate = Fraction(spec["fps"])
    codec.open()
    del codec


def execute(latent, output, spec, settings):
    from media.encode import encode_video
    from scheduling.controller import run_jobs

    started = time.monotonic()
    preflight(spec, output, settings)
    with tempfile.TemporaryDirectory(prefix=".seedvr-schedule-", dir=output.parent) as directory:
        temporary = Path(directory)
        result = run_jobs(latent, spec, settings, temporary)
        encoded = temporary / "complete.mp4"
        encode_video(result["tasks"], spec, encoded, settings["overlap"])
        os.link(encoded, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "wall_seconds": time.monotonic() - started,
                "decode_seconds": result["seconds"],
                "tasks": len(result["tasks"]),
                "retries": result["retries"],
                "frames": spec["frames"],
                "width": spec["width"],
                "height": spec["height"],
                "fps": spec["fps"],
                "timing": "cfr" if spec["cfr"] else "vfr",
                "devices": result["devices"],
            },
            ensure_ascii=False,
        )
    )


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.latent_file or (not args.output_mp4 and not args.plan_only):
        parser.error("latent_file과 output_mp4가 필요합니다")
    from media.metadata import resolve_spec

    latent = Path(args.latent_file).expanduser().resolve()
    spec = resolve_spec(
        latent, frames=args.frames, width=args.width, height=args.height, fps=args.fps, source_video=args.source_video, metadata_path=args.metadata
    )
    settings = load_settings(args, validate_runtime=not args.plan_only)
    if args.plan_only:
        from scheduling.domain import Device
        from scheduling.planner import plan

        capacity = settings.get("max_task_pixels", 2_000_000)
        devices = [Device(name, name, capacity, 1.0) for name in settings["backends"]]
        tasks = plan(spec["latent_shape"][3], spec["latent_shape"][4], spec["frames"], devices, settings["overlap"])
        print(
            json.dumps(
                {"estimated_only": True, "gpu_memory_probed": False, "frames": spec["frames"], "fps": spec["fps"], "tasks": [task.to_dict() for task in tasks]},
                ensure_ascii=False,
            )
        )
        return
    if not args.output_mp4:
        parser.error("output_mp4가 필요합니다")
    execute(latent, Path(args.output_mp4).expanduser().resolve(), spec, settings)


if __name__ == "__main__":
    main()
