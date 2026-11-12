import contextlib
import hashlib
import json
import os
import pathlib
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from configuration import load_settings as load_config

from runtime.stream import stream_decode


def emit(event):
    print(json.dumps(event, separators=(",", ":")), flush=True)


def load_runtime(backend, latent_path, settings_path):
    settings = load_config(settings_path)
    runtime_root = pathlib.Path(settings["runtime_root"])
    comfy_root = runtime_root / f"comfyui-{backend}"
    if backend == "amd":
        os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    else:
        os.environ.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)
    sys.path.insert(0, str(comfy_root))
    import comfy.options

    comfy.options.enable_args_parsing()
    sys.argv = [
        sys.argv[0],
        "--fp16-vae",
        "--fast",
        "fp16_accumulation",
        "--use-ck-attention",
        "--reserve-vram",
        str(settings["reserve_vram_gb"]),
        "--async-offload",
        "2",
    ]
    import comfy.model_management
    import comfy.sd
    import comfy.utils
    import torch
    from safetensors import safe_open

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU backend is unavailable")
    vae_path = pathlib.Path(settings["vae_path"])
    patcher = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path)))
    vae = patcher
    # shortcut: Comfy ModelPatcher 종료 시 비치명 경고가 남을 수 있음, 해당 runtime 업데이트 때 재확인
    comfy.model_management.load_models_gpu([vae.patcher])
    stage = vae.first_stage_model
    stage.device = device
    if backend == "amd":
        stage.slicing_latent_min_size = 2

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    props = torch.cuda.get_device_properties(device)
    gpu_name = props.name
    version = torch.__version__
    accelerator_version = torch.version.hip or torch.version.cuda or "none"
    stat = vae_path.stat()
    worker_mtime = pathlib.Path(__file__).stat().st_mtime_ns
    stream_mtime = pathlib.Path(__file__).with_name("stream.py").stat().st_mtime_ns
    key_data = "|".join(
        (
            backend,
            gpu_name,
            version,
            accelerator_version,
            str(stat.st_size),
            str(stat.st_mtime_ns),
            str(worker_mtime),
            str(stream_mtime),
            "FP16",
            "stream-gpu-cache-v2",
        )
    )
    key = hashlib.sha256(key_data.encode()).hexdigest()
    reserve_bytes = int(float(settings["reserve_vram_gb"]) * 1024**3)
    from comfy.ldm.seedvr.constants import SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL, SEEDVR2_DECODE_BYTES_PER_FRAME_PIXEL, SEEDVR2_DECODE_FIXED_BYTES

    with safe_open(str(latent_path), framework="pt", device="cpu") as data:
        latent_count = data.get_slice("latent_tensor").get_shape()[2]
    # 시간 캐시도 VRAM에 포함해 RAM 스왑을 피하고, 실제 OOM이면 영역을 재분할한다.
    per_pixel = SEEDVR2_DECODE_BYTES_PER_FRAME_PIXEL
    if latent_count > 1:
        per_pixel += SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL
    budget = max(0, free_bytes - reserve_bytes - SEEDVR2_DECODE_FIXED_BYTES)
    capacity = max(64, int(budget * 0.8 / per_pixel))
    max_pixels = min(capacity, settings.get("max_task_pixels", capacity))
    settings["max_pixels"] = int(max_pixels)
    return (
        settings,
        torch,
        safe_open,
        vae,
        {
            "event": "ready",
            "backend": backend,
            "key": key,
            "gpu_name": gpu_name,
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
            "max_pixels": int(max_pixels),
        },
    )


def is_torch_oom(error, torch):
    oom_types = tuple(t for t in (getattr(torch.cuda, "OutOfMemoryError", None), getattr(torch, "OutOfMemoryError", None)) if isinstance(t, type))
    return bool(oom_types) and isinstance(error, oom_types)


def execute(task, latent_path, settings, torch, safe_open, vae, backend):
    if task.get("op") != "decode":
        raise ValueError("op must be decode")
    task_id = task["id"]
    output_path = pathlib.Path(task["out"])
    with safe_open(str(latent_path), framework="pt", device="cpu") as data:
        if "latent_format_version_0" not in data.keys():
            raise ValueError("latent_format_version_0 marker is required")
        latent = data.get_slice("latent_tensor")
        shape = tuple(latent.get_shape())
        if len(shape) != 5 or shape[0] != 1 or shape[1] != 16:
            raise ValueError("latent_tensor must have shape (1,16,T,H,W)")
        region = task["region"]
        if len(region) != 4:
            raise ValueError("region must be [y0,y1,x0,x1]")
        y0, y1, x0, x1 = map(int, region)
        if not (0 <= y0 < y1 <= shape[-2] and 0 <= x0 < x1 <= shape[-1]):
            raise ValueError("region is outside latent bounds")
        frames = int(task["frames"])
        if not 1 <= frames <= 4 * shape[2] - 3:
            raise ValueError(f"frames must be between 1 and {4 * shape[2] - 3}")
        pixel_area = (y1 - y0) * (x1 - x0) * 64
        if pixel_area > settings["max_pixels"]:
            raise ValueError("region exceeds max_pixels")
        stats = stream_decode(vae, latent, [y0, y1, x0, x1], frames, output_path, backend)
    torch.cuda.synchronize()
    return {"event": "done", "id": task_id, "path": str(output_path), **stats}


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("amd", "nvidia"):
        print("usage: worker.py <backend amd|nvidia> <latent_path> <settings_path>", file=sys.stderr)
        return 2
    backend, latent_path, settings_path = sys.argv[1:]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            settings, torch, safe_open, vae, ready = load_runtime(backend, latent_path, settings_path)
    except Exception as error:
        emit({"event": "error", "error": f"startup failed: {type(error).__name__}: {error}"})
        print(traceback.format_exc(), file=sys.stderr, end="")
        return 1
    emit(ready)
    for line in sys.stdin:
        task = None
        try:
            torch.cuda.reset_peak_memory_stats()
            task = json.loads(line)
            if task.get("op") == "stop":
                return 0
            with contextlib.redirect_stdout(sys.stderr):
                result = execute(task, latent_path, settings, torch, safe_open, vae, backend)
            emit(result)
        except Exception as error:
            task_id = task.get("id") if isinstance(task, dict) else None
            if is_torch_oom(error, torch):
                if isinstance(task, dict) and task.get("out"):
                    pathlib.Path(task["out"]).unlink(missing_ok=True)
                torch.cuda.empty_cache()
                import gc

                gc.collect()
                emit({"event": "oom", "id": task_id, "error": str(error)})
            else:
                emit({"event": "error", "id": task_id, "error": f"{type(error).__name__}: {error}"})
                print(traceback.format_exc(), file=sys.stderr, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
