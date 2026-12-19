import mmap
import os
import time


def temporal_slices(latent_count, slice_size):
    if latent_count < 1 or slice_size < 1:
        raise ValueError("latent_count and slice_size must be positive")
    first_end = min(latent_count, 1 + slice_size)
    return [(0, first_end, "INITIALIZING")] + [(start, min(start + slice_size, latent_count), "ACTIVE") for start in range(first_end, latent_count, slice_size)]


def output_frames(latent_count):
    if latent_count < 1:
        raise ValueError("latent_count must be positive")
    return 4 * latent_count - 3


def validate_frame_count(frames, latent_count):
    maximum = output_frames(latent_count)
    if not 1 <= frames <= maximum:
        raise ValueError(f"frames must be between 1 and {maximum}")
    return maximum


def _validate_region(region, height, width):
    if len(region) != 4:
        raise ValueError("region must be [y0,y1,x0,x1]")
    y0, y1, x0, x1 = map(int, region)
    if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
        raise ValueError("region is outside latent bounds")
    return y0, y1, x0, x1


def flush_output_chunk(output):
    output.flush()
    advice = getattr(output._mmap, "madvise", None)
    dontneed = getattr(mmap, "MADV_DONTNEED", None)
    if advice is not None and dontneed is not None:
        advice(dontneed)
    else:
        # shortcut: OS가 MADV_DONTNEED를 지원하지 않으면 mmap 페이지 회수가 지연될 수 있음, 해당 OS에서 장시간 처리 RSS 확인 시 재검토
        return


def stream_decode(vae, latent_slice, region, frames, out_path, backend):
    """인과 캐시를 유지하며 시간 조각을 디코딩하고 디스크에 순서대로 쓴다."""
    import comfy.model_management
    import numpy as np
    import torch
    from comfy.ldm.seedvr.vae import CausalMemoryCache, MemoryState

    stage = vae.first_stage_model
    shape = tuple(latent_slice.get_shape()) if hasattr(latent_slice, "get_shape") else tuple(latent_slice.shape)
    if len(shape) != 5 or shape[0] != 1 or shape[1] != 16:
        raise ValueError("latent_tensor must have shape (1,16,T,H,W)")
    _, _, latent_count, latent_h, latent_w = shape
    max_frames = validate_frame_count(int(frames), latent_count)
    y0, y1, x0, x1 = _validate_region(region, latent_h, latent_w)
    slice_size = 2 if backend == "amd" else 1
    if backend not in ("amd", "nvidia"):
        raise ValueError("backend must be amd or nvidia")
    expected_shape = (frames, (y1 - y0) * 8, (x1 - x0) * 8, 3)
    output = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=expected_shape)
    cache = None
    start_time = time.monotonic()
    decoded_cursor = write_cursor = 0
    try:
        stage.device = torch.device("cuda")
        # 인과 캐시를 GPU에 유지한다. RAM 여유에 의존하는 자동 offload는 스왑 병목을 만든다.
        cache = CausalMemoryCache(offload=False)
        with torch.inference_mode(), comfy.model_management.cuda_device_context(stage.device):
            for start, end, state_name in temporal_slices(latent_count, slice_size):
                piece = latent_slice[0:1, :, start:end, y0:y1, x0:x1].to(device=stage.device, dtype=torch.float16)
                if state_name == "INITIALIZING":
                    decoded_latent = stage._unscaled(piece)
                    if decoded_latent.device != stage.device:
                        decoded_latent = decoded_latent.to(stage.device)
                    state = MemoryState.DISABLED if latent_count == 1 else MemoryState.INITIALIZING
                    decoded = stage._decode(decoded_latent, memory_state=state, memory_cache=None if latent_count == 1 else cache)
                else:
                    decoded_latent = stage._unscaled(piece)
                    decoded = stage._decode(decoded_latent, memory_state=MemoryState.ACTIVE, memory_cache=cache)
                cpu = decoded.to(device="cpu", dtype=torch.float32)
                pixels = vae.process_output(cpu).movedim(1, -1)[0].numpy()
                expected_piece = 4 * (end - start) - (3 if state_name == "INITIALIZING" else 0)
                if pixels.shape != (expected_piece, expected_shape[1], expected_shape[2], 3):
                    raise ValueError(f"decoded slice shape is inconsistent: {pixels.shape}")
                if not np.isfinite(pixels).all():
                    raise ValueError("decoded output contains non-finite values")
                decoded_end = decoded_cursor + pixels.shape[0]
                write_start = min(decoded_cursor, frames)
                wanted = max(0, min(decoded_end, frames) - write_start)
                if wanted:
                    offset = write_start - decoded_cursor
                    output[write_start : write_start + wanted] = pixels[offset : offset + wanted].astype(np.float16, copy=False)
                    write_cursor += wanted
                flush_output_chunk(output)
                decoded_cursor = decoded_end
                del piece, decoded_latent, decoded, cpu, pixels
                if write_cursor == frames:
                    break
        if decoded_cursor < frames or decoded_cursor > max_frames or write_cursor != frames:
            raise ValueError(f"decoded {decoded_cursor} frames; expected {max_frames}")
        flush_output_chunk(output)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        return {"seconds": time.monotonic() - start_time, "peak_bytes": peak, "frames": write_cursor, "region": [y0, y1, x0, x1]}
    except BaseException:
        try:
            output.flush()
        finally:
            output._mmap.close()
            del output
            if os.path.exists(out_path):
                os.unlink(out_path)
        raise
    finally:
        if cache is not None:
            cache.free()
        if "output" in locals():
            output.flush()
            output._mmap.close()
            del output
