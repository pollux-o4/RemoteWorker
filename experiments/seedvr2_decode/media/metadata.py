import json
import subprocess
from fractions import Fraction
from pathlib import Path

from safetensors import safe_open


def inspect_latent(path):
    path = Path(path).resolve()
    with safe_open(path, framework="np") as data:
        if "latent_format_version_0" not in data.keys() or "latent_tensor" not in data.keys():
            raise ValueError("SeedVR2 latent 형식 마커와 latent_tensor가 필요합니다")
        shape = data.get_slice("latent_tensor").get_shape()
    if len(shape) != 5 or shape[:2] != [1, 16] or min(shape[2:]) < 1:
        raise ValueError("latent 형상은 [1,16,T,H,W]여야 합니다")
    return {"latent_shape": shape, "native_height": shape[3] * 8, "native_width": shape[4] * 8, "max_frames": (shape[2] - 1) * 4 + 1}


def fraction(value, name):
    try:
        result = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"잘못된 {name}: {value}") from error
    if result <= 0:
        raise ValueError(f"{name}은 양수여야 합니다")
    return result


def probe_video(path, fallback_fps=None):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,r_frame_rate,time_base:frame=best_effort_timestamp,pkt_duration,duration",
        "-show_frames",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    if not data.get("streams") or not data.get("frames"):
        raise ValueError("참조 영상에 비디오 프레임이 없습니다")
    stream = data["streams"][0]
    rate = stream.get("avg_frame_rate", "0/0")
    if rate in ("0/0", "0"):
        rate = stream.get("r_frame_rate", "0/0")
    pts = [frame.get("best_effort_timestamp") for frame in data["frames"]]
    if any(value is None for value in pts) and fallback_fps is None:
        raise ValueError("원본 PTS가 없으므로 --fps로 CFR을 지정해야 합니다")
    if rate in ("0/0", "0") and fallback_fps is not None:
        rate = fallback_fps
    return {
        "fps": str(fraction(rate, "FPS")),
        "time_base": str(fraction(stream["time_base"], "time_base")),
        "pts": [int(value) for value in pts] if all(value is not None for value in pts) else [],
        "durations": [int(frame.get("pkt_duration", frame.get("duration", 0)) or 0) for frame in data["frames"]],
        "frames": len(pts),
    }


def resolve_spec(latent_path, *, frames=None, width=None, height=None, fps=None, source_video=None, metadata_path=None):
    info = inspect_latent(latent_path)
    sidecar = Path(metadata_path) if metadata_path else Path(str(latent_path) + ".json")
    if metadata_path and not sidecar.exists():
        raise FileNotFoundError(sidecar)
    metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError("메타데이터는 JSON object여야 합니다")
    source = str(Path(source_video).expanduser().resolve()) if source_video else metadata.get("source_video")
    if not source_video and source and not Path(source).is_absolute():
        source = str((sidecar.parent / source).resolve())
    reference = probe_video(source, fps) if source else {}
    count = frames if frames is not None else metadata.get("frames", reference.get("frames", info["max_frames"]))
    output_width = width if width is not None else metadata.get("width", info["native_width"])
    output_height = height if height is not None else metadata.get("height", info["native_height"])
    for value, maximum, name in (
        (count, info["max_frames"], "프레임 수"),
        (output_width, info["native_width"], "너비"),
        (output_height, info["native_height"], "높이"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"{name}은 1~{maximum} 범위 정수여야 합니다")
    rate_value = fps if fps is not None else metadata.get("fps", reference.get("fps"))
    if rate_value is None:
        raise ValueError("latent에는 FPS가 없습니다. --fps, sidecar 또는 --source-video가 필요합니다")
    rate = fraction(rate_value, "FPS")
    timing = metadata if "pts" in metadata else reference
    if fps is None and timing.get("pts"):
        pts = timing["pts"][:count]
        if len(pts) != count or any(isinstance(v, bool) or not isinstance(v, int) for v in pts):
            raise ValueError("요청 프레임 수와 원본 PTS 수가 맞지 않습니다")
        if any(b <= a for a, b in zip(pts, pts[1:], strict=False)):
            raise ValueError("원본 PTS는 엄격히 증가해야 합니다. CFR 변환은 --fps를 지정하세요")
        origin = pts[0]
        pts = [value - origin for value in pts]
        time_base = fraction(timing["time_base"], "time_base")
        durations = list(timing.get("durations", []))[:count]
        durations += [0] * (count - len(durations))
        for index in range(count):
            if isinstance(durations[index], bool) or not isinstance(durations[index], int) or durations[index] < 0:
                raise ValueError("프레임 길이는 음수가 아닌 정수 tick이어야 합니다")
            if not durations[index]:
                durations[index] = pts[index + 1] - pts[index] if index + 1 < count else max(1, round(1 / rate / time_base))
    else:
        pts = range(count)
        time_base = 1 / rate
        durations = None
    return {
        **info,
        "width": output_width,
        "height": output_height,
        "frames": count,
        "fps": str(rate),
        "time_base": str(time_base),
        "pts": pts,
        "durations": durations,
        "cfr": durations is None,
        "source_video": source,
    }
