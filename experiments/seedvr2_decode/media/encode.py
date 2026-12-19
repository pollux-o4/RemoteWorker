from fractions import Fraction

import av
from configuration import DEFAULT_OVERLAP

from .blend import Compositor


def encode_video(tasks, spec, output_path, overlap=DEFAULT_OVERLAP):
    compositor = Compositor(tasks, spec, overlap)
    time_base = Fraction(spec["time_base"])
    durations = None if spec["cfr"] else dict(zip(spec["pts"], spec["durations"], strict=False))
    try:
        with av.open(str(output_path), mode="w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=Fraction(spec["fps"]))
            stream.width, stream.height = spec["width"], spec["height"]
            stream.pix_fmt = "yuv420p" if stream.width % 2 == stream.height % 2 == 0 else "yuv444p"
            stream.time_base = time_base
            stream.codec_context.time_base = time_base
            stream.codec_context.max_b_frames = 0
            stream.options = {"crf": "18", "preset": "medium"}

            def mux(packets):
                for packet in packets:
                    packet_tb = packet.time_base or time_base
                    key = round(packet.pts * packet_tb / time_base)
                    if (durations is None and not 0 <= key < spec["frames"]) or (durations is not None and key not in durations):
                        raise ValueError("인코더 타임스탬프가 입력 프레임과 맞지 않습니다")
                    ticks = 1 if durations is None else durations[key]
                    packet.duration = max(1, round(ticks * time_base / packet_tb))
                    container.mux(packet)

            for index, pts in enumerate(spec["pts"]):
                frame = av.VideoFrame.from_ndarray(compositor.frame(index), format="rgb24")
                frame.pts, frame.time_base = pts, time_base
                mux(stream.encode(frame))
            mux(stream.encode())
    finally:
        compositor.close()
