import mmap
from pathlib import Path

import numpy as np
from configuration import DEFAULT_OVERLAP


def _fade(length, overlap, before, after):
    values = np.ones(length, dtype=np.float32)
    count = min(length, overlap)
    if count:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, count, dtype=np.float32))
        if before:
            values[:count] *= ramp
        if after:
            values[-count:] *= ramp[::-1]
    return values


def tile_weights(task, native_height, native_width, overlap):
    y0, y1, x0, x1 = (value * 8 for value in task["region"])
    return (_fade(y1 - y0, overlap, y0 > 0, y1 < native_height), _fade(x1 - x0, overlap, x0 > 0, x1 < native_width))


class Compositor:
    def __init__(self, tasks, spec, overlap=DEFAULT_OVERLAP, rows=128):
        self.spec = spec
        self.rows = rows
        self.tiles = []
        for task in tasks:
            data = np.load(Path(task["path"]), mmap_mode="r", allow_pickle=False)
            y0, y1, x0, x1 = (value * 8 for value in task["region"])
            expected = (spec["frames"], y1 - y0, x1 - x0, 3)
            if data.shape != expected or data.dtype != np.float16:
                raise ValueError(f"잘못된 작업 출력: {data.shape}, 기대 {expected}")
            wy, wx = tile_weights(task, spec["native_height"], spec["native_width"], overlap)
            self.tiles.append((data, y0, y1, x0, x1, wy, wx))

    def frame(self, index):
        height, width = self.spec["height"], self.spec["width"]
        result = np.empty((height, width, 3), dtype=np.uint8)
        for start in range(0, height, self.rows):
            end = min(height, start + self.rows)
            accum = np.zeros((end - start, width, 3), dtype=np.float32)
            weights = np.zeros((end - start, width), dtype=np.float32)
            for data, y0, y1, x0, x1, wy, wx in self.tiles:
                ya, yb, xa, xb = max(start, y0), min(end, y1), max(0, x0), min(width, x1)
                if ya >= yb or xa >= xb:
                    continue
                weight = wy[ya - y0 : yb - y0, None] * wx[None, xa - x0 : xb - x0]
                values = data[index, ya - y0 : yb - y0, xa - x0 : xb - x0].astype(np.float32)
                if not np.isfinite(values).all():
                    raise ValueError("비정상 픽셀 값이 있습니다")
                accum[ya - start : yb - start, xa:xb] += values * weight[..., None]
                weights[ya - start : yb - start, xa:xb] += weight
            if np.any(weights <= 0):
                raise ValueError("타일 결과가 전체 화면을 덮지 못합니다")
            np.divide(accum, weights[..., None], out=accum)
            result[start:end] = np.clip(accum * 255, 0, 255).astype(np.uint8)
        # 읽은 프레임의 매핑도 회수해 긴 영상에서 RSS가 출력 길이만큼 누적되지 않게 한다.
        for data, *_ in self.tiles:
            if hasattr(data._mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                data._mmap.madvise(mmap.MADV_DONTNEED)
        return result

    def close(self):
        for data, *_ in self.tiles:
            data._mmap.close()
        self.tiles.clear()
