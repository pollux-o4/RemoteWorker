"""공간 분할과 이기종 GPU의 완료시간 예측."""

import math

from configuration import DEFAULT_OVERLAP

from .domain import Device, Task


def _area(rect):
    y0, y1, x0, x1 = rect
    return (y1 - y0) * (x1 - x0)


def _halo(overlap_pixels):
    if overlap_pixels < 0:
        raise ValueError("overlap_pixels must be non-negative")
    return overlap_pixels // 16


def _region(core, height, width, overlap_pixels):
    y0, y1, x0, x1 = core
    halo = _halo(overlap_pixels)
    return (max(0, y0 - halo), min(height, y1 + halo), max(0, x0 - halo), min(width, x1 + halo))


def _work(task):
    # shortcut: 픽셀×프레임으로 비용을 근사해 커널 고정비·종횡비 차이는 미반영, 실측 오차가 커지면 형상별 프로파일 검토
    return _area(task.region) * 64 * task.frames


def _fits(task, device):
    return _area(task.region) * 64 <= device.max_pixels


def split_task(task: Task, overlap_pixels: int = DEFAULT_OVERLAP) -> list[Task]:
    """긴 core 축을 반분하고 각 자식의 겹침 영역을 다시 계산한다."""
    y0, y1, x0, x1 = task.core
    height, width = y1 - y0, x1 - x0
    if height <= 1 and width <= 1:
        return []
    if height >= width and height > 1:
        mid = y0 + height // 2
        cores = ((y0, mid, x0, x1), (mid, y1, x0, x1))
    else:
        mid = x0 + width // 2
        cores = ((y0, y1, x0, mid), (y0, y1, mid, x1))
    halo = _halo(overlap_pixels)
    ry0, ry1, rx0, rx1 = task.region
    children = []
    for i, core in enumerate(cores):
        cy0, cy1, cx0, cx1 = core
        region = (max(ry0, cy0 - halo), min(ry1, cy1 + halo), max(rx0, cx0 - halo), min(rx1, cx1 + halo))
        children.append(Task(f"{task.id}.{i}", core, region, task.frames))
    if any(_area(child.region) >= _area(task.region) for child in children):
        return []
    return children


def choose_task(pending: list[Task], device: Device) -> Task | None:
    eligible = [task for task in pending if _fits(task, device)]
    selected = max(eligible, key=lambda task: (_work(task) / device.speed, task.id), default=None)
    if selected is not None:
        pending.remove(selected)
    return selected


def update_speed(device: Device, task: Task, seconds: float) -> Device:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive")
    measured = _work(task) / seconds
    speed = measured if device.samples == 0 else 0.25 * measured + 0.75 * device.speed
    return Device(device.backend, device.key, device.max_pixels, speed, device.samples + 1)


def _cuts(length, count, weights=None):
    if count > length:
        return None
    weights = weights or [1.0] * count
    scale = max(weights)
    weights = [weight / scale for weight in weights]
    total = sum(weights)
    cuts, cumulative = [0], 0.0
    for weight in weights[:-1]:
        cumulative += weight
        point = round(length * cumulative / total)
        point = max(cuts[-1] + 1, min(point, length - (count - len(cuts))))
        cuts.append(point)
    cuts.append(length)
    return list(zip(cuts, cuts[1:], strict=False))


def _layout(height, width, frames, rows, cols, overlap, weighted=False, speeds=None):
    if rows > height or cols > width:
        return []
    speeds = sorted(speeds or [], reverse=True)
    yweights = speeds[:rows] if weighted and rows <= len(speeds) else None
    xweights = speeds[:cols] if weighted and cols <= len(speeds) else None
    ys, xs = _cuts(height, rows, yweights), _cuts(width, cols, xweights)
    tasks = []
    for row, (y0, y1) in enumerate(ys):
        for col, (x0, x1) in enumerate(xs):
            core = (y0, y1, x0, x1)
            tasks.append(Task(f"t{row}_{col}", core, _region(core, height, width, overlap), frames))
    return tasks


def _estimate(tasks, devices):
    if any(not any(_fits(task, device) for device in devices) for task in tasks):
        return None
    loads = [0.0] * len(devices)
    # 실제 배정과 같은 큰 작업 우선 순서로 큰 GPU의 자리를 먼저 확보한다.
    ordered = sorted(tasks, key=_work, reverse=True)
    for task in ordered:
        eligible = [i for i, device in enumerate(devices) if _fits(task, device)]
        index = min(eligible, key=lambda i: loads[i] + _work(task) / devices[i].speed)
        loads[index] += _work(task) / devices[index].speed
    makespan = max(loads, default=0.0)
    core_work = sum(_area(task.core) for task in tasks) * 64 * tasks[0].frames
    total_work = sum(_work(task) for task in tasks)
    halo_cost = max(0.0, total_work - core_work) / max(d.speed for d in devices)
    return makespan + halo_cost


def plan(height: int, width: int, frames: int, devices: list[Device], overlap_pixels: int = DEFAULT_OVERLAP) -> list[Task]:
    """메모리에 맞는 직사각 분할 중 예상 완료시간이 가장 짧은 후보를 선택한다."""
    if height < 1 or width < 1 or frames < 1 or not devices:
        raise ValueError("positive dimensions, frames, and at least one device are required")
    if any(d.max_pixels < 1 or not math.isfinite(d.speed) or d.speed <= 0 for d in devices):
        raise ValueError("devices need positive max_pixels and speed")
    _halo(overlap_pixels)
    minimum_tiles = math.ceil(height * width * 64 / min(d.max_pixels for d in devices))
    cap = min(max(4, 2 * minimum_tiles, 2 * len(devices)), 64, height * width)
    candidates = [_layout(height, width, frames, 1, 1, overlap_pixels)]
    speeds = [d.speed for d in devices]
    for count in range(2, cap + 1):
        for rows, cols in ((count, 1), (1, count)):
            for weighted in (False, True):
                candidates.append(_layout(height, width, frames, rows, cols, overlap_pixels, weighted, speeds))
    for rows in range(2, cap + 1):
        for cols in range(2, cap // rows + 1):
            for weighted in (False, True):
                candidates.append(_layout(height, width, frames, rows, cols, overlap_pixels, weighted, speeds))
    best, best_score = None, float("inf")
    for tasks in candidates:
        score = _estimate(tasks, devices) if tasks else None
        if score is not None and (score < best_score or (score == best_score and len(tasks) < len(best))):
            best, best_score = tasks, score
    if best is None:
        # 매우 큰 영상은 탐색 후보 수를 늘리는 대신 필요한 영역만 재귀 분할한다.
        pending = [_layout(height, width, frames, 1, 1, overlap_pixels)[0]]
        best = []
        while pending:
            task = pending.pop()
            if any(_fits(task, device) for device in devices):
                best.append(task)
                continue
            children = split_task(task, overlap_pixels)
            if not children:
                raise ValueError("overlap 포함 최소 작업도 GPU 메모리에 맞지 않습니다")
            pending.extend(children)
    return best
