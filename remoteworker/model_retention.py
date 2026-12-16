"""Prompt ownership, next-queue protection and Rust eviction planning."""

from __future__ import annotations

import logging
from typing import Any

from . import model_cache
from .model_requirements import graph_model_requirements

_active: dict[Any, tuple[list[dict[str, Any]], bool, tuple[str, ...]]] = {}
_logger = logging.getLogger(__name__)


def _prompt_queue(executor: Any) -> Any:
    host = getattr(executor, "_remoteworker_host", None)
    queue = getattr(host, "queue", None) if host is not None else None
    if queue is not None:
        return queue
    return getattr(getattr(executor, "server", None), "prompt_queue", None)


def _queue_head(executor: Any) -> tuple[Any, bool]:
    queue = _prompt_queue(executor)
    if queue is None:
        return None, False
    mutex, pending = getattr(queue, "mutex", None), getattr(queue, "queue", None)
    if mutex is None or not isinstance(pending, list):
        return None, True
    try:
        with mutex:
            head = min(enumerate(pending), key=lambda item: (item[1][0], item[0]))[1] if pending else None
            return (head[2] if head is not None and len(head) > 2 else None), head is not None and len(head) <= 2
    except (IndexError, KeyError, TypeError, AttributeError):
        return None, True


def _protected(executor: Any, current: list[dict[str, Any]], unknown: bool):
    current_signatures = {item["signature"] for item in current if item.get("signature") is not None}
    active_signatures, next_signatures = set(), set()
    active_lineage = set()
    reasons = set()
    if unknown:
        reasons.add("current_graph_unresolved")
    for other, (requirements, unresolved, why) in tuple(_active.items()):
        if other is executor:
            continue
        active_signatures.update(item["signature"] for item in requirements if item.get("signature") is not None)
        if unresolved:
            reasons.update(why or ("active_graph_unresolved",))
        active_lineage.update(model_cache.active_lineage({other}))
    head, queue_unknown = _queue_head(executor)
    if head is not None:
        queued, unresolved, why = graph_model_requirements(head, model_cache.node_classes(executor))
        next_signatures.update(item["signature"] for item in queued if item.get("signature") is not None)
        if unresolved:
            reasons.update(why or ("next_graph_unresolved",))
    if queue_unknown:
        reasons.add("queue_snapshot_unavailable")
    return current_signatures, active_signatures, next_signatures, active_lineage, reasons


def _evict(
    executor: Any,
    current: list[dict[str, Any]],
    unknown: bool,
    why: tuple[str, ...] = (),
    targets: set[str] | None = None,
    phase: str = "before_loader",
) -> int:
    from ._native import plan_model_evictions

    current_signatures, active_signatures, next_signatures, active_lineage, reasons = _protected(executor, current, unknown)
    candidates, entries = model_cache.snapshot(executor, bool(reasons), targets)
    if reasons:
        _logger.debug("RemoteWorker model retention preserved unresolved inventory reasons=%s", ",".join(sorted(set(why) | reasons))[:160])
    if not candidates:
        return 0
    plan = plan_model_evictions(
        candidates,
        sorted(current_signatures),
        sorted(active_signatures),
        sorted(next_signatures),
        sorted(active_lineage),
    )
    selected = set(plan["retired"])
    if not selected:
        return 0
    active_executors = set(_active)
    count, selections = model_cache.retire(
        entries,
        selected,
        executor,
        active_executors,
        set(plan["preserved_lineage"]),
    )
    if count:
        _logger.info(
            "RemoteWorker model retention retired prompt=%s phase=%s selections=%s retired_cache_count=%d protected_count=%d",
            getattr(executor, "_remoteworker_current_prompt_id", ""),
            phase,
            ",".join(sorted(selections))[:256],
            count,
            len(current_signatures | active_signatures | next_signatures),
        )
    return count


def enter_prompt(executor: Any, prompt: Any, prompt_id: Any) -> tuple[list[dict[str, Any]], bool, tuple[str, ...]]:
    requirements, unresolved, reasons = graph_model_requirements(prompt, model_cache.node_classes(executor))
    _active[executor] = (requirements, unresolved, reasons)
    executor._remoteworker_current_prompt_id = prompt_id
    try:
        _evict(executor, requirements, unresolved, reasons)
    except BaseException:
        _active.pop(executor, None)
        executor._remoteworker_current_prompt_id = None
        raise
    return requirements, unresolved, reasons


def finish_prompt(executor: Any, h3_targets: set[str] | None = None) -> None:
    try:
        model_cache.snapshot(executor)
        if h3_targets:
            _evict(executor, [], False, (), h3_targets, "h3_exit")
    finally:
        _active.pop(executor, None)
        executor._remoteworker_current_prompt_id = None


def failed_run(prompt_id: Any, extra_data: Any) -> Any:
    """ComfyUI는 실행 결과를 PromptRun에 담는다: 실행 전 실패도 같은 모양으로 돌려줘야 큐가 기록을 남긴다."""
    from execution import PromptRun

    client_id = extra_data.get("client_id") if isinstance(extra_data, dict) else None
    return PromptRun(prompt_id, client_id)


def report_failure(executor: Any, run: Any, prompt: Any, error: Exception, before_execute: bool = False) -> Any:
    """run을 실패로 바꾸고 실행 오류를 run 기록과 클라이언트에 남긴다. 저장된 결과(history_result)는 건드리지 않는다."""
    run.success = False
    run.status_messages[:] = [message for message in run.status_messages if message[0] != "execution_success"]
    if before_execute:
        executor.add_message(run, "execution_start", {"prompt_id": run.prompt_id}, broadcast=True)
    node_id, node = (
        next(
            ((key, value) for key, value in prompt.items() if isinstance(value, dict) and value.get("class_type") == "RemoteModelRelease"),
            (None, {}),
        )
        if isinstance(prompt, dict)
        else (None, {})
    )
    executor.add_message(
        run,
        "execution_error",
        {
            "prompt_id": run.prompt_id,
            "node_id": node_id,
            "node_type": "RemoteModelRelease",
            "executed": [],
            "exception_message": f"Model retention failed: {error}",
            "exception_type": type(error).__name__,
            "traceback": [],
            "current_inputs": node.get("inputs", {}),
            "current_outputs": [],
        },
        broadcast=True,
    )
    return run
