"""Comfy cache inventory and exact-key model eviction."""

from __future__ import annotations

import gc
import weakref
from typing import Any

from .model_requirements import graph_model_requirements

_executors: weakref.WeakSet[Any] = weakref.WeakSet()
_owners: dict[int, tuple[weakref.ReferenceType[Any], Any, dict[Any, dict[str, Any]]]] = {}


def node_classes(executor: Any) -> Any:
    host = getattr(executor, "_remoteworker_host", None)
    mappings = getattr(getattr(getattr(host, "entry", None), "nodes", None), "NODE_CLASS_MAPPINGS", None)
    if isinstance(mappings, dict):
        return mappings
    try:
        import nodes

        return nodes.NODE_CLASS_MAPPINGS
    except (ImportError, AttributeError):
        return {}


def executors() -> tuple[Any, ...]:
    return tuple(_executors)


def lineage(value: Any) -> set[str]:
    tokens = set()
    patcher = _patcher(value)
    if patcher is not None:
        tokens.add(f"patcher:{id(patcher)}")
        model = getattr(patcher, "model", None)
        if model is not None:
            tokens.add(f"model:{id(model)}")
        clone = getattr(patcher, "clone_base_uuid", None)
        if clone is not None:
            tokens.add(f"clone:{clone}")
    return tokens


def _patcher(value: Any) -> Any:
    patcher = getattr(value, "patcher", None)
    if patcher is None:
        model = getattr(value, "model", None)
        if hasattr(model, "model_options") and hasattr(model, "model"):
            patcher = model
        elif hasattr(value, "model_options") and hasattr(value, "model"):
            patcher = value
    return patcher


def active_lineage(active_executors: set[Any]) -> set[str]:
    result = set()
    for executor in active_executors:
        tracker = getattr(executor, "prompt_model_tracker", None)
        models = getattr(tracker, "models", {})
        for model in getattr(models, "values", lambda: ())():
            result.update(lineage(model))
    return result


def _cache_pairs(executor: Any) -> dict[str, Any]:
    caches = getattr(executor, "caches", None)
    if caches is None:
        return {}
    return {name: getattr(caches, name, None) for name in ("outputs", "objects")}


def _owner(cache: Any, node_id: str) -> Any:
    getter = getattr(cache, "_get_cache_for", None)
    return getter(node_id) if callable(getter) else cache


def _data_key(cache: Any, node_id: str) -> Any:
    getter = getattr(getattr(cache, "cache_key_set", None), "get_data_key", None)
    return getter(node_id) if callable(getter) else None


def _graph(cache: Any) -> dict[str, Any] | None:
    dynprompt = getattr(getattr(cache, "cache_key_set", None), "dynprompt", None)
    all_node_ids = getattr(dynprompt, "all_node_ids", None)
    get_node = getattr(dynprompt, "get_node", None)
    if not callable(all_node_ids) or not callable(get_node):
        return None
    try:
        return {node_id: get_node(node_id) for node_id in all_node_ids()}
    except (KeyError, RuntimeError, TypeError):
        return None


def _registry(cache_owner: Any, executor: Any) -> dict[Any, dict[str, Any]] | None:
    token = id(cache_owner)
    existing = _owners.get(token)
    if existing is not None and (existing[1] is cache_owner or existing[0]() is cache_owner):
        return existing[2]
    try:
        reference = weakref.ref(cache_owner, lambda _ref, key=token: _owners.pop(key, None))
        strong_owner = None
    except TypeError:
        try:
            reference = weakref.ref(executor, lambda _ref, key=token: _owners.pop(key, None))
        except TypeError:
            return None
        strong_owner = cache_owner
    records: dict[Any, dict[str, Any]] = {}
    _owners[token] = (reference, strong_owner, records)
    return records


def _flatten(value: Any):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)
    elif value is not None:
        yield value


def _models(cache_name: str, entry: Any) -> list[dict[str, Any]]:
    outputs = getattr(entry, "outputs", None) if cache_name == "outputs" else entry
    models, unknown = [], False
    for value in _flatten(outputs):
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            continue
        patcher = _patcher(value)
        if patcher is None and cache_name == "objects":
            if isinstance(value, dict):
                attributes = value.values()
            else:
                try:
                    attributes = vars(value).values()
                except TypeError:
                    attributes = ()
            nested_found = False
            for attribute in attributes:
                for nested in _flatten(attribute):
                    nested_patcher = _patcher(nested)
                    if nested_patcher is not None:
                        models.append({"patcher": nested_patcher, "lineage": sorted(lineage(nested))})
                        nested_found = True
            if nested_found:
                continue
        if patcher is None:
            unknown = True
        else:
            models.append({"patcher": patcher, "lineage": sorted(lineage(value))})
    if models:
        return models
    return [{"patcher": None, "lineage": [], "unresolved": True}] if cache_name == "outputs" and unknown else []


def _remember(executor: Any) -> None:
    classes = node_classes(executor)
    caches = _cache_pairs(executor)
    for cache_name, cache in caches.items():
        # ComfyUI 캐시는 프롬프트마다 키 집합을 둔다: 아직 이 프롬프트를 받지 않은 캐시는 읽을 키가 없다.
        initialized = getattr(cache, "initialized", None)
        if cache is None or (callable(initialized) and not initialized()):
            continue
        # cache_key_set은 실행 중인 프롬프트(current_prompt_id) 기준이라 실행 전에는 KeyError를 낸다.
        try:
            key_set = cache.cache_key_set
        except (AttributeError, KeyError):
            continue
        ids = getattr(key_set, "all_node_ids", None)
        if not callable(ids):
            continue
        try:
            node_ids = tuple(ids())
        except (RuntimeError, TypeError):
            continue
        indexes = {}
        for node_id in node_ids:
            cache_owner = _owner(cache, node_id)
            owner_id = id(cache_owner)
            if owner_id not in indexes:
                graph = _graph(cache_owner)
                requirements = graph_model_requirements(graph, classes)[0] if graph is not None else []
                indexes[owner_id] = (cache_owner, {item["node_id"]: item for item in requirements if item.get("signature") is not None})
            _, index = indexes[owner_id]
            requirement = index.get(node_id)
            if requirement is None:
                continue
            key = _data_key(cache_owner, node_id)
            entries = getattr(cache_owner, "cache", None)
            entry = entries.get(key) if key is not None and callable(getattr(entries, "get", None)) else None
            if entry is None:
                continue
            values = _models(cache_name, entry)
            if not values:
                continue
            if cache_name == "objects":
                outputs = caches.get("outputs")
                output_owner = _owner(outputs, node_id) if outputs is not None else None
                output_key = _data_key(output_owner, node_id) if output_owner is not None else None
                output_records = _registry(output_owner, executor) if output_owner is not None else None
                output_record = output_records.get(("outputs", output_key)) if output_records is not None else None
                if (
                    output_record is None
                    or output_record["signature"] != requirement["signature"]
                    or any(not set(output_record["lineage"]).intersection(value["lineage"]) for value in values)
                ):
                    continue
            record = {
                "cache_name": cache_name,
                "key": key,
                "node_id": node_id,
                "signature": requirement["signature"],
                "selection": requirement["selection"],
                "lineage": sorted({token for model in values for token in model["lineage"]}),
                "unresolved": any(model.get("unresolved", False) for model in values),
            }
            records = _registry(cache_owner, executor)
            if records is not None:
                records[(cache_name, key)] = record


def snapshot(executor: Any, protect_all: bool = False, targets: set[str] | None = None):
    _executors.add(executor)
    _remember(executor)
    candidates, entries = [], []
    for token, (reference, strong_owner, records) in tuple(_owners.items()):
        owner = strong_owner if strong_owner is not None else reference()
        if owner is None:
            _owners.pop(token, None)
            continue
        cache_items = getattr(owner, "cache", None)
        for identity, record in tuple(records.items()):
            if not callable(getattr(cache_items, "get", None)) or cache_items.get(record["key"]) is None:
                records.pop(identity, None)
                continue
            actual_lineage = {token for model in _models(record["cache_name"], cache_items.get(record["key"])) for token in model["lineage"]}
            candidate_key = f"{token}:{identity[0]}:{identity[1]!r}"
            candidates.append(
                {
                    "key": candidate_key,
                    "signature": record["signature"],
                    "lineage": record["lineage"],
                    "unresolved": record["unresolved"] or protect_all or actual_lineage != set(record["lineage"]),
                    "eligible": targets is None or record["signature"] in targets,
                }
            )
            entries.append((owner, identity, record, candidate_key))
    return candidates, entries


def _drop(owner: Any, record: dict[str, Any]) -> bool:
    entries = getattr(owner, "cache", None)
    key = record["key"]
    if not callable(getattr(entries, "pop", None)) or key not in entries:
        return False
    entries.pop(key, None)
    for name in ("used_generation", "timestamps", "children"):
        values = getattr(owner, name, None)
        if callable(getattr(values, "pop", None)):
            values.pop(key, None)
    return True


def _retire(
    entries: list[tuple[Any, Any, dict[str, Any], str]],
    selected: set[str],
    current: Any,
    active_executors: set[Any],
    preserved_lineage: set[str],
):
    patchers, selections = {}, set()
    for owner, _identity, record, candidate_key in entries:
        if candidate_key not in selected:
            continue
        entry = owner.cache.get(record["key"])
        for model in _models(record["cache_name"], entry):
            if model["patcher"] is not None:
                patchers[id(model["patcher"])] = model["patcher"]
        if record["selection"]:
            selections.add(record["selection"])
    selected_lineage = set()
    from comfy.model_management import unload_model_and_clones

    for patcher in patchers.values():
        patcher_lineage = lineage(patcher)
        selected_lineage.update(patcher_lineage)
        if not patcher_lineage.intersection(preserved_lineage):
            unload_model_and_clones(patcher)
    count = 0
    for owner, identity, record, candidate_key in entries:
        if candidate_key in selected and _drop(owner, record):
            _owners[id(owner)][2].pop(identity, None)
            count += 1
    for executor in tuple(_executors):
        if executor in active_executors and executor is not current:
            continue
        models = getattr(getattr(executor, "prompt_model_tracker", None), "models", None)
        if isinstance(models, dict):
            for node_id, model in tuple(models.items()):
                if lineage(model) & selected_lineage:
                    models.pop(node_id, None)
    return count, selections


def retire(
    entries: list[tuple[Any, Any, dict[str, Any], str]],
    selected: set[str],
    current: Any,
    active_executors: set[Any],
    preserved_lineage: set[str],
):
    count, selections = _retire(entries, selected, current, active_executors, preserved_lineage)
    if count:
        gc.collect()
        try:
            from comfy.model_management import cleanup_models_gc, soft_empty_cache
        except ImportError:
            pass
        else:
            cleanup_models_gc()
            soft_empty_cache()
    return count, selections
