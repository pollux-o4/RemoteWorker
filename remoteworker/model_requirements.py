"""Comfy graph adapters for stable model selections."""

from __future__ import annotations

import hashlib
import json
from typing import Any

MODEL_TYPES = ("CLIP", "VAE", "MODEL")
SELECTION_FIELDS = ("clip_name", "vae_name", "ckpt_name", "unet_name", "model_name")


def _link(value: Any) -> tuple[str, int] | None:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        node_id, output = value
        if isinstance(node_id, str) and isinstance(output, int) and not isinstance(output, bool):
            return node_id, output
    return None


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _node_specs(prompt: Any, node_classes: Any) -> dict[str, tuple[str, dict[str, Any]]]:
    if not isinstance(prompt, dict) or not isinstance(node_classes, dict):
        return {}
    return {
        node_id: (node.get("class_type"), node.get("inputs", {}))
        for node_id, node in prompt.items()
        if isinstance(node_id, str) and isinstance(node, dict) and isinstance(node.get("class_type"), str) and isinstance(node.get("inputs", {}), dict)
    }


def _model_types(class_type: str, node_classes: dict[str, Any]) -> tuple[str, ...] | None:
    definition = node_classes.get(class_type)
    returns = getattr(definition, "RETURN_TYPES", None)
    if returns is None and isinstance(definition, dict):
        returns = definition.get("RETURN_TYPES")
    if not isinstance(returns, (tuple, list)):
        return None
    return tuple(kind for kind in MODEL_TYPES if kind in returns)


def _selection(class_type: str, inputs: dict[str, Any]) -> str:
    try:
        values = {key: inputs[key] for key in SELECTION_FIELDS if key in inputs}
        if values:
            if any(not isinstance(value, (str, int, float, bool, type(None))) for value in values.values()):
                return f"{class_type}:unresolved"
            return ",".join(f"{key}={values[key]}" for key in sorted(values))[:256]
        return f"{class_type}:{hashlib.sha256(_canonical(inputs).encode()).hexdigest()[:12]}"
    except (TypeError, ValueError):
        return f"{class_type}:unresolved"


def graph_model_requirements(prompt: Any, node_classes: Any) -> tuple[list[dict[str, Any]], bool, tuple[str, ...]]:
    """Return typed model output signatures; unknown graph pieces are conservative."""
    nodes = _node_specs(prompt, node_classes)
    memo: dict[str, str | None] = {}
    visiting: set[str] = set()
    reasons: set[str] = set()

    def signature(node_id: str) -> str | None:
        if node_id in memo:
            return memo[node_id]
        spec = nodes.get(node_id)
        if node_id in visiting:
            reasons.add("model_signature_cycle")
            return None
        if spec is None:
            return None
        class_type, inputs = spec
        if _model_types(class_type, node_classes) is None:
            reasons.add(f"unknown_model_source:{class_type}")
            return None
        visiting.add(node_id)
        resolved = {}
        for name, value in inputs.items():
            link = _link(value)
            if link is None:
                resolved[name] = value
            else:
                upstream = signature(link[0])
                if upstream is None:
                    visiting.remove(node_id)
                    memo[node_id] = None
                    return None
                resolved[name] = {"model_signature": upstream, "output": link[1]}
        visiting.remove(node_id)
        try:
            canonical = _canonical({"class_type": class_type, "inputs": resolved})
        except (TypeError, ValueError):
            reasons.add(f"non_json_selection:{class_type}")
            memo[node_id] = None
            return None
        memo[node_id] = hashlib.sha256(canonical.encode()).hexdigest()
        return memo[node_id]

    requirements = []
    unresolved = False
    for node_id, (class_type, inputs) in nodes.items():
        kinds = _model_types(class_type, node_classes)
        if kinds is None:
            if any(word in class_type.lower() for word in ("loader", "checkpoint", "model")):
                unresolved = True
                reasons.add(f"unknown_model_class:{class_type}")
            continue
        if not kinds:
            continue
        value = signature(node_id)
        if value is None:
            unresolved = True
        for kind in kinds:
            requirements.append(
                {
                    "node_id": node_id,
                    "kind": kind,
                    "signature": value,
                    "selection": _selection(class_type, inputs),
                    "unresolved": value is None,
                }
            )
    return requirements, unresolved or bool(reasons), tuple(sorted(reasons))
