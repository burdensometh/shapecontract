"""Canonical model serialization used for snapshots and cache identities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..constraints.expr import DimExpr
from .model import Model, Node, TensorSpec


def model_to_dict(model: Model, *, include_sources: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "version": 2,
        "name": model.name,
        "inputs": [_tensor_to_dict(item, include_sources=include_sources) for item in model.inputs],
        "nodes": [_node_to_dict(item, include_sources=include_sources) for item in model.nodes],
        "outputs": list(model.outputs),
        "metadata": _json_value(model.metadata),
    }
    return payload


def canonical_json(model: Model, *, include_sources: bool = False) -> str:
    return json.dumps(
        model_to_dict(model, include_sources=include_sources),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def model_digest(model: Model) -> str:
    return hashlib.sha256(canonical_json(model).encode("utf-8")).hexdigest()


def write_model(model: Model, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(model_to_dict(model), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _tensor_to_dict(tensor: TensorSpec, *, include_sources: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": tensor.name,
        "shape": [_dim_to_json(item) for item in tensor.shape],
        "dtype": tensor.dtype,
        "layout": tensor.layout.value,
    }
    if tensor.upper_bounds:
        result["upper_bounds"] = dict(sorted(tensor.upper_bounds.items()))
    if include_sources and tensor.source is not None:
        result["source"] = tensor.source.render()
    return result


def _node_to_dict(node: Node, *, include_sources: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": node.name,
        "op": node.op,
        "inputs": list(node.inputs),
        "outputs": list(node.outputs),
    }
    if node.attrs:
        result["attrs"] = _json_value(node.attrs)
    if include_sources and node.source is not None:
        result["source"] = node.source.render()
    return result


def _dim_to_json(value: object) -> object:
    if not isinstance(value, DimExpr):
        return value
    if value.op in {"const", "symbol"}:
        return value.value
    if value.op == "product":
        return {"mul": [_dim_to_json(item) for item in value.args]}
    if value.op == "sum":
        return {"add": [_dim_to_json(item) for item in value.args]}
    raise ValueError(f"dimension expression {value} cannot be serialized in the model protocol")


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"value {value!r} is not JSON serializable")

