"""JSON protocol importer for graph versions 1 and 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..constraints.expr import parse_dim
from ..constraints.relations import parse_relations
from ..diagnostics.errors import ContractError, ErrorCode, Fact
from .model import DeclaredRelation, Layout, Model, Node, SourceRef, TensorSpec


def load_model(path: str | Path) -> Model:
    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(
            ErrorCode.MODEL_FORMAT,
            f"cannot read model document: {exc}",
            stage="import",
            details={"document": str(target)},
        ) from exc
    return import_model(payload, document=str(target))


def import_model(payload: Mapping[str, Any], *, document: str = "<memory>") -> Model:
    if not isinstance(payload, Mapping):
        raise _format("model root must be an object", document, "$")
    version = payload.get("version", 1)
    if version == 1:
        normalized = _upgrade_v1(payload, document)
    elif version == 2:
        normalized = dict(payload)
    else:
        raise _format(f"unsupported model version {version!r}", document, "$.version")

    try:
        inputs = tuple(
            _parse_tensor(item, document, f"$.inputs[{index}]")
            for index, item in enumerate(_require_list(normalized, "inputs", document))
        )
        nodes = tuple(
            _parse_node(item, document, f"$.nodes[{index}]")
            for index, item in enumerate(_require_list(normalized, "nodes", document))
        )
        raw_outputs = _require_list(normalized, "outputs", document)
        outputs = tuple(str(name) for name in raw_outputs)
        relations = _parse_relations_field(normalized, document)
        model = Model(
            name=str(normalized.get("name") or "unnamed"),
            version=2,
            inputs=inputs,
            outputs=outputs,
            nodes=nodes,
            metadata=dict(normalized.get("metadata") or {}),
            relations=relations,
        )
        model.validate_names()
        return model
    except ContractError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise _format(str(exc), document, "$") from exc


def _parse_tensor(raw: Any, document: str, path: str) -> TensorSpec:
    if not isinstance(raw, Mapping):
        raise _format("tensor specification must be an object", document, path)
    if "name" not in raw or "shape" not in raw:
        raise _format("tensor requires name and shape", document, path)
    shape_raw = raw["shape"]
    if not isinstance(shape_raw, list):
        raise _format("tensor shape must be a list", document, f"{path}.shape")
    bounds_raw = raw.get("upper_bounds") or {}
    if not isinstance(bounds_raw, Mapping):
        raise _format("upper_bounds must be an object", document, f"{path}.upper_bounds")
    bounds = {str(key): int(value) for key, value in bounds_raw.items()}
    return TensorSpec(
        name=str(raw["name"]),
        shape=tuple(parse_dim(value) for value in shape_raw),
        dtype=str(raw.get("dtype", "float32")),
        layout=Layout.parse(raw.get("layout")),
        upper_bounds=bounds,
        source=SourceRef(document, path),
    )


def _parse_node(raw: Any, document: str, path: str) -> Node:
    if not isinstance(raw, Mapping):
        raise _format("node must be an object", document, path)
    try:
        inputs = tuple(str(item) for item in raw.get("inputs", []))
        outputs = tuple(str(item) for item in raw["outputs"])
        attrs = dict(raw.get("attrs") or {})
        return Node(
            name=str(raw["name"]),
            op=str(raw["op"]).lower(),
            inputs=inputs,
            outputs=outputs,
            attrs=attrs,
            source=SourceRef(document, path),
        )
    except (KeyError, TypeError) as exc:
        raise _format(f"invalid node: {exc}", document, path) from exc


def _parse_relations_field(
    payload: Mapping[str, Any],
    document: str,
) -> tuple[DeclaredRelation, ...]:
    raw = payload.get("relations")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise _format("relations must be a list", document, "$.relations")
    try:
        relations = parse_relations(raw, document=document, path="$.relations")
    except ValueError as exc:
        raise _format(str(exc), document, "$.relations") from exc
    return relations


def _upgrade_v1(payload: Mapping[str, Any], document: str) -> dict[str, Any]:
    """Normalize the legacy positional input/axis format.

    Version 1 represented inputs as ``[name, dims]`` pairs, model outputs as
    integer node-output indexes, and axis attributes as unsigned indexes.  The
    upgrade assigns stable names but preserves a ``legacy_path`` in attrs so
    diagnostics still point at the original document.
    """

    raw_inputs = _require_list(payload, "inputs", document)
    inputs: list[dict[str, Any]] = []
    for index, item in enumerate(raw_inputs):
        path = f"$.inputs[{index}]"
        if not isinstance(item, list) or len(item) != 2:
            raise _format("v1 input must be [name, shape]", document, path)
        inputs.append(
            {
                "name": str(item[0]),
                "shape": item[1],
                "dtype": "float32",
                "layout": "ANY",
            }
        )

    raw_nodes = _require_list(payload, "nodes", document)
    nodes: list[dict[str, Any]] = []
    produced: list[str] = []
    for index, raw in enumerate(raw_nodes):
        path = f"$.nodes[{index}]"
        if not isinstance(raw, Mapping):
            raise _format("v1 node must be an object", document, path)
        name = str(raw.get("name") or f"node_{index}")
        output = str(raw.get("output") or f"{name}:0")
        attrs = dict(raw.get("attrs") or {})
        attrs["legacy_path"] = path
        nodes.append(
            {
                "name": name,
                "op": raw.get("op"),
                "inputs": list(raw.get("inputs") or []),
                "outputs": [output],
                "attrs": attrs,
            }
        )
        produced.append(output)

    raw_outputs = _require_list(payload, "outputs", document)
    outputs: list[str] = []
    for item in raw_outputs:
        if isinstance(item, int):
            if item < 0 or item >= len(produced):
                raise _format("v1 output index is out of range", document, "$.outputs")
            outputs.append(produced[item])
        else:
            outputs.append(str(item))
    return {
        "version": 2,
        "name": payload.get("name", "legacy-model"),
        "inputs": inputs,
        "nodes": nodes,
        "outputs": outputs,
        "metadata": {"upgraded_from": 1},
    }


def _require_list(payload: Mapping[str, Any], key: str, document: str) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise _format(f"{key} must be a list", document, f"$.{key}")
    return value


def _format(message: str, document: str, path: str) -> ContractError:
    source = SourceRef(document, path)
    return ContractError(
        ErrorCode.MODEL_FORMAT,
        message,
        stage="import",
        facts=(Fact("model-format", message, source=source, owner="model"),),
    )

