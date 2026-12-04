"""Version 1 -> version 2 migration for the explicit axis protocol.

The v1 document format is positional: inputs are ``[name, shape]`` pairs,
model outputs are integer indexes into node outputs, and axis settings live
in loosely-typed ``attrs``.  Version 2 uses named input/output tensors and
the explicit signed-axis attributes ``perm`` (transpose), ``axis``
(concat/slice) and ``axes`` (reduce_sum).

Migration is a **lossless structural upgrade**, not an axis normalization:

* signed axis integers (including negative ones such as ``-1``) are copied
  into the v2 attributes unchanged.  Their meaning is resolved later by the
  inference engine and runtime against the *operator input rank*;
* no axis is ever rewritten with the model's external input rank, which can
  differ from the rank of a node's own input after transpose/reshape/matmul;
* every normalized node keeps a :class:`SourceRef`-compatible JSON path via
  :class:`NodeOrigin`, and malformed axis fields fail with a fact pointing at
  the exact legacy field (for example ``$.nodes[2].attrs.axes[0]``);
* the returned payload contains only v2 protocol fields, so saving it with
  :func:`shapecontract.graph.write_model` emits the new protocol alone.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from .axes import is_integer_axis
from .model import SourceRef

V1_VERSION = 1
V2_VERSION = 2

#: Stable metadata key recording that a document passed through this upgrade.
UPGRADED_FROM_KEY = "upgraded_from"


@dataclass(frozen=True, slots=True)
class InputOrigin:
    """Original JSON location of one positional v1 input pair."""

    position: int
    name: str
    source_path: str
    name_path: str
    shape_path: str

    def source(self, document: str) -> SourceRef:
        return SourceRef(document, self.source_path)


@dataclass(frozen=True, slots=True)
class NodeOrigin:
    """Original JSON location of one normalized v1 node and its axis fields.

    ``field_paths`` maps a migrated v2 attribute name (for example ``axes``)
    to the JSON path of the legacy field that supplied it.  When a legacy
    singular ``axis`` on ``reduce_sum`` is promoted to ``axes: [axis]`` the
    map records ``axes -> $.nodes[i].attrs.axis``.
    """

    index: int
    name: str
    op: str
    source_path: str
    output_path: str
    field_paths: Mapping[str, str] = field(default_factory=dict)

    def source(self, document: str) -> SourceRef:
        return SourceRef(document, self.source_path)

    def field_source(self, document: str, attr: str, element: int | None = None) -> SourceRef | None:
        path = self.field_paths.get(attr)
        if path is None:
            return None
        if element is not None:
            path = f"{path}[{element}]"
        return SourceRef(document, path)


@dataclass(frozen=True, slots=True)
class MigrationReport:
    """Provenance for a v1 -> v2 migration."""

    document: str
    inputs: tuple[InputOrigin, ...]
    nodes: tuple[NodeOrigin, ...]
    outputs_path: str = "$.outputs"
    from_version: int = V1_VERSION
    to_version: int = V2_VERSION

    def node_origin(self, index: int) -> NodeOrigin:
        return self.nodes[index]

    def origin_for_node_name(self, name: str) -> NodeOrigin | None:
        for origin in self.nodes:
            if origin.name == name:
                return origin
        return None

    def node_source(self, index: int) -> SourceRef:
        return self.nodes[index].source(self.document)

    def field_source(
        self,
        node_index: int,
        attr: str,
        element: int | None = None,
    ) -> SourceRef | None:
        return self.nodes[node_index].field_source(self.document, attr, element)


@dataclass(frozen=True, slots=True)
class MigrationResult(Mapping[str, Any]):
    """The clean v2 payload plus the provenance report for the source v1 doc.

    In addition to the explicit ``payload`` and ``report`` attributes the
    result behaves as the payload mapping itself, so ``result["version"]``,
    ``result.get("nodes")`` and ``dict(result)`` work for callers that expect
    a plain upgraded document.
    """

    payload: dict[str, Any]
    report: MigrationReport

    def __getitem__(self, key: str) -> Any:
        return self.payload[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.payload)

    def __len__(self) -> int:
        return len(self.payload)


def migrate_v1(payload: Mapping[str, Any], *, document: str = "<memory>") -> MigrationResult:
    """Migrate a v1 document mapping to a clean v2 payload.

    Raises :class:`ContractError` (``MODEL_FORMAT``) with a source-aware fact
    at the exact legacy JSON field whenever the v1 document cannot be
    normalized.
    """

    if not isinstance(payload, Mapping):
        raise _migration_error("v1 model root must be an object", document, "$")
    version = payload.get("version", V1_VERSION)
    if version != V1_VERSION:
        raise _migration_error(
            f"migrate_v1 expects version 1, got {version!r}; use import_model for version dispatch",
            document,
            "$.version",
        )

    raw_inputs = _require_list(payload, "inputs", document)
    input_origins: list[InputOrigin] = []
    inputs: list[dict[str, Any]] = []
    for index, item in enumerate(raw_inputs):
        path = f"$.inputs[{index}]"
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise _migration_error("v1 input must be [name, shape]", document, path)
        name = str(item[0])
        shape = item[1]
        shape_path = f"{path}[1]"
        if not isinstance(shape, (list, tuple)):
            raise _migration_error("v1 input shape must be a list of dimensions", document, shape_path)
        inputs.append(
            {
                "name": name,
                "shape": list(shape),
                "dtype": "float32",
                "layout": "ANY",
            }
        )
        input_origins.append(
            InputOrigin(
                position=index,
                name=name,
                source_path=path,
                name_path=f"{path}[0]",
                shape_path=shape_path,
            )
        )

    raw_nodes = _require_list(payload, "nodes", document)
    nodes: list[dict[str, Any]] = []
    node_origins: list[NodeOrigin] = []
    produced: list[str] = []
    for index, raw in enumerate(raw_nodes):
        path = f"$.nodes[{index}]"
        if not isinstance(raw, Mapping):
            raise _migration_error("v1 node must be an object", document, path)

        op_raw = raw.get("op")
        if op_raw is None or (isinstance(op_raw, str) and not op_raw.strip()):
            raise _migration_error("v1 node requires an op", document, f"{path}.op")
        op = str(op_raw).lower()
        name = str(raw.get("name") or f"node_{index}")
        output = str(raw.get("output") or f"{name}:0")
        output_path = f"{path}.output"

        raw_input_names = raw.get("inputs", [])
        if not isinstance(raw_input_names, (list, tuple)):
            raise _migration_error("v1 node inputs must be a list of tensor names", document, f"{path}.inputs")
        node_inputs = [str(item) for item in raw_input_names]

        raw_attrs = raw.get("attrs") or {}
        if not isinstance(raw_attrs, Mapping):
            raise _migration_error("v1 node attrs must be an object", document, f"{path}.attrs")
        attrs: dict[str, Any] = dict(raw_attrs)
        field_paths: dict[str, str] = {}

        _migrate_axis_attrs(op, attrs, path, document, field_paths)

        nodes.append(
            {
                "name": name,
                "op": op,
                "inputs": node_inputs,
                "outputs": [output],
                "attrs": attrs,
            }
        )
        node_origins.append(
            NodeOrigin(
                index=index,
                name=name,
                op=op,
                source_path=path,
                output_path=output_path,
                field_paths=dict(field_paths),
            )
        )
        produced.append(output)

    raw_outputs = _require_list(payload, "outputs", document)
    outputs: list[str] = []
    outputs_path = "$.outputs"
    for position, item in enumerate(raw_outputs):
        if isinstance(item, bool):
            raise _migration_error("v1 output index must be an integer", document, f"{outputs_path}[{position}]")
        if isinstance(item, int):
            if item < 0 or item >= len(produced):
                raise _migration_error(
                    f"v1 output index {item} is out of range for {len(produced)} nodes",
                    document,
                    f"{outputs_path}[{position}]",
                )
            outputs.append(produced[item])
        else:
            outputs.append(str(item))

    metadata: dict[str, Any] = {}
    raw_metadata = payload.get("metadata")
    if raw_metadata is not None:
        if not isinstance(raw_metadata, Mapping):
            raise _migration_error("metadata must be an object", document, "$.metadata")
        metadata.update({str(key): value for key, value in raw_metadata.items()})
    metadata[UPGRADED_FROM_KEY] = V1_VERSION

    migrated: dict[str, Any] = {
        "version": V2_VERSION,
        "name": str(payload.get("name") or "legacy-model"),
        "inputs": inputs,
        "nodes": nodes,
        "outputs": outputs,
        "metadata": metadata,
    }
    report = MigrationReport(
        document=document,
        inputs=tuple(input_origins),
        nodes=tuple(node_origins),
        outputs_path=outputs_path,
    )
    return MigrationResult(payload=migrated, report=report)


def migrate_v1_dict(payload: Mapping[str, Any], *, document: str = "<memory>") -> dict[str, Any]:
    """Convenience wrapper returning only the clean v2 payload mapping."""

    return migrate_v1(payload, document=document).payload


def upgrade_v1(payload: Mapping[str, Any], *, document: str = "<memory>") -> dict[str, Any]:
    """Public dict-returning v1 -> v2 upgrade (the migration entry point).

    Unlike :func:`migrate_v1` this returns the plain v2 document mapping;
    provenance for the migration is available through :func:`migrate_v1`.
    """

    return migrate_v1(payload, document=document).payload


def migrate_v1_file(
    source: str | Path,
    target: str | Path,
    *,
    document: str | None = None,
) -> MigrationResult:
    """Read a legacy v1 JSON file and write its explicit-axis v2 migration.

    The target file contains only the version-2 protocol (named inputs,
    named outputs, explicit axis attributes); no legacy position or
    provenance marker is serialized into the document.  The returned
    :class:`MigrationResult` still carries the source locations.
    """

    source_path = Path(source)
    source_document = document or str(source_path)
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(
            ErrorCode.MODEL_FORMAT,
            f"cannot read model document: {exc}",
            stage="import",
            details={"document": str(source_path)},
        ) from exc
    result = migrate_v1(payload, document=source_document)
    target_path = Path(target)
    target_path.write_text(
        json.dumps(result.payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def _migrate_axis_attrs(
    op: str,
    attrs: dict[str, Any],
    node_path: str,
    document: str,
    field_paths: dict[str, str],
) -> None:
    """Validate legacy axis fields and normalize the singular reduce encoding.

    Numeric axis values are never resolved or rewritten here; signed values
    stay signed so the operator can interpret them against its own input rank.
    """

    attrs_path = f"{node_path}.attrs"

    if op == "transpose":
        perm = attrs.get("perm")
        if perm is not None:
            perm_path = f"{attrs_path}.perm"
            if not isinstance(perm, list) or not perm:
                raise _migration_error(
                    "transpose perm must be a non-empty list of integer axes",
                    document,
                    perm_path,
                )
            for element, axis in enumerate(perm):
                if not is_integer_axis(axis):
                    raise _migration_error(
                        "transpose permutation entries must be integers",
                        document,
                        f"{perm_path}[{element}]",
                    )
            field_paths["perm"] = perm_path

    elif op == "concat":
        if "axis" in attrs and attrs["axis"] is not None:
            axis_path = f"{attrs_path}.axis"
            if not is_integer_axis(attrs["axis"]):
                raise _migration_error("concat axis must be an integer", document, axis_path)
            field_paths["axis"] = axis_path

    elif op == "reduce_sum":
        axes_path = f"{attrs_path}.axes"
        if "axes" in attrs and attrs["axes"] is not None:
            axes = attrs["axes"]
            if not isinstance(axes, list) or not axes:
                raise _migration_error(
                    "reduce_sum axes must be a non-empty list of integer axes",
                    document,
                    axes_path,
                )
            for element, axis in enumerate(axes):
                if not is_integer_axis(axis):
                    raise _migration_error(
                        "reduce_sum axes entries must be integers",
                        document,
                        f"{axes_path}[{element}]",
                    )
            field_paths["axes"] = axes_path
        elif "axis" in attrs and attrs["axis"] is not None:
            # Legacy singular encoding -> explicit list protocol.  The value
            # itself (including a negative offset) is preserved.
            legacy_axis_path = f"{attrs_path}.axis"
            if not is_integer_axis(attrs["axis"]):
                raise _migration_error(
                    "reduce_sum axis must be an integer",
                    document,
                    legacy_axis_path,
                )
            attrs["axes"] = [attrs.pop("axis")]
            field_paths["axes"] = legacy_axis_path
        else:
            raise _migration_error(
                "reduce_sum requires an explicit axes list",
                document,
                axes_path,
            )

    elif op == "slice":
        if "axis" in attrs and attrs["axis"] is not None:
            axis_path = f"{attrs_path}.axis"
            if not is_integer_axis(attrs["axis"]):
                raise _migration_error("slice axis must be an integer", document, axis_path)
            field_paths["axis"] = axis_path


def _require_list(payload: Mapping[str, Any], key: str, document: str) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise _migration_error(f"{key} must be a list", document, f"$.{key}")
    return value


def _migration_error(message: str, document: str, path: str) -> ContractError:
    source = SourceRef(document, path)
    return ContractError(
        ErrorCode.MODEL_FORMAT,
        f"v1 migration failed at {path}: {message}",
        stage="import",
        facts=(Fact("v1-migration", message, source=source, owner="migration"),),
        details={"document": document, "field_path": path, "protocol": "v1->v2-axis"},
    )
