"""Immutable graph protocol objects.

The graph layer deliberately contains no inference logic.  It owns identities,
source positions and the external input/output contract used by every later
stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping


class Layout(str, Enum):
    ANY = "ANY"
    NC = "NC"
    NCHW = "NCHW"
    NHWC = "NHWC"

    @classmethod
    def parse(cls, raw: str | None) -> "Layout":
        if raw is None:
            return cls.ANY
        try:
            return cls(raw.upper())
        except ValueError as exc:
            raise ValueError(f"unknown layout {raw!r}") from exc

    def rank(self) -> int | None:
        return {Layout.NC: 2, Layout.NCHW: 4, Layout.NHWC: 4}.get(self)


def reshape_inferred_symbol(node_name: str) -> str:
    """Name of the solver symbol standing in for a reshape ``-1`` slot.

    The inference engine introduces one internal symbol per reshape node
    carrying a ``-1`` target entry.  Request domains only cover
    author-facing symbols; runtime materialization derives the slot directly
    from the binding and element count.
    """

    return f"_reshape_{node_name}"


@dataclass(frozen=True, slots=True)
class SourceRef:
    """A stable pointer into an imported document."""

    document: str
    path: str
    line: int | None = None
    column: int | None = None

    def render(self) -> str:
        suffix = ""
        if self.line is not None:
            suffix = f":{self.line}"
            if self.column is not None:
                suffix += f":{self.column}"
        return f"{self.document}{suffix} ({self.path})"


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[object, ...]
    dtype: str = "float32"
    layout: Layout = Layout.ANY
    upper_bounds: Mapping[str, int] = field(default_factory=dict)
    source: SourceRef | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tensor name must not be empty")
        if self.dtype not in {"float32", "float64", "int32", "int64"}:
            raise ValueError(f"unsupported dtype {self.dtype!r}")
        rank = self.layout.rank()
        if rank is not None and len(self.shape) != rank:
            raise ValueError(f"layout {self.layout.value} requires rank {rank}")
        for symbol, bound in self.upper_bounds.items():
            if not symbol or not isinstance(bound, int) or bound < 0:
                raise ValueError("upper bounds require a symbol and non-negative integer")


@dataclass(frozen=True, slots=True)
class Node:
    name: str
    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: Mapping[str, Any] = field(default_factory=dict)
    source: SourceRef | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.op:
            raise ValueError("node name and op are required")
        if not self.outputs:
            raise ValueError(f"node {self.name!r} has no outputs")


@dataclass(frozen=True, slots=True)
class Model:
    name: str
    version: int
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[str, ...]
    nodes: tuple[Node, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def input_map(self) -> dict[str, TensorSpec]:
        return {item.name: item for item in self.inputs}

    def tensor_producers(self) -> dict[str, str]:
        producers = {item.name: "<input>" for item in self.inputs}
        for node in self.nodes:
            for output in node.outputs:
                producers[output] = node.name
        return producers

    def validate_names(self) -> None:
        seen_tensors = {item.name for item in self.inputs}
        if len(seen_tensors) != len(self.inputs):
            raise ValueError("input tensor names must be unique")
        seen_nodes: set[str] = set()
        for node in self.nodes:
            if node.name in seen_nodes:
                raise ValueError(f"duplicate node name {node.name!r}")
            seen_nodes.add(node.name)
            missing = [name for name in node.inputs if name not in seen_tensors]
            if missing:
                raise ValueError(f"node {node.name!r} reads tensors before definition: {missing}")
            for output in node.outputs:
                if output in seen_tensors:
                    raise ValueError(f"tensor {output!r} has multiple producers")
                seen_tensors.add(output)
        missing_outputs = [name for name in self.outputs if name not in seen_tensors]
        if missing_outputs:
            raise ValueError(f"model outputs are not produced: {missing_outputs}")

    def iter_sources(self) -> Iterable[SourceRef]:
        for item in self.inputs:
            if item.source:
                yield item.source
        for node in self.nodes:
            if node.source:
                yield node.source

