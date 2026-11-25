"""Human-readable derivation traces for inferred tensor shapes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..constraints.expr import DimExpr
from ..graph.model import Model, Node
from .engine import InferenceResult


@dataclass(frozen=True, slots=True)
class AxisDerivation:
    tensor: str
    axis: int
    expression: DimExpr
    rule: str
    node: str
    inputs: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor": self.tensor,
            "axis": self.axis,
            "expression": str(self.expression),
            "rule": self.rule,
            "node": self.node,
            "inputs": [{"tensor": tensor, "axis": axis} for tensor, axis in self.inputs],
        }


@dataclass(frozen=True, slots=True)
class ShapeTrace:
    tensor: str
    shape: tuple[DimExpr, ...]
    derivations: tuple[AxisDerivation, ...]
    dependencies: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor": self.tensor,
            "shape": [str(item) for item in self.shape],
            "dependencies": list(self.dependencies),
            "derivations": [item.to_dict() for item in self.derivations],
        }


class InferenceExplainer:
    def __init__(self, model: Model, result: InferenceResult) -> None:
        self.model = model
        self.result = result
        self.nodes = {node.name: node for node in model.nodes}
        self.output_node = {
            output: node for node in model.nodes for output in node.outputs
        }

    def trace(self, tensor: str) -> ShapeTrace:
        if tensor not in self.result.tensors:
            raise KeyError(f"unknown tensor {tensor!r}")
        info = self.result.tensors[tensor]
        if info.producer == "<input>":
            derivations = tuple(
                AxisDerivation(tensor, axis, expression, "input-contract", "<input>", ())
                for axis, expression in enumerate(info.shape)
            )
            return ShapeTrace(tensor, info.shape, derivations, ())
        node = self.nodes[info.producer]
        derivations = tuple(
            self._derive_axis(node, tensor, axis, expression)
            for axis, expression in enumerate(info.shape)
        )
        dependencies = tuple(sorted(self._all_dependencies(tensor)))
        return ShapeTrace(tensor, info.shape, derivations, dependencies)

    def trace_outputs(self) -> Mapping[str, ShapeTrace]:
        return {name: self.trace(name) for name in self.model.outputs}

    def _derive_axis(
        self,
        node: Node,
        tensor: str,
        output_axis: int,
        expression: DimExpr,
    ) -> AxisDerivation:
        input_shapes = [self.result.tensors[name].shape for name in node.inputs]
        references: list[tuple[str, int]] = []
        rule = node.op
        if node.op in {"identity", "reshape"}:
            if node.op == "identity" and input_shapes:
                references.append((node.inputs[0], output_axis))
            elif node.op == "reshape":
                rule = "reshape-element-product"
                references.extend(
                    (node.inputs[0], axis)
                    for axis in range(len(input_shapes[0]))
                )
        elif node.op in {"add", "mul"}:
            rule = "right-aligned-broadcast"
            output_rank = len(self.result.tensors[tensor].shape)
            for input_name, shape in zip(node.inputs, input_shapes):
                input_axis = output_axis - (output_rank - len(shape))
                if input_axis >= 0:
                    references.append((input_name, input_axis))
        elif node.op == "matmul":
            output_rank = len(self.result.tensors[tensor].shape)
            if output_axis == output_rank - 2:
                references.append((node.inputs[0], len(input_shapes[0]) - 2))
                rule = "matmul-row"
            elif output_axis == output_rank - 1:
                references.append((node.inputs[1], len(input_shapes[1]) - 1))
                rule = "matmul-column"
            else:
                rule = "matmul-batch-broadcast"
                for input_name, shape in zip(node.inputs, input_shapes):
                    input_axis = output_axis - ((output_rank - 2) - (len(shape) - 2))
                    if input_axis >= 0:
                        references.append((input_name, input_axis))
        elif node.op == "transpose":
            raw = node.attrs.get("perm")
            permutation = list(reversed(range(len(input_shapes[0])))) if raw is None else [int(item) for item in raw]
            input_axis = permutation[output_axis]
            if input_axis < 0:
                input_axis += len(input_shapes[0])
            references.append((node.inputs[0], input_axis))
            rule = "transpose-permutation"
        elif node.op == "concat":
            rank = len(input_shapes[0])
            concat_axis = int(node.attrs.get("axis", 0))
            if concat_axis < 0:
                concat_axis += rank
            references.extend((name, output_axis) for name in node.inputs)
            rule = "concat-axis-sum" if output_axis == concat_axis else "concat-axis-equality"
        elif node.op == "reduce_sum":
            rank = len(input_shapes[0])
            axes = {int(axis) + rank if int(axis) < 0 else int(axis) for axis in node.attrs["axes"]}
            keepdims = bool(node.attrs.get("keepdims", False))
            if keepdims:
                if output_axis not in axes:
                    references.append((node.inputs[0], output_axis))
                rule = "reduce-kept-axis" if output_axis in axes else "reduce-preserved-axis"
            else:
                remaining = [axis for axis in range(rank) if axis not in axes]
                references.append((node.inputs[0], remaining[output_axis]))
                rule = "reduce-remove-axis"
        elif node.op == "slice":
            references.append((node.inputs[0], output_axis))
            rank = len(input_shapes[0])
            slice_axis = int(node.attrs.get("axis", 0))
            if slice_axis < 0:
                slice_axis += rank
            rule = "slice-window" if output_axis == slice_axis else "slice-preserve-axis"
        return AxisDerivation(tensor, output_axis, expression, rule, node.name, tuple(references))

    def _all_dependencies(self, tensor: str) -> set[str]:
        result: set[str] = set()
        frontier = [tensor]
        while frontier:
            current = frontier.pop()
            node = self.output_node.get(current)
            if node is None:
                continue
            for input_name in node.inputs:
                if input_name not in result:
                    result.add(input_name)
                    frontier.append(input_name)
        result.discard(tensor)
        return result

