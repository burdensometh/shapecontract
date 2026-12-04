"""Whole-graph symbolic shape inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..constraints.expr import DimExpr, parse_dim, shape_product
from ..constraints.system import (
    BroadcastProvenance,
    BroadcastSide,
    ConstraintSystem,
    TraceLink,
)
from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Layout, Model, Node, SourceRef
from .axis_trace import trace_axis_chain


Shape = tuple[DimExpr, ...]


@dataclass(frozen=True, slots=True)
class TensorInfo:
    shape: Shape
    dtype: str
    layout: Layout
    producer: str


@dataclass(frozen=True, slots=True)
class BroadcastOperand:
    """One side of a broadcast condition at a graph node.

    ``shape`` is the axis segment compared by broadcasting: the full shape
    for ``add``/``mul`` and the batch prefix for ``matmul``.  Segment axis
    indices coincide with the tensor's own axes because the segment is a
    prefix of the shape.
    """

    name: str
    info: TensorInfo
    shape: Shape


@dataclass(frozen=True, slots=True)
class InferenceResult:
    tensors: Mapping[str, TensorInfo]
    constraints: ConstraintSystem
    node_order: tuple[str, ...]

    def concrete_shape(self, name: str, bindings: Mapping[str, int]) -> tuple[int, ...]:
        info = self.tensors[name]
        result: list[int] = []
        for expression in info.shape:
            value = expression.evaluate(bindings)
            if value is None:
                raise ContractError(
                    ErrorCode.SHAPE_UNRESOLVED,
                    f"tensor {name!r} has unresolved dimension {expression}",
                    stage="bind",
                    details={"tensor": name, "expression": str(expression)},
                )
            result.append(value)
        return tuple(result)

    def concrete_shapes(self, bindings: Mapping[str, int]) -> dict[str, tuple[int, ...]]:
        return {name: self.concrete_shape(name, bindings) for name in self.tensors}


class InferenceEngine:
    def infer(self, model: Model) -> InferenceResult:
        system = ConstraintSystem()
        tensors: dict[str, TensorInfo] = {}
        for spec in model.inputs:
            shape = tuple(parse_dim(item) for item in spec.shape)
            tensors[spec.name] = TensorInfo(shape, spec.dtype, spec.layout, "<input>")
            for symbol, upper in spec.upper_bounds.items():
                system.add_range(
                    DimExpr.symbol(symbol),
                    0,
                    upper,
                    Fact(
                        f"input:{spec.name}:upper:{symbol}",
                        f"input {spec.name} declares 0 <= {symbol} <= {upper}",
                        source=spec.source,
                        owner=spec.name,
                    ),
                )

        order: list[str] = []
        for node in model.nodes:
            inputs = [tensors[name] for name in node.inputs]
            try:
                outputs = self._infer_node(node, inputs, system, tensors, model)
            except ContractError:
                raise
            except (IndexError, TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.GRAPH_INVALID,
                    f"cannot infer node {node.name!r}: {exc}",
                    stage="infer",
                    facts=(self._fact(node, "invalid", str(exc)),),
                ) from exc
            if len(outputs) != len(node.outputs):
                raise ContractError(
                    ErrorCode.GRAPH_INVALID,
                    f"node {node.name!r} declares {len(node.outputs)} outputs but inference produced {len(outputs)}",
                    stage="infer",
                    facts=(self._fact(node, "arity", "output arity mismatch"),),
                )
            for name, info in zip(node.outputs, outputs):
                tensors[name] = TensorInfo(info.shape, info.dtype, info.layout, node.name)
            order.append(node.name)
        return InferenceResult(tensors, system, tuple(order))

    def _infer_node(
        self,
        node: Node,
        inputs: list[TensorInfo],
        system: ConstraintSystem,
        tensors: Mapping[str, TensorInfo],
        model: Model,
    ) -> list[TensorInfo]:
        op = node.op
        if op == "identity":
            self._arity(node, inputs, 1)
            return [inputs[0]]
        if op in {"add", "mul"}:
            self._arity(node, inputs, 2)
            shape = self._broadcast_shapes(
                node,
                BroadcastOperand(node.inputs[0], inputs[0], inputs[0].shape),
                BroadcastOperand(node.inputs[1], inputs[1], inputs[1].shape),
                system,
                tensors,
                model,
            )
            self._same_dtype(node, inputs)
            return [TensorInfo(shape, inputs[0].dtype, Layout.ANY, node.name)]
        if op == "matmul":
            self._arity(node, inputs, 2)
            return [self._matmul(node, inputs[0], inputs[1], system, tensors, model)]
        if op == "reshape":
            self._arity(node, inputs, 1)
            return [self._reshape(node, inputs[0], system)]
        if op == "transpose":
            self._arity(node, inputs, 1)
            return [self._transpose(node, inputs[0])]
        if op == "concat":
            if len(inputs) < 1:
                raise ValueError("concat needs at least one input")
            return [self._concat(node, inputs, system)]
        if op == "reduce_sum":
            self._arity(node, inputs, 1)
            return [self._reduce(node, inputs[0])]
        if op == "slice":
            self._arity(node, inputs, 1)
            return [self._slice(node, inputs[0])]
        raise ContractError(
            ErrorCode.OP_UNSUPPORTED,
            f"operator {op!r} is not supported",
            stage="infer",
            facts=(self._fact(node, "unsupported", f"unsupported operator {op}"),),
        )

    def _broadcast_shapes(
        self,
        node: Node,
        left: BroadcastOperand,
        right: BroadcastOperand,
        system: ConstraintSystem,
        tensors: Mapping[str, TensorInfo],
        model: Model,
    ) -> Shape:
        left_shape = left.shape
        right_shape = right.shape
        rank = max(len(left_shape), len(right_shape))
        left_pad = rank - len(left_shape)
        right_pad = rank - len(right_shape)
        padded_left = (DimExpr.const(1),) * left_pad + left_shape
        padded_right = (DimExpr.const(1),) * right_pad + right_shape
        result: list[DimExpr] = []
        for axis, (first, second) in enumerate(zip(padded_left, padded_right)):
            left_local_axis = axis - left_pad
            right_local_axis = axis - right_pad
            left_axis = None if left_local_axis < 0 else left_local_axis
            right_axis = None if right_local_axis < 0 else right_local_axis
            left_side = self._build_side(
                model, node, tensors, left.name, left.info, first, left_axis
            )
            right_side = self._build_side(
                model, node, tensors, right.name, right.info, second, right_axis
            )
            origin = BroadcastProvenance(
                node=node.name,
                op=node.op,
                axis=axis,
                left=left_side,
                right=right_side,
                source=node.source,
            )
            message = self._broadcast_fact_message(node, axis, origin)
            fact = Fact(
                f"node:{node.name}:broadcast:{axis}",
                message,
                source=node.source,
                owner=node.name,
                data={"provenance": origin.to_dict()},
            )
            system.add_broadcast(first, second, fact, origin)
            result.append(DimExpr.broadcast(first, second))
        return tuple(result)

    @staticmethod
    def _build_side(
        model: Model,
        node: Node,
        tensors: Mapping[str, TensorInfo],
        tensor_name: str,
        info: TensorInfo,
        expression: DimExpr,
        axis: int | None,
    ) -> BroadcastSide:
        if axis is None:
            # Right-alignment inserted an implicit leading unit dimension;
            # there is no coordinate on the source tensor to trace.
            trace: tuple[TraceLink, ...] = ()
        else:
            trace = trace_axis_chain(
                model,
                tensors,
                tensor_name,
                axis,
                site_node=node.name,
            )
        return BroadcastSide(
            tensor=tensor_name,
            axis=axis,
            expression=str(expression),
            producer=info.producer,
            trace=trace,
        )

    @staticmethod
    def _broadcast_fact_message(node: Node, axis: int, origin: BroadcastProvenance) -> str:
        def describe(side: BroadcastSide) -> str:
            if side.axis is None:
                source = f"implicit leading 1 on {side.tensor}"
            else:
                source = f"{side.tensor} axis {side.axis}"
            chain = " <- ".join(
                f"{link.tensor}[{link.axis}]{' via ' + link.rule if link.rule != 'broadcast' else ''}"
                for link in side.trace
                if link.rule != "broadcast"
            )
            suffix = f" (propagated from {chain})" if chain else ""
            return f"expression {side.expression} at {source}{suffix}"

        return (
            f"node {node.name} ({node.op}) requires {describe(origin.left)} "
            f"and {describe(origin.right)} to broadcast at aligned axis {axis}"
        )

    def _matmul(
        self,
        node: Node,
        left: TensorInfo,
        right: TensorInfo,
        system: ConstraintSystem,
        tensors: Mapping[str, TensorInfo],
        model: Model,
    ) -> TensorInfo:
        if len(left.shape) < 2 or len(right.shape) < 2:
            raise ValueError("matmul inputs must have rank at least two")
        self._same_dtype(node, [left, right])
        system.add_equality(
            left.shape[-1],
            right.shape[-2],
            self._fact(node, "inner", f"matmul inner dimensions {left.shape[-1]} and {right.shape[-2]} must match"),
        )
        batch = self._broadcast_shapes(
            node,
            BroadcastOperand(node.inputs[0], left, left.shape[:-2]),
            BroadcastOperand(node.inputs[1], right, right.shape[:-2]),
            system,
            tensors,
            model,
        )
        return TensorInfo(batch + (left.shape[-2], right.shape[-1]), left.dtype, Layout.ANY, node.name)

    def _reshape(
        self,
        node: Node,
        source: TensorInfo,
        system: ConstraintSystem,
    ) -> TensorInfo:
        raw = node.attrs.get("shape")
        if not isinstance(raw, list) or not raw:
            raise ValueError("reshape requires a non-empty shape attribute")
        infer_at = [index for index, item in enumerate(raw) if item == -1]
        if len(infer_at) > 1:
            raise ValueError("reshape permits at most one inferred dimension")
        known: list[DimExpr] = []
        for item in raw:
            if item == -1:
                known.append(DimExpr.symbol(f"_reshape_{node.name}"))
            else:
                known.append(parse_dim(item))
        system.add_equality(
            shape_product(source.shape),
            shape_product(known),
            self._fact(node, "elements", "reshape must preserve the element count"),
        )
        return TensorInfo(tuple(known), source.dtype, Layout.ANY, node.name)

    def _transpose(self, node: Node, source: TensorInfo) -> TensorInfo:
        raw = node.attrs.get("perm")
        rank = len(source.shape)
        if raw is None:
            permutation = tuple(reversed(range(rank)))
        else:
            if not isinstance(raw, list) or len(raw) != rank:
                raise ValueError("transpose permutation must match input rank")
            permutation = tuple(self._axis(int(axis), rank) for axis in raw)
        if set(permutation) != set(range(rank)):
            raise ValueError("transpose permutation must contain each axis once")
        layout = Layout.ANY
        if source.layout == Layout.NCHW and permutation == (0, 2, 3, 1):
            layout = Layout.NHWC
        elif source.layout == Layout.NHWC and permutation == (0, 3, 1, 2):
            layout = Layout.NCHW
        return TensorInfo(tuple(source.shape[index] for index in permutation), source.dtype, layout, node.name)

    def _concat(
        self,
        node: Node,
        inputs: list[TensorInfo],
        system: ConstraintSystem,
    ) -> TensorInfo:
        rank = len(inputs[0].shape)
        if any(len(item.shape) != rank for item in inputs):
            raise ValueError("concat inputs must have the same rank")
        self._same_dtype(node, inputs)
        axis = self._axis(int(node.attrs.get("axis", 0)), rank)
        result = list(inputs[0].shape)
        for input_index, item in enumerate(inputs[1:], 1):
            for dim_index, (left, right) in enumerate(zip(inputs[0].shape, item.shape)):
                if dim_index != axis:
                    system.add_equality(
                        left,
                        right,
                        self._fact(node, f"concat:{input_index}:{dim_index}", "non-concatenated dimensions must match"),
                    )
        result[axis] = DimExpr.sum(item.shape[axis] for item in inputs)
        return TensorInfo(tuple(result), inputs[0].dtype, inputs[0].layout, node.name)

    def _reduce(self, node: Node, source: TensorInfo) -> TensorInfo:
        raw_axes = node.attrs.get("axes")
        if not isinstance(raw_axes, list) or not raw_axes:
            raise ValueError("reduce_sum requires axes")
        axes = {self._axis(int(axis), len(source.shape)) for axis in raw_axes}
        keepdims = bool(node.attrs.get("keepdims", False))
        if keepdims:
            shape = tuple(DimExpr.const(1) if index in axes else dim for index, dim in enumerate(source.shape))
        else:
            shape = tuple(dim for index, dim in enumerate(source.shape) if index not in axes)
        return TensorInfo(shape, source.dtype, Layout.ANY, node.name)

    def _slice(self, node: Node, source: TensorInfo) -> TensorInfo:
        axis = self._axis(int(node.attrs.get("axis", 0)), len(source.shape))
        start = int(node.attrs.get("start", 0))
        stop = node.attrs.get("stop")
        step = int(node.attrs.get("step", 1))
        if step <= 0 or start < 0 or not isinstance(stop, int) or stop < start:
            raise ValueError("slice requires 0 <= start <= stop and positive step")
        length = max(0, (stop - start + step - 1) // step)
        result = list(source.shape)
        result[axis] = DimExpr.const(length)
        return TensorInfo(tuple(result), source.dtype, source.layout, node.name)

    @staticmethod
    def _axis(axis: int, rank: int) -> int:
        normalized = axis + rank if axis < 0 else axis
        if normalized < 0 or normalized >= rank:
            raise ValueError(f"axis {axis} is outside rank {rank}")
        return normalized

    @staticmethod
    def _arity(node: Node, inputs: list[TensorInfo], expected: int) -> None:
        if len(inputs) != expected:
            raise ValueError(f"{node.op} requires {expected} inputs")

    @staticmethod
    def _same_dtype(node: Node, inputs: list[TensorInfo]) -> None:
        if len({item.dtype for item in inputs}) != 1:
            raise ValueError(f"node {node.name} requires inputs with one dtype")

    @staticmethod
    def _fact(node: Node, suffix: str, message: str) -> Fact:
        return Fact(f"node:{node.name}:{suffix}", message, source=node.source, owner=node.name)

