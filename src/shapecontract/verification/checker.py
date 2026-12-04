"""Small-array differential execution independent of the optimized executor."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isclose
from typing import Iterable, Mapping, Sequence

from ..graph.model import Model, Node
from ..runtime.tensor import Tensor, broadcast_shape, normalize_axis


@dataclass(frozen=True, slots=True)
class VerificationIssue:
    tensor: str
    kind: str
    message: str
    index: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class VerificationResult:
    reference_outputs: Mapping[str, Tensor]
    issues: tuple[VerificationIssue, ...]
    outputs: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues


class DifferentialChecker:
    def reference(
        self,
        model: Model,
        inputs: Mapping[str, Tensor],
        *,
        outputs: Iterable[str] | None = None,
    ) -> dict[str, Tensor]:
        if outputs is None:
            selected = tuple(model.outputs)
            needed: set[str] | None = None
        else:
            selected = tuple(dict.fromkeys(outputs))
            needed = set(model.required_nodes(selected))
        tensors = dict(inputs)
        for node in model.nodes:
            if needed is not None and node.name not in needed:
                continue
            values = self._node(node, [tensors[name] for name in node.inputs])
            tensors.update(zip(node.outputs, values))
        return {name: tensors[name] for name in selected}

    def compare(
        self,
        model: Model,
        inputs: Mapping[str, Tensor],
        observed: Mapping[str, Tensor],
        *,
        outputs: Iterable[str] | None = None,
        tolerance: float = 1e-9,
    ) -> VerificationResult:
        selected = tuple(model.outputs) if outputs is None else tuple(dict.fromkeys(outputs))
        reference = self.reference(model, inputs, outputs=outputs)
        issues: list[VerificationIssue] = []
        for name in selected:
            if name not in observed:
                issues.append(VerificationIssue(name, "missing", "observed executor omitted the model output"))
                continue
            expected, actual = reference[name], observed[name]
            if actual.shape != expected.shape:
                issues.append(
                    VerificationIssue(
                        name,
                        "shape",
                        f"observed shape {actual.shape} differs from reference {expected.shape}",
                    )
                )
                continue
            if actual.dtype != expected.dtype:
                issues.append(
                    VerificationIssue(
                        name,
                        "dtype",
                        f"observed dtype {actual.dtype} differs from reference {expected.dtype}",
                    )
                )
                continue
            for index in _indices(expected.shape):
                left, right = actual.at(index), expected.at(index)
                equal = left == right
                if isinstance(left, float) or isinstance(right, float):
                    equal = isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)
                if not equal:
                    issues.append(
                        VerificationIssue(
                            name,
                            "value",
                            f"observed value {left!r} differs from reference {right!r}",
                            index,
                        )
                    )
                    break
        for name in sorted(observed.keys() - reference.keys()):
            issues.append(VerificationIssue(name, "extra", "observed executor returned an undeclared output"))
        return VerificationResult(reference, tuple(issues), selected)

    def _node(self, node: Node, inputs: list[Tensor]) -> list[Tensor]:
        if node.op == "identity":
            item = inputs[0]
            return [Tensor(item.shape, tuple(item.data), item.dtype, item.layout)]
        if node.op in {"add", "mul"}:
            return [self._binary(inputs[0], inputs[1], node.op)]
        if node.op == "matmul":
            return [self._matmul(inputs[0], inputs[1])]
        if node.op == "reshape":
            return [self._reshape(inputs[0], node.attrs["shape"])]
        if node.op == "transpose":
            raw = node.attrs.get("perm")
            perm = list(reversed(range(len(inputs[0].shape)))) if raw is None else [normalize_axis(int(x), len(inputs[0].shape)) for x in raw]
            return [self._transpose(inputs[0], perm)]
        if node.op == "concat":
            return [self._concat(inputs, int(node.attrs.get("axis", 0)))]
        if node.op == "reduce_sum":
            return [self._reduce(inputs[0], [int(x) for x in node.attrs["axes"]], bool(node.attrs.get("keepdims", False)))]
        if node.op == "slice":
            return [self._slice(inputs[0], node.attrs)]
        raise ValueError(f"reference executor does not support {node.op!r}")

    @staticmethod
    def _binary(left: Tensor, right: Tensor, op: str) -> Tensor:
        shape = broadcast_shape(left.shape, right.shape)
        values = []
        for index in _indices(shape):
            a = left.at(_project(index, shape, left.shape))
            b = right.at(_project(index, shape, right.shape))
            values.append(a + b if op == "add" else a * b)
        return Tensor(shape, tuple(values), left.dtype)

    @staticmethod
    def _matmul(left: Tensor, right: Tensor) -> Tensor:
        batch = broadcast_shape(left.shape[:-2], right.shape[:-2])
        shape = batch + (left.shape[-2], right.shape[-1])
        values = []
        for index in _indices(shape):
            batch_index, row, column = index[:-2], index[-2], index[-1]
            left_batch = _project(batch_index, batch, left.shape[:-2])
            right_batch = _project(batch_index, batch, right.shape[:-2])
            total = 0
            for inner in range(left.shape[-1]):
                total += left.at(left_batch + (row, inner)) * right.at(right_batch + (inner, column))
            values.append(total)
        return Tensor(shape, tuple(values), left.dtype)

    @staticmethod
    def _reshape(source: Tensor, raw_shape: Sequence[object]) -> Tensor:
        shape = list(raw_shape)
        unknown = [index for index, item in enumerate(shape) if item == -1]
        if unknown:
            known = 1
            for item in shape:
                if item != -1:
                    known *= int(item)
            shape[unknown[0]] = len(source.data) // known
        concrete = tuple(int(item) for item in shape)
        return Tensor(concrete, tuple(source.data), source.dtype)

    @staticmethod
    def _transpose(source: Tensor, permutation: Sequence[int]) -> Tensor:
        shape = tuple(source.shape[axis] for axis in permutation)
        values = []
        for output_index in _indices(shape):
            source_index = [0] * len(shape)
            for output_axis, source_axis in enumerate(permutation):
                source_index[source_axis] = output_index[output_axis]
            values.append(source.at(source_index))
        return Tensor(shape, tuple(values), source.dtype)

    @staticmethod
    def _concat(inputs: Sequence[Tensor], raw_axis: int) -> Tensor:
        axis = normalize_axis(raw_axis, len(inputs[0].shape))
        shape = list(inputs[0].shape)
        shape[axis] = sum(item.shape[axis] for item in inputs)
        concrete = tuple(shape)
        values = []
        for output_index in _indices(concrete):
            coordinate = output_index[axis]
            cursor = 0
            for item in inputs:
                if coordinate < cursor + item.shape[axis]:
                    source_index = list(output_index)
                    source_index[axis] -= cursor
                    values.append(item.at(source_index))
                    break
                cursor += item.shape[axis]
        return Tensor(concrete, tuple(values), inputs[0].dtype)

    @staticmethod
    def _reduce(source: Tensor, raw_axes: Sequence[int], keepdims: bool) -> Tensor:
        axes = {normalize_axis(axis, len(source.shape)) for axis in raw_axes}
        shape = tuple(1 if i in axes else dim for i, dim in enumerate(source.shape)) if keepdims else tuple(dim for i, dim in enumerate(source.shape) if i not in axes)
        output_indices = list(_indices(shape))
        totals = {index: 0 for index in output_indices}
        for source_index in _indices(source.shape):
            key = tuple(0 if i in axes else value for i, value in enumerate(source_index)) if keepdims else tuple(value for i, value in enumerate(source_index) if i not in axes)
            totals[key] += source.at(source_index)
        return Tensor(shape, tuple(totals[index] for index in output_indices), source.dtype)

    @staticmethod
    def _slice(source: Tensor, attrs: Mapping[str, object]) -> Tensor:
        axis = normalize_axis(int(attrs.get("axis", 0)), len(source.shape))
        selected = tuple(range(int(attrs.get("start", 0)), min(int(attrs["stop"]), source.shape[axis]), int(attrs.get("step", 1))))
        shape = list(source.shape)
        shape[axis] = len(selected)
        concrete = tuple(shape)
        values = []
        for output_index in _indices(concrete):
            source_index = list(output_index)
            source_index[axis] = selected[output_index[axis]]
            values.append(source.at(source_index))
        return Tensor(concrete, tuple(values), source.dtype, source.layout)


def _indices(shape: Sequence[int]):
    if any(dim == 0 for dim in shape):
        return iter(())
    return product(*(range(dim) for dim in shape))


def _project(index: Sequence[int], outer_shape: Sequence[int], inner_shape: Sequence[int]) -> tuple[int, ...]:
    offset = len(outer_shape) - len(inner_shape)
    return tuple(0 if dim == 1 else index[offset + axis] for axis, dim in enumerate(inner_shape))

