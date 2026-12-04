"""A compact dependency-free dense CPU tensor used as the execution oracle."""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from functools import reduce
from itertools import product
from operator import mul
from typing import Callable, Iterable, Iterator, Sequence

from ..graph.model import Layout


DTYPE_ITEMSIZE = {"float32": 4, "float64": 8, "int32": 4, "int64": 8}

_STRUCT_CODE = {"float32": "f", "float64": "d", "int32": "i", "int64": "q"}
_NATIVE_BYTEORDER = "<" if sys.byteorder == "little" else ">"


def pack_values(dtype: str, values: Sequence[int | float]) -> bytes:
    """Pack tensor values into the native-endian dense byte representation."""

    code = _STRUCT_CODE[dtype]
    return struct.pack(f"{_NATIVE_BYTEORDER}{len(values)}{code}", *values)


def unpack_bytes(dtype: str, raw: bytes) -> tuple[int | float, ...]:
    """Unpack a dense native-endian byte region into tensor values."""

    code = _STRUCT_CODE[dtype]
    size = DTYPE_ITEMSIZE[dtype]
    count = len(raw) // size
    return tuple(struct.unpack(f"{_NATIVE_BYTEORDER}{count}{code}", raw[: count * size]))


def element_count(shape: Sequence[int]) -> int:
    if any(not isinstance(dim, int) or dim < 0 for dim in shape):
        raise ValueError(f"invalid concrete shape {tuple(shape)!r}")
    return reduce(mul, shape, 1)


def strides_for(shape: Sequence[int]) -> tuple[int, ...]:
    stride = 1
    result: list[int] = []
    for dim in reversed(shape):
        result.append(stride)
        stride *= dim
    return tuple(reversed(result))


def iter_indices(shape: Sequence[int]) -> Iterator[tuple[int, ...]]:
    if any(dim == 0 for dim in shape):
        return iter(())
    return product(*(range(dim) for dim in shape))


@dataclass(frozen=True, slots=True)
class Tensor:
    shape: tuple[int, ...]
    data: tuple[int | float, ...]
    dtype: str = "float32"
    layout: Layout = Layout.ANY
    backing: object | None = None
    backing_offset: int = 0

    def __post_init__(self) -> None:
        if len(self.data) != element_count(self.shape):
            raise ValueError(
                f"tensor shape {self.shape} needs {element_count(self.shape)} values, got {len(self.data)}"
            )
        if self.dtype not in {"float32", "float64", "int32", "int64"}:
            raise ValueError(f"unsupported dtype {self.dtype!r}")
        if self.backing_offset < 0:
            raise ValueError("backing_offset must be non-negative")

    @classmethod
    def from_buffer(
        cls,
        backing: object,
        shape: Sequence[int],
        *,
        dtype: str = "float32",
        layout: Layout = Layout.ANY,
        offset: int = 0,
    ) -> "Tensor":
        """Snapshot a dense packed byte buffer into an immutable tensor.

        The decoded values are copied into the tensor's tuple at construction
        time, so later mutation of ``backing`` (including an output buffer
        committing into shared storage) cannot change what operators read.
        The original backing object and byte offset are retained for storage
        aliasing analysis.
        """

        if dtype not in DTYPE_ITEMSIZE:
            raise ValueError(f"unsupported dtype {dtype!r}")
        concrete = tuple(int(dim) for dim in shape)
        needed = element_count(concrete) * DTYPE_ITEMSIZE[dtype]
        view = memoryview(backing)  # type: ignore[arg-type]
        if view.format != "B" or view.itemsize != 1:
            view = view.cast("B")
        if offset < 0 or offset + needed > view.nbytes:
            raise ValueError(
                f"buffer region [{offset}, {offset + needed}) is outside a {view.nbytes}-byte backing"
            )
        values = unpack_bytes(dtype, bytes(view[offset : offset + needed]))
        return cls(concrete, values, dtype, layout, backing=backing, backing_offset=int(offset))

    # Naming aliases for buffer-backed construction.
    from_bytes = from_buffer
    from_byte_buffer = from_buffer

    @classmethod
    def from_nested(
        cls,
        value: object,
        *,
        dtype: str = "float32",
        layout: Layout = Layout.ANY,
    ) -> "Tensor":
        shape, flat = _flatten(value)
        return cls(shape, tuple(flat), dtype, layout)

    @classmethod
    def full(
        cls,
        shape: Sequence[int],
        value: int | float,
        *,
        dtype: str = "float32",
        layout: Layout = Layout.ANY,
    ) -> "Tensor":
        concrete = tuple(shape)
        return cls(concrete, (value,) * element_count(concrete), dtype, layout)

    @classmethod
    def arange(
        cls,
        shape: Sequence[int],
        *,
        dtype: str = "float32",
        layout: Layout = Layout.ANY,
    ) -> "Tensor":
        concrete = tuple(shape)
        return cls(concrete, tuple(range(element_count(concrete))), dtype, layout)

    def to_nested(self) -> object:
        if not self.shape:
            return self.data[0]

        def build(prefix: tuple[int, ...], axis: int) -> object:
            if axis == len(self.shape):
                return self.at(prefix)
            return [build(prefix + (index,), axis + 1) for index in range(self.shape[axis])]

        return build((), 0)

    def at(self, index: Sequence[int]) -> int | float:
        if len(index) != len(self.shape):
            raise IndexError("index rank does not match tensor rank")
        offset = 0
        for coordinate, dim, stride in zip(index, self.shape, strides_for(self.shape)):
            if coordinate < 0 or coordinate >= dim:
                raise IndexError(f"coordinate {coordinate} outside dimension {dim}")
            offset += coordinate * stride
        return self.data[offset]

    def reshape(self, shape: Sequence[int]) -> "Tensor":
        target = tuple(shape)
        if element_count(target) != len(self.data):
            raise ValueError("reshape changes the element count")
        return Tensor(target, self.data, self.dtype, Layout.ANY)

    def transpose(self, permutation: Sequence[int]) -> "Tensor":
        permutation = tuple(permutation)
        if set(permutation) != set(range(len(self.shape))):
            raise ValueError("invalid transpose permutation")
        shape = tuple(self.shape[index] for index in permutation)
        inverse = [0] * len(permutation)
        for output_axis, input_axis in enumerate(permutation):
            inverse[input_axis] = output_axis
        values = []
        for output_index in iter_indices(shape):
            input_index = tuple(output_index[inverse[axis]] for axis in range(len(inverse)))
            values.append(self.at(input_index))
        layout = Layout.ANY
        if self.layout == Layout.NCHW and permutation == (0, 2, 3, 1):
            layout = Layout.NHWC
        elif self.layout == Layout.NHWC and permutation == (0, 3, 1, 2):
            layout = Layout.NCHW
        return Tensor(shape, tuple(values), self.dtype, layout)

    def binary(self, other: "Tensor", function: Callable[[int | float, int | float], int | float]) -> "Tensor":
        if self.dtype != other.dtype:
            raise ValueError("binary tensor operation requires one dtype")
        shape = broadcast_shape(self.shape, other.shape)
        values: list[int | float] = []
        for output_index in iter_indices(shape):
            left = self.at(_broadcast_index(output_index, shape, self.shape))
            right = other.at(_broadcast_index(output_index, shape, other.shape))
            values.append(function(left, right))
        return Tensor(shape, tuple(values), self.dtype)

    def matmul(self, other: "Tensor") -> "Tensor":
        if self.dtype != other.dtype:
            raise ValueError("matmul requires one dtype")
        if len(self.shape) < 2 or len(other.shape) < 2:
            raise ValueError("matmul requires rank at least two")
        if self.shape[-1] != other.shape[-2]:
            raise ValueError("matmul inner dimensions differ")
        batch_shape = broadcast_shape(self.shape[:-2], other.shape[:-2])
        output_shape = batch_shape + (self.shape[-2], other.shape[-1])
        values: list[int | float] = []
        for index in iter_indices(output_shape):
            batch = index[:-2]
            row, column = index[-2:]
            left_batch = _broadcast_index(batch, batch_shape, self.shape[:-2])
            right_batch = _broadcast_index(batch, batch_shape, other.shape[:-2])
            value: int | float = 0
            for inner in range(self.shape[-1]):
                value += self.at(left_batch + (row, inner)) * other.at(right_batch + (inner, column))
            values.append(value)
        return Tensor(output_shape, tuple(values), self.dtype)

    @staticmethod
    def concat(tensors: Sequence["Tensor"], axis: int) -> "Tensor":
        if not tensors:
            raise ValueError("concat requires tensors")
        rank = len(tensors[0].shape)
        axis = normalize_axis(axis, rank)
        dtype = tensors[0].dtype
        output = list(tensors[0].shape)
        output[axis] = 0
        for tensor in tensors:
            if len(tensor.shape) != rank or tensor.dtype != dtype:
                raise ValueError("concat inputs require equal rank and dtype")
            for index, (base, current) in enumerate(zip(tensors[0].shape, tensor.shape)):
                if index != axis and base != current:
                    raise ValueError("concat non-axis dimensions differ")
            output[axis] += tensor.shape[axis]
        output_shape = tuple(output)
        boundaries: list[tuple[int, int, Tensor]] = []
        cursor = 0
        for tensor in tensors:
            boundaries.append((cursor, cursor + tensor.shape[axis], tensor))
            cursor += tensor.shape[axis]
        values: list[int | float] = []
        for index in iter_indices(output_shape):
            coordinate = index[axis]
            for start, stop, tensor in boundaries:
                if start <= coordinate < stop:
                    source = list(index)
                    source[axis] -= start
                    values.append(tensor.at(source))
                    break
        return Tensor(output_shape, tuple(values), dtype, tensors[0].layout)

    def reduce_sum(self, axes: Iterable[int], keepdims: bool = False) -> "Tensor":
        normalized = {normalize_axis(axis, len(self.shape)) for axis in axes}
        if keepdims:
            output_shape = tuple(1 if axis in normalized else dim for axis, dim in enumerate(self.shape))
        else:
            output_shape = tuple(dim for axis, dim in enumerate(self.shape) if axis not in normalized)
        accum: dict[tuple[int, ...], int | float] = {index: 0 for index in iter_indices(output_shape)}
        if not output_shape:
            accum[()] = 0
        for index in iter_indices(self.shape):
            if keepdims:
                output_index = tuple(0 if axis in normalized else coordinate for axis, coordinate in enumerate(index))
            else:
                output_index = tuple(coordinate for axis, coordinate in enumerate(index) if axis not in normalized)
            accum[output_index] += self.at(index)
        values = tuple(accum[index] for index in iter_indices(output_shape)) if output_shape else (accum[()],)
        return Tensor(output_shape, values, self.dtype)

    def slice(self, axis: int, start: int, stop: int, step: int = 1) -> "Tensor":
        axis = normalize_axis(axis, len(self.shape))
        selected = tuple(range(start, min(stop, self.shape[axis]), step))
        output = list(self.shape)
        output[axis] = len(selected)
        output_shape = tuple(output)
        values: list[int | float] = []
        for index in iter_indices(output_shape):
            source = list(index)
            source[axis] = selected[index[axis]]
            values.append(self.at(source))
        return Tensor(output_shape, tuple(values), self.dtype, self.layout)


def normalize_axis(axis: int, rank: int) -> int:
    result = axis + rank if axis < 0 else axis
    if result < 0 or result >= rank:
        raise ValueError(f"axis {axis} outside rank {rank}")
    return result


def broadcast_shape(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    rank = max(len(left), len(right))
    first = (1,) * (rank - len(left)) + tuple(left)
    second = (1,) * (rank - len(right)) + tuple(right)
    result = []
    for a, b in zip(first, second):
        if a == b:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif b == 1:
            result.append(a)
        elif a == 0 and b in {0, 1}:
            result.append(0)
        elif b == 0 and a in {0, 1}:
            result.append(0)
        else:
            raise ValueError(f"dimensions {a} and {b} do not broadcast")
    return tuple(result)


def _broadcast_index(
    output_index: Sequence[int],
    output_shape: Sequence[int],
    input_shape: Sequence[int],
) -> tuple[int, ...]:
    padding = len(output_shape) - len(input_shape)
    result = []
    for output_axis, dim in enumerate(input_shape, padding):
        result.append(0 if dim == 1 else output_index[output_axis])
    return tuple(result)


def _flatten(value: object) -> tuple[tuple[int, ...], list[int | float]]:
    if isinstance(value, (int, float)):
        return (), [value]
    if not isinstance(value, (list, tuple)):
        raise TypeError("nested tensor values must contain only sequences and numbers")
    if not value:
        return (0,), []
    children = [_flatten(item) for item in value]
    shape = children[0][0]
    if any(child_shape != shape for child_shape, _ in children):
        raise ValueError("nested tensor value is ragged")
    flat: list[int | float] = []
    for _, child_values in children:
        flat.extend(child_values)
    return (len(value),) + shape, flat

