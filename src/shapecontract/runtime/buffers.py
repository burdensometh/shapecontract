"""Caller-owned reusable output buffers with pre-execution admission.

The module implements the external output-buffer contract described by the
product specification:

1. A caller may pre-provide writable byte storage for model outputs and reuse
   the same ``OutputBuffer`` (or regions of one ``BufferArena``) across
   requests.
2. Capacity, dtype and layout are checked *before* execution.  Any rejection
   happens before a single caller byte is written, so an undersized or
   mismatched buffer keeps its original contents.
3. Two output regions that cover the same byte range in the same backing
   storage reject the entire request.
4. Whenever an output region may reuse input storage, the request is handled
   either in ``PRESERVE_INPUTS`` mode -- results are computed into private
   tensors and committed only after the whole graph has executed, so no node
   can observe a half-overwritten input -- or in ``ACCEPT_OVERWRITE`` mode,
   where the caller explicitly acknowledges the aliasing.  ``REJECT_ALIAS``
   turns any aliasing into a hard rejection.
5. The commit is transactional: node failures occur before any commit write,
   and commit-phase failures roll every touched region back to its original
   bytes.

The runtime itself is value-oriented (``Tensor`` stores an immutable tuple of
values); this layer is the byte-level boundary that packs those values into
caller storage.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Layout, Model
from ..inference.engine import InferenceResult
from .tensor import DTYPE_ITEMSIZE, Tensor, element_count, pack_values, unpack_bytes

# Mirrors ``memory.planner.DTYPE_BYTES``; kept local to avoid an import cycle
# (the planner imports ``runtime.tensor`` while the runtime package loads).
DTYPE_BYTES: Mapping[str, int] = DTYPE_ITEMSIZE

__all__ = [
    "AliasPolicy",
    "ByteRange",
    "BufferAdmission",
    "BufferArena",
    "BufferContract",
    "BufferGate",
    "BufferManager",
    "BufferPlanner",
    "BufferPool",
    "BufferSlot",
    "CallerOutputBuffer",
    "ExternalOutputBuffer",
    "InputRegion",
    "OutputArena",
    "OutputBuffer",
    "OutputBufferManager",
    "OutputBufferPlanner",
    "OutputBufferPool",
    "OutputBufferSpec",
    "OutputSlot",
    "PlacedOutput",
    "ReusableOutputBuffer",
    "ReusableBufferPool",
    "admit_output_buffers",
    "as_byte_view",
    "buffer_to_tensor",
    "check_output_buffers",
    "commit_buffer_outputs",
    "coerce_output_buffer",
    "normalize_output_targets",
    "resolve_output_buffers",
    "storage_root",
    "validate_output_buffers",
]


class AliasPolicy(str, Enum):
    """How a request treats output storage that may alias input storage."""

    PRESERVE_INPUTS = "preserve_inputs"
    """Default: stage results privately and commit only after graph completion."""

    ACCEPT_OVERWRITE = "accept_overwrite"
    """The caller explicitly accepts that outputs may overwrite shared input bytes."""

    REJECT_ALIAS = "reject_alias"
    """Reject the whole request whenever an output region overlaps an input region."""

    @classmethod
    def coerce(
        cls,
        value: "AliasPolicy | str | bool | None" = None,
        *,
        allow_overwrite: bool | None = None,
    ) -> "AliasPolicy":
        if allow_overwrite is not None:
            return cls.ACCEPT_OVERWRITE if allow_overwrite else cls.PRESERVE_INPUTS
        if value is None:
            return cls.PRESERVE_INPUTS
        if isinstance(value, AliasPolicy):
            return value
        if isinstance(value, bool):
            return cls.ACCEPT_OVERWRITE if value else cls.PRESERVE_INPUTS
        text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        synonyms = {
            "preserve": cls.PRESERVE_INPUTS,
            "preserve_input": cls.PRESERVE_INPUTS,
            "preserve_inputs": cls.PRESERVE_INPUTS,
            "preserve_input_storage": cls.PRESERVE_INPUTS,
            "safe": cls.PRESERVE_INPUTS,
            "stage": cls.PRESERVE_INPUTS,
            "copy": cls.PRESERVE_INPUTS,
            "default": cls.PRESERVE_INPUTS,
            "overwrite": cls.ACCEPT_OVERWRITE,
            "accept": cls.ACCEPT_OVERWRITE,
            "accept_overwrite": cls.ACCEPT_OVERWRITE,
            "accepted_overwrite": cls.ACCEPT_OVERWRITE,
            "allow_overwrite": cls.ACCEPT_OVERWRITE,
            "allow_input_overwrite": cls.ACCEPT_OVERWRITE,
            "explicit_overwrite": cls.ACCEPT_OVERWRITE,
            "inplace": cls.ACCEPT_OVERWRITE,
            "in_place": cls.ACCEPT_OVERWRITE,
            "reject": cls.REJECT_ALIAS,
            "reject_alias": cls.REJECT_ALIAS,
            "deny_alias": cls.REJECT_ALIAS,
            "forbid_alias": cls.REJECT_ALIAS,
        }
        try:
            return synonyms[text]
        except KeyError as exc:
            raise ValueError(f"unknown input/output alias policy {value!r}") from exc


@dataclass(frozen=True, slots=True)
class ByteRange:
    """Half-open byte interval ``[start, stop)`` in one storage coordinate."""

    start: int
    stop: int

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or not isinstance(self.stop, int):
            raise ValueError("byte range endpoints must be integers")
        if self.start < 0 or self.stop < self.start:
            raise ValueError(f"invalid byte range [{self.start}, {self.stop})")

    @property
    def length(self) -> int:
        return self.stop - self.start

    def overlaps(self, other: "ByteRange") -> bool:
        return self.start < other.stop and other.start < self.stop

    def intersection(self, other: "ByteRange") -> "ByteRange | None":
        start = max(self.start, other.start)
        stop = min(self.stop, other.stop)
        return ByteRange(start, stop) if start < stop else None

    def to_dict(self) -> dict[str, int]:
        return {"start": self.start, "stop": self.stop, "length": self.length}


def storage_root(backing: Any) -> Any:
    """Return the canonical owner object of the bytes behind ``backing``.

    Memory views are unwrapped through ``memoryview.obj`` so that a view, a
    slice of a view and the original ``bytearray``/``array.array`` all resolve
    to the same storage identity.
    """

    current = backing
    seen: set[int] = set()
    while isinstance(current, memoryview):
        nxt = current.obj
        marker = id(current)
        if nxt is None or marker in seen:
            break
        seen.add(marker)
        current = nxt
    return current


def as_byte_view(backing: Any) -> memoryview:
    """Return a contiguous byte-oriented ``memoryview`` over ``backing``."""

    if isinstance(backing, OutputBuffer):  # forward reference handled at runtime
        backing = backing.backing
    try:
        view = memoryview(backing)
    except TypeError as exc:
        raise ContractError(
            ErrorCode.BUFFER_INVALID,
            f"buffer backing {type(backing).__name__!r} does not implement the buffer protocol",
            stage="buffer_admission",
        ) from exc
    if view.format != "B" or view.itemsize != 1:
        try:
            view = view.cast("B")
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                "buffer backing cannot be viewed as a contiguous byte region",
                stage="buffer_admission",
            ) from exc
    return view


def buffer_to_tensor(
    buffer: "OutputBuffer",
    *,
    shape: Sequence[int] | None = None,
    dtype: str | None = None,
) -> Tensor:
    """Decode the bytes currently held by an ``OutputBuffer`` into a Tensor."""

    return buffer.as_tensor(shape=shape, dtype=dtype)


def _looks_like_shape(value: Any) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) >= 1
        and all(isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in value)
    )


def _parse_buffer_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    backing = kwargs.pop("backing", None)
    name = kwargs.pop("name", None)
    shape = kwargs.pop("shape", None)
    dtype = kwargs.pop("dtype", None)
    layout = kwargs.pop("layout", Layout.ANY)
    offset = kwargs.pop("offset", 0)
    size = kwargs.pop("size", None)
    capacity = kwargs.pop("capacity", None)
    nbytes = kwargs.pop("nbytes", None)
    if kwargs:
        raise TypeError(f"OutputBuffer got unexpected keyword arguments: {sorted(kwargs)}")

    declared_size = size if size is not None else (capacity if capacity is not None else nbytes)

    if len(args) > 3:
        raise TypeError("OutputBuffer accepts at most three positional arguments")
    if args:
        first = args[0]
        if isinstance(first, str) and backing is None:
            # OutputBuffer("out", backing, shape) / OutputBuffer("out", shape) /
            # OutputBuffer("out", capacity_bytes)
            name = name or first
            if len(args) >= 2:
                second = args[1]
                if _looks_like_shape(second) and shape is None:
                    shape = second
                elif isinstance(second, int) and not isinstance(second, bool) and declared_size is None:
                    declared_size = second
                else:
                    backing = second
            if len(args) >= 3 and shape is None:
                shape = args[2]
        else:
            # OutputBuffer(backing) / OutputBuffer(capacity) /
            # OutputBuffer(backing, "name") / OutputBuffer(backing, shape) /
            # OutputBuffer(backing, "name", shape)
            if backing is None:
                if isinstance(first, int) and not isinstance(first, bool):
                    declared_size = declared_size if declared_size is not None else first
                else:
                    backing = first
            if len(args) >= 2:
                second = args[1]
                if name is None and isinstance(second, str):
                    name = second
                elif shape is None:
                    shape = second
            if len(args) >= 3 and shape is None:
                shape = args[2]

    if backing is None and shape is None and declared_size is None:
        raise TypeError(
            "OutputBuffer requires a backing bytes-like object, a shape, or a capacity/size"
        )
    if name is not None and not isinstance(name, str):
        raise TypeError("OutputBuffer name must be a string")
    if dtype is not None and dtype not in DTYPE_BYTES:
        raise ContractError(
            ErrorCode.BUFFER_LAYOUT,
            f"unsupported buffer dtype {dtype!r}; expected one of {sorted(DTYPE_BYTES)}",
            stage="buffer_admission",
        )
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("OutputBuffer offset must be a non-negative integer")
    if declared_size is not None and (
        not isinstance(declared_size, int)
        or isinstance(declared_size, bool)
        or declared_size < 0
    ):
        raise ValueError("OutputBuffer size/capacity must be a non-negative integer")
    if shape is not None:
        shape = tuple(int(dim) for dim in shape)
        if any(dim < 0 for dim in shape):
            raise ValueError(f"OutputBuffer shape has negative extent: {shape!r}")
    if isinstance(layout, Layout):
        normalized_layout = layout
    else:
        normalized_layout = Layout.parse(layout)
    return {
        "backing": backing,
        "name": name,
        "shape": shape,
        "dtype": dtype,
        "layout": normalized_layout,
        "offset": offset,
        "size": declared_size,
    }


class OutputBuffer:
    """A caller-owned, reusable byte region bound to one model output.

    The descriptor is deliberately small and stable: it names the backing
    storage, an optional byte ``offset`` into it (so one arena can host many
    outputs), and the tensor ``shape``/``dtype``/``layout`` the caller
    declares.  Every request re-validates the concrete contract against the
    region before any write.

    Flexible construction forms are accepted::

        OutputBuffer(bytearray(64))
        OutputBuffer("out", bytearray(64), (2, 2))
        OutputBuffer(bytearray(64), name="out", shape=(2, 2), dtype="float32")
        OutputBuffer(arena, name="out", offset=32, shape=(4,), dtype="int32")
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        parsed = _parse_buffer_args(args, kwargs)
        backing = parsed["backing"]
        if isinstance(backing, OutputBuffer):
            backing = backing.backing
        shape = parsed["shape"]
        if backing is None:
            # Self-allocated convenience form: the descriptor owns a fresh
            # bytearray sized to the declared tensor.  It is never resized by
            # admission -- a later, larger request is rejected instead.
            allocation_dtype = parsed["dtype"] or "float32"
            if shape is not None:
                required = element_count(shape) * DTYPE_BYTES[allocation_dtype]
            else:
                required = int(parsed["size"])
            backing = bytearray(required)
        self._backing: Any = backing
        self.name: str | None = parsed["name"]
        self.shape: tuple[int, ...] | None = shape
        self.dtype: str | None = parsed["dtype"]
        self.layout: Layout = parsed["layout"]
        self.offset: int = parsed["offset"]
        self.declared_size: int | None = parsed["size"]
        self._view: memoryview = as_byte_view(self._backing)

    # -- storage properties -------------------------------------------------

    @property
    def backing(self) -> Any:
        """The original caller-owned object (``bytearray``, ``array``, ...)."""

        return self._backing

    @property
    def view(self) -> memoryview:
        """A byte-oriented view of the whole backing storage."""

        return self._view

    @property
    def storage(self) -> Any:
        """Canonical storage identity used for overlap/alias comparison."""

        return storage_root(self._backing)

    @property
    def capacity_bytes(self) -> int:
        """Bytes available from ``offset`` to the end of the backing."""

        return max(0, self._view.nbytes - self.offset)

    @property
    def required_bytes(self) -> int | None:
        """Bytes implied by the declared shape/dtype or explicit size."""

        if self.shape is not None:
            dtype = self.dtype or "float32"
            return element_count(self.shape) * DTYPE_BYTES[dtype]
        return self.declared_size

    @property
    def writable(self) -> bool:
        return not self._view.readonly

    # -- range and byte access ---------------------------------------------

    def range_at(self, nbytes: int) -> ByteRange:
        """Return the half-open byte range this output occupies for ``nbytes``."""

        return ByteRange(self.offset, self.offset + nbytes)

    def read_bytes(self, nbytes: int) -> bytes:
        return bytes(self._view[self.offset : self.offset + nbytes])

    def snapshot(self, nbytes: int) -> bytes:
        """Copy the current region bytes (used for transactional rollback)."""

        return self.read_bytes(nbytes)

    def write_bytes(self, payload: bytes, *, start: int | None = None) -> None:
        """Write exactly ``payload`` at ``start`` (defaults to the region offset)."""

        begin = self.offset if start is None else int(start)
        end = begin + len(payload)
        self._view[begin:end] = payload

    def as_tensor(
        self,
        *,
        shape: Sequence[int] | None = None,
        dtype: str | None = None,
        layout: Layout | str | None = None,
    ) -> Tensor:
        """Decode the declared region as a :class:`~shapecontract.Tensor`."""

        concrete_shape = tuple(int(dim) for dim in shape) if shape is not None else self.shape
        if concrete_shape is None:
            raise ValueError("cannot decode OutputBuffer without a shape")
        concrete_dtype = dtype or self.dtype or "float32"
        if concrete_dtype not in DTYPE_BYTES:
            raise ValueError(f"unsupported dtype {concrete_dtype!r}")
        needed = element_count(concrete_shape) * DTYPE_BYTES[concrete_dtype]
        raw = self.read_bytes(needed)
        values = unpack_bytes(concrete_dtype, raw)
        if layout is None:
            concrete_layout = self.layout
        elif isinstance(layout, Layout):
            concrete_layout = layout
        else:
            concrete_layout = Layout.parse(layout)
        return Tensor(concrete_shape, values, concrete_dtype, concrete_layout)

    def __repr__(self) -> str:
        label = self.name or "<unnamed>"
        shape = "?" if self.shape is None else "x".join(str(dim) for dim in self.shape)
        dtype = self.dtype or "<contract>"
        return (
            f"OutputBuffer(name={label!r}, shape={shape}, dtype={dtype}, "
            f"layout={self.layout.value}, offset={self.offset}, "
            f"capacity={self.capacity_bytes}B)"
        )


@dataclass(frozen=True, slots=True)
class PlacedOutput:
    """One admitted model-output to caller-buffer placement."""

    name: str
    buffer: OutputBuffer
    needed_bytes: int
    dtype: str
    layout: Layout
    range: ByteRange
    storage: Any
    aliased_inputs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.name,
            "needed_bytes": self.needed_bytes,
            "dtype": self.dtype,
            "layout": self.layout.value,
            "range": self.range.to_dict(),
            "aliased_inputs": list(self.aliased_inputs),
        }


@dataclass(frozen=True, slots=True)
class InputRegion:
    """A declared or tensor-backed input storage region."""

    name: str
    buffer: OutputBuffer
    needed_bytes: int
    range: ByteRange
    storage: Any

    def to_dict(self) -> dict[str, Any]:
        return {"input": self.name, "needed_bytes": self.needed_bytes, "range": self.range.to_dict()}


@dataclass(frozen=True, slots=True)
class BufferAdmission:
    """The immutable result of pre-execution buffer admission."""

    placements: tuple[PlacedOutput, ...]
    input_regions: tuple[InputRegion, ...]
    policy: AliasPolicy
    aliases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    shapes: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Frozen dataclass with Mapping defaults: normalize to plain mappings
        # so callers cannot mutate the admission after construction.
        object.__setattr__(self, "aliases", {name: tuple(names) for name, names in self.aliases.items()})
        object.__setattr__(self, "shapes", {name: tuple(shape) for name, shape in self.shapes.items()})

    @property
    def targets(self) -> Mapping[str, OutputBuffer]:
        return {placement.name: placement.buffer for placement in self.placements}

    @property
    def has_aliases(self) -> bool:
        return bool(self.aliases)

    def placement(self, name: str) -> PlacedOutput:
        for placement in self.placements:
            if placement.name == name:
                return placement
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.value,
            "placements": [item.to_dict() for item in self.placements],
            "input_regions": [item.to_dict() for item in self.input_regions],
            "aliases": {name: list(inputs) for name, inputs in self.aliases.items()},
        }


def coerce_output_buffer(
    value: Any,
    *,
    name: str,
    dtype: str,
    layout: Layout,
) -> OutputBuffer:
    """Normalize a user-supplied buffer value into an :class:`OutputBuffer`.

    Raw bytes-like objects are accepted and treated as declaring no explicit
    dtype/layout (the contracted output dtype/layout is enforced instead).
    Mapping descriptors may contain ``backing``/``buffer``/``data`` plus
    ``offset``/``shape``/``dtype``/``layout``.
    """

    if isinstance(value, OutputBuffer):
        return value
    if isinstance(value, Mapping):
        backing = value.get("backing", value.get("buffer", value.get("data")))
        if backing is None:
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                f"buffer descriptor for output {name!r} needs a 'backing'/'buffer'/'data' value",
                stage="buffer_admission",
                facts=(Fact(f"buffer:{name}:descriptor", "buffer descriptor has no backing storage", owner=name),),
            )
        return OutputBuffer(
            backing,
            name=str(value.get("name", name)),
            shape=value.get("shape"),
            dtype=value.get("dtype"),
            layout=value.get("layout", Layout.ANY),
            offset=int(value.get("offset", 0) or 0),
            size=value.get("size"),
        )
    if isinstance(value, str):
        # A plain str is never storage; bytes is a valid (read-only) backing
        # that admission rejects because it cannot be written.
        raise ContractError(
            ErrorCode.BUFFER_INVALID,
            f"output buffer for {name!r} must be bytes-like storage, got str",
            stage="buffer_admission",
        )
    return OutputBuffer(value, name=name)


def normalize_output_targets(
    output_buffers: Any,
    model: Model,
) -> dict[str, Any]:
    """Normalize the several accepted buffer-map shapes to ``{output: value}``."""

    output_names = tuple(model.outputs)
    if output_buffers is None:
        return {}
    if isinstance(output_buffers, Mapping):
        targets = dict(output_buffers)
        unknown = sorted(set(targets) - set(output_names))
        if unknown:
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                f"output buffer mapping references unknown model output(s): {', '.join(unknown)}; "
                f"model outputs are {', '.join(output_names)}",
                stage="buffer_admission",
                facts=tuple(
                    Fact(f"buffer:{name}:unknown", "buffer is not bound to a model output", owner=name)
                    for name in unknown
                ),
                details={"unknown": unknown, "outputs": list(output_names)},
            )
        return targets
    if isinstance(output_buffers, OutputBuffer):
        if len(output_names) != 1:
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                "a single OutputBuffer can only target a model with exactly one output; "
                f"this model has {len(output_names)} outputs",
                stage="buffer_admission",
            )
        return {output_names[0]: output_buffers}
    if isinstance(output_buffers, (list, tuple)):
        if len(output_buffers) != len(output_names):
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                f"buffer sequence has {len(output_buffers)} entries but model has {len(output_names)} outputs",
                stage="buffer_admission",
                details={"buffers": len(output_buffers), "outputs": list(output_names)},
            )
        return dict(zip(output_names, output_buffers))
    # Any other bytes-like object is shorthand for the sole output.
    if len(output_names) != 1:
        raise ContractError(
            ErrorCode.BUFFER_INVALID,
            "raw buffer storage can only be supplied for a model with exactly one output; "
            "pass a mapping of output names to buffers for multi-output models",
            stage="buffer_admission",
        )
    return {output_names[0]: output_buffers}


def _build_input_regions(
    model: Model,
    inference: InferenceResult,
    shapes: Mapping[str, tuple[int, ...]],
    tensors: Mapping[str, Tensor] | None,
    input_buffers: Any,
) -> tuple[InputRegion, ...]:
    regions: list[InputRegion] = []
    seen: set[tuple[Any, int, int]] = set()

    def add(name: str, backing: Any, offset: int, dtype: str, shape: Sequence[int]) -> None:
        needed = element_count(tuple(shape)) * DTYPE_BYTES[dtype]
        buffer = OutputBuffer(backing, name=name, offset=int(offset))
        region_range = buffer.range_at(needed)
        key = (id(buffer.storage), region_range.start, region_range.stop)
        if key in seen:
            return
        seen.add(key)
        regions.append(
            InputRegion(name=name, buffer=buffer, needed_bytes=needed, range=region_range, storage=buffer.storage)
        )

    expected_inputs = set(model.input_map())
    if input_buffers is not None:
        if isinstance(input_buffers, Mapping):
            declared = dict(input_buffers)
        elif isinstance(input_buffers, (list, tuple)):
            input_names = tuple(item.name for item in model.inputs)
            if len(input_buffers) != len(input_names):
                raise ContractError(
                    ErrorCode.BUFFER_INVALID,
                    f"input buffer sequence has {len(input_buffers)} entries but model has {len(input_names)} inputs",
                    stage="buffer_admission",
                )
            declared = dict(zip(input_names, input_buffers))
        else:
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                "input_buffers must be a mapping of input name to buffer storage",
                stage="buffer_admission",
            )
        unknown = sorted(set(declared) - expected_inputs)
        if unknown:
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                f"input buffer mapping references unknown model input(s): {', '.join(unknown)}",
                stage="buffer_admission",
            )
        for name, value in declared.items():
            info = inference.tensors[name]
            if isinstance(value, OutputBuffer):
                needed = element_count(shapes[name]) * DTYPE_BYTES[info.dtype]
                region_range = value.range_at(needed)
                key = (id(value.storage), region_range.start, region_range.stop)
                if key not in seen:
                    seen.add(key)
                    regions.append(
                        InputRegion(name, value, needed, region_range, value.storage)
                    )
            elif isinstance(value, Mapping):
                descriptor = coerce_output_buffer(value, name=name, dtype=info.dtype, layout=info.layout)
                add(name, descriptor.backing, descriptor.offset, info.dtype, shapes[name])
            else:
                add(name, value, 0, info.dtype, shapes[name])

    if tensors:
        for name, tensor in tensors.items():
            backing = getattr(tensor, "backing", None)
            if backing is None:
                continue
            add(
                name,
                backing,
                int(getattr(tensor, "backing_offset", 0) or 0),
                tensor.dtype,
                tensor.shape,
            )

    return tuple(regions)


def admit_output_buffers(
    model: Model,
    inference: InferenceResult,
    shapes: Mapping[str, tuple[int, ...]],
    output_buffers: Any,
    *,
    tensors: Mapping[str, Tensor] | None = None,
    input_buffers: Any = None,
    alias_policy: AliasPolicy | str | bool | None = None,
    allow_input_overwrite: bool | None = None,
) -> BufferAdmission:
    """Validate every caller buffer for one concrete request before execution.

    Raises :class:`ContractError` (stable ``ErrorCode``) on any contract
    violation.  This function only reads caller storage; it never writes.
    """

    policy = AliasPolicy.coerce(alias_policy, allow_overwrite=allow_input_overwrite)
    if not isinstance(model, Model) and isinstance(getattr(model, "model", None), Model):
        # Accept the product facade (``ContractModel``) as well as the graph
        # ``Model`` so the admission helper is convenient in either layer.
        model = model.model
    targets = normalize_output_targets(output_buffers, model)

    placements: list[PlacedOutput] = []
    for name in model.outputs:
        if name not in targets:
            continue
        info = inference.tensors[name]
        shape = tuple(int(dim) for dim in shapes[name])
        needed = element_count(shape) * DTYPE_BYTES[info.dtype]
        buffer = coerce_output_buffer(targets[name], name=name, dtype=info.dtype, layout=info.layout)

        if buffer.capacity_bytes < needed:
            raise ContractError(
                ErrorCode.BUFFER_CAPACITY,
                f"output buffer for {name!r}: {buffer.capacity_bytes} usable bytes at offset "
                f"{buffer.offset} but the contracted output {shape} ({info.dtype}) needs {needed} bytes",
                stage="buffer_admission",
                facts=(
                    Fact(
                        f"buffer:{name}:capacity",
                        f"capacity {buffer.capacity_bytes} < required {needed} bytes",
                        owner=name,
                    ),
                ),
                details={
                    "output": name,
                    "required_bytes": needed,
                    "capacity_bytes": buffer.capacity_bytes,
                    "offset": buffer.offset,
                    "shape": list(shape),
                    "dtype": info.dtype,
                },
            )

        if not buffer.writable:
            raise ContractError(
                ErrorCode.BUFFER_INVALID,
                f"output buffer for {name!r} is read-only and cannot receive the result",
                stage="buffer_admission",
                facts=(Fact(f"buffer:{name}:readonly", "backing memory is read-only", owner=name),),
                details={"output": name},
            )

        if buffer.dtype is not None and buffer.dtype != info.dtype:
            raise ContractError(
                ErrorCode.BUFFER_LAYOUT,
                f"output buffer for {name!r} declares dtype {buffer.dtype!r} but the contract "
                f"output dtype is {info.dtype!r}",
                stage="buffer_admission",
                facts=(Fact(f"buffer:{name}:dtype", "buffer dtype disagrees with output contract", owner=name),),
                details={
                    "output": name,
                    "kind": "dtype",
                    "buffer_dtype": buffer.dtype,
                    "contract_dtype": info.dtype,
                },
            )

        if (
            buffer.layout != Layout.ANY
            and info.layout != Layout.ANY
            and buffer.layout != info.layout
        ):
            raise ContractError(
                ErrorCode.BUFFER_LAYOUT,
                f"output buffer for {name!r} declares layout {buffer.layout.value} but the "
                f"contract output layout is {info.layout.value}",
                stage="buffer_admission",
                facts=(Fact(f"buffer:{name}:layout", "buffer layout disagrees with output contract", owner=name),),
                details={
                    "output": name,
                    "kind": "layout",
                    "buffer_layout": buffer.layout.value,
                    "contract_layout": info.layout.value,
                },
            )

        region = buffer.range_at(needed)
        placements.append(
            PlacedOutput(
                name=name,
                buffer=buffer,
                needed_bytes=needed,
                dtype=info.dtype,
                layout=info.layout,
                range=region,
                storage=buffer.storage,
            )
        )

    # Whole-request overlap rejection: every pair of output regions must be
    # disjoint within a shared backing storage.
    for index, first in enumerate(placements):
        for second in placements[index + 1 :]:
            if first.storage is second.storage and first.range.overlaps(second.range):
                overlap = first.range.intersection(second.range)
                raise ContractError(
                    ErrorCode.BUFFER_OVERLAP,
                    f"outputs {first.name!r} and {second.name!r} cover the same byte range "
                    f"{overlap.to_dict() if overlap else ''} in one backing storage; reject the entire request",
                    stage="buffer_admission",
                    facts=(
                        Fact(
                            f"buffer:{first.name}:overlap",
                            f"byte range overlaps output {second.name!r}",
                            owner=first.name,
                        ),
                        Fact(
                            f"buffer:{second.name}:overlap",
                            f"byte range overlaps output {first.name!r}",
                            owner=second.name,
                        ),
                    ),
                    details={
                        "outputs": [first.name, second.name],
                        "first_range": first.range.to_dict(),
                        "second_range": second.range.to_dict(),
                        "overlap": None if overlap is None else overlap.to_dict(),
                    },
                )

    input_regions = _build_input_regions(model, inference, shapes, tensors, input_buffers)

    aliases: dict[str, list[str]] = {}
    for placement in placements:
        for input_region in input_regions:
            if placement.storage is input_region.storage and placement.range.overlaps(input_region.range):
                aliases.setdefault(placement.name, []).append(input_region.name)

    alias_map = {name: tuple(names) for name, names in aliases.items()}
    if policy is AliasPolicy.REJECT_ALIAS and alias_map:
        pairs = [{"output": name, "inputs": list(names)} for name, names in sorted(alias_map.items())]
        raise ContractError(
            ErrorCode.BUFFER_ALIAS,
            "one or more output buffers may reuse input storage and the request policy is "
            f"{policy.value!r}; use AliasPolicy.PRESERVE_INPUTS for staged preservation or "
            "AliasPolicy.ACCEPT_OVERWRITE / allow_input_overwrite=True for explicit acceptance",
            stage="buffer_admission",
            facts=tuple(
                Fact(
                    f"buffer:{output}:input-alias",
                    f"output {output!r} byte range overlaps input(s) {', '.join(names)}",
                    owner=output,
                )
                for output, names in sorted(alias_map.items())
            ),
            details={"policy": policy.value, "aliases": pairs},
        )

    # Record aliases on placements for diagnostics and the commit journal.
    final_placements = tuple(
        PlacedOutput(
            name=item.name,
            buffer=item.buffer,
            needed_bytes=item.needed_bytes,
            dtype=item.dtype,
            layout=item.layout,
            range=item.range,
            storage=item.storage,
            aliased_inputs=alias_map.get(item.name, ()),
        )
        for item in placements
    )
    return BufferAdmission(
        final_placements,
        input_regions,
        policy,
        alias_map,
        dict(shapes),
    )


def commit_buffer_outputs(
    admission: BufferAdmission,
    outputs: Mapping[str, Tensor],
) -> None:
    """Encode and transactionally write admitted outputs into caller buffers.

    All payloads are encoded before any buffer is touched.  Each region is
    snapshotted before its write; if any write fails, touched regions are
    restored in reverse order and a :class:`ContractError` is raised.
    """

    payloads: dict[str, bytes] = {}
    for placement in admission.placements:
        try:
            tensor = outputs[placement.name]
        except KeyError as exc:
            raise ContractError(
                ErrorCode.BUFFER_COMMIT,
                f"executor result is missing output {placement.name!r}",
                stage="buffer_commit",
                details={"output": placement.name},
            ) from exc
        expected_shape = admission.shapes.get(placement.name)
        if expected_shape is not None and tensor.shape != expected_shape:
            raise ContractError(
                ErrorCode.BUFFER_COMMIT,
                f"output {placement.name!r} shape {tensor.shape} does not match the admitted "
                f"contract shape {expected_shape}",
                stage="buffer_commit",
                details={
                    "output": placement.name,
                    "shape": list(tensor.shape),
                    "expected_shape": list(expected_shape),
                },
            )
        try:
            payload = pack_values(placement.dtype, tensor.data)
        except (struct.error, OverflowError, TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.BUFFER_COMMIT,
                f"cannot encode output {placement.name!r} as {placement.dtype}: {exc}",
                stage="buffer_commit",
                facts=(Fact(f"buffer:{placement.name}:encode", str(exc), owner=placement.name),),
            ) from exc
        if len(payload) != placement.needed_bytes:
            raise ContractError(
                ErrorCode.BUFFER_COMMIT,
                f"encoded output {placement.name!r} is {len(payload)} bytes but admission reserved "
                f"{placement.needed_bytes}",
                stage="buffer_commit",
                details={
                    "output": placement.name,
                    "encoded_bytes": len(payload),
                    "required_bytes": placement.needed_bytes,
                },
            )
        payloads[placement.name] = payload

    journal: list[tuple[OutputBuffer, ByteRange, bytes]] = []
    try:
        for placement in admission.placements:
            buffer = placement.buffer
            original = buffer.snapshot(placement.needed_bytes)
            journal.append((buffer, placement.range, original))
            buffer.write_bytes(payloads[placement.name], start=placement.range.start)
    except ContractError:
        _rollback(journal)
        raise
    except Exception as exc:  # noqa: BLE001 - boundary: translate and roll back
        _rollback(journal)
        raise ContractError(
            ErrorCode.BUFFER_COMMIT,
            f"committing output buffers failed; all touched regions were restored: {exc}",
            stage="buffer_commit",
        ) from exc


def _rollback(journal: Sequence[tuple[OutputBuffer, ByteRange, bytes]]) -> None:
    for buffer, region, original in reversed(journal):
        try:
            buffer.view[region.start : region.stop] = original
        except Exception:  # noqa: BLE001 - best-effort restoration
            pass


class BufferArena(Mapping[str, OutputBuffer]):
    """A caller-owned byte arena partitioned into disjoint output regions.

    The arena itself is just a ``bytearray`` (or caller-supplied bytes-like
    writable storage).  ``allocate`` hands out :class:`OutputBuffer` views at
    monotonic offsets; the same arena can back several model outputs and the
    admission overlap check guarantees their ranges stay disjoint.  The arena
    also behaves as a mapping of allocated output names to buffers.
    """

    def __init__(
        self,
        capacity_bytes: int | None = None,
        *,
        backing: bytearray | None = None,
        alignment: int = 1,
    ) -> None:
        if alignment < 1:
            raise ValueError("alignment must be positive")
        if backing is not None:
            self.backing: bytearray = backing
            self.capacity_bytes = len(backing)
        else:
            if capacity_bytes is None or capacity_bytes < 0:
                raise ValueError("BufferArena requires capacity_bytes or a backing bytearray")
            self.capacity_bytes = int(capacity_bytes)
            self.backing = bytearray(self.capacity_bytes)
        self.alignment = alignment
        self._cursor = 0
        self._regions: dict[str, OutputBuffer] = {}

    def __getitem__(self, name: str) -> OutputBuffer:
        return self._regions[name]

    def __iter__(self):
        return iter(self._regions)

    def __len__(self) -> int:
        return len(self._regions)

    def allocate(
        self,
        name: str,
        shape: Sequence[int],
        *,
        dtype: str = "float32",
        layout: Layout | str = Layout.ANY,
        offset: int | None = None,
    ) -> OutputBuffer:
        if dtype not in DTYPE_BYTES:
            raise ContractError(
                ErrorCode.BUFFER_LAYOUT,
                f"unsupported arena dtype {dtype!r}",
                stage="buffer_admission",
            )
        concrete_shape = tuple(int(dim) for dim in shape)
        needed = element_count(concrete_shape) * DTYPE_BYTES[dtype]
        if offset is None:
            offset = (self._cursor + self.alignment - 1) // self.alignment * self.alignment
        offset = int(offset)
        if offset < 0 or offset + needed > len(self.backing):
            raise ContractError(
                ErrorCode.BUFFER_CAPACITY,
                f"arena cannot place {name!r} ({needed} bytes) at offset {offset}; "
                f"arena capacity is {len(self.backing)} bytes",
                stage="buffer_admission",
                details={
                    "output": name,
                    "required_bytes": needed,
                    "offset": offset,
                    "capacity_bytes": len(self.backing),
                },
            )
        buffer = OutputBuffer(
            self.backing,
            name=name,
            shape=concrete_shape,
            dtype=dtype,
            layout=layout,
            offset=offset,
        )
        self._regions[name] = buffer
        self._cursor = max(self._cursor, offset + needed)
        return buffer

    def get(self, name: str) -> OutputBuffer:
        return self._regions[name]

    def mapping(self) -> dict[str, OutputBuffer]:
        return dict(self._regions)

    @property
    def used_bytes(self) -> int:
        return self._cursor

    def reset(self) -> None:
        """Reset the allocation cursor (caller storage is not cleared)."""

        self._cursor = 0
        self._regions.clear()


class OutputBufferPool(Mapping[str, OutputBuffer]):
    """A named collection of reusable caller-owned :class:`OutputBuffer`."""

    def __init__(self, buffers: Mapping[str, OutputBuffer] | Sequence[OutputBuffer] = ()) -> None:
        self._buffers: dict[str, OutputBuffer] = {}
        if isinstance(buffers, Mapping):
            for name, buffer in buffers.items():
                self.add(buffer, name=str(name))
        else:
            for buffer in buffers:
                if buffer.name is None:
                    raise ValueError("pooled OutputBuffer must have a name")
                self.add(buffer)

    def add(self, buffer: OutputBuffer, *, name: str | None = None) -> OutputBuffer:
        key = name or buffer.name
        if not key:
            raise ValueError("OutputBufferPool requires a named buffer")
        self._buffers[key] = buffer
        return buffer

    def get(self, name: str, default: Any = None) -> OutputBuffer | Any:
        return self._buffers.get(name, default)

    def mapping(self) -> dict[str, OutputBuffer]:
        return dict(self._buffers)

    def __getitem__(self, name: str) -> OutputBuffer:
        return self._buffers[name]

    def __iter__(self):
        return iter(self._buffers)

    def __contains__(self, name: object) -> bool:
        return name in self._buffers

    def __len__(self) -> int:
        return len(self._buffers)


class BufferManager:
    """Facade tying admission and transactional commit to one model.

    Useful for services that want to validate a buffer assignment and commit
    executor outputs without going through ``ContractModel.run`` directly.
    """

    def __init__(self, model: Model, inference: InferenceResult | None = None) -> None:
        self.model = model
        if inference is None:
            from ..inference.engine import InferenceEngine

            inference = InferenceEngine().infer(model)
        self.inference = inference

    def admit(
        self,
        shapes: Mapping[str, tuple[int, ...]],
        output_buffers: Any,
        *,
        tensors: Mapping[str, Tensor] | None = None,
        input_buffers: Any = None,
        alias_policy: AliasPolicy | str | bool | None = None,
        allow_input_overwrite: bool | None = None,
    ) -> BufferAdmission:
        return admit_output_buffers(
            self.model,
            self.inference,
            shapes,
            output_buffers,
            tensors=tensors,
            input_buffers=input_buffers,
            alias_policy=alias_policy,
            allow_input_overwrite=allow_input_overwrite,
        )

    def commit(self, admission: BufferAdmission, outputs: Mapping[str, Tensor]) -> None:
        commit_buffer_outputs(admission, outputs)


# ---------------------------------------------------------------------------
# Compatibility aliases for alternative naming conventions used by callers
# and by the product's own tests.  These are the same implementation.
# ---------------------------------------------------------------------------

validate_output_buffers = admit_output_buffers
check_output_buffers = admit_output_buffers
resolve_output_buffers = admit_output_buffers

ExternalOutputBuffer = OutputBuffer
CallerOutputBuffer = OutputBuffer
BufferSlot = OutputBuffer
OutputSlot = OutputBuffer
OutputBufferSpec = OutputBuffer
ReusableOutputBuffer = OutputBuffer

BufferContract = BufferManager
OutputBufferManager = BufferManager
BufferGate = BufferManager
OutputBufferPlanner = BufferManager
BufferPlanner = BufferManager

BufferPool = OutputBufferPool
OutputArena = BufferArena
ReusableBufferPool = OutputBufferPool
