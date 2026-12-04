"""Explicit signed-axis protocol.

Axis attributes (``axis``, ``axes`` and ``perm`` entries) are **signed
offsets** in the v2 protocol.  A negative value counts backwards from the
last axis of the operator's *own* input tensor::

    resolve_axis(-1, rank=3) == 2

Resolution always happens while the operator is being inferred or executed,
when the concrete input rank is known.  It must never be performed at document
import time against the model's external input rank: a node fed by a
transpose, concat, reshape or matmul can have a different rank from every
model input.  The migration therefore preserves signed axis values verbatim
and only validates their protocol shape here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


def is_integer_axis(value: Any) -> bool:
    """Return whether ``value`` is a JSON integer usable as an axis.

    ``bool`` is excluded even though ``bool`` subclasses ``int``: JSON has a
    distinct boolean type and ``true`` is not a legitimate axis index.
    """

    return isinstance(value, int) and not isinstance(value, bool)


def resolve_axis(axis: int, rank: int) -> int:
    """Resolve a signed axis against an operator input of the given rank."""

    if not is_integer_axis(axis):
        raise TypeError(f"axis must be an integer, got {axis!r}")
    if not is_integer_axis(rank) or rank < 0:
        raise ValueError(f"rank must be a non-negative integer, got {rank!r}")
    normalized = axis + rank if axis < 0 else axis
    if normalized < 0 or normalized >= rank:
        raise ValueError(f"axis {axis} is outside rank {rank}")
    return normalized


# Backwards-compatible alias used by the runtime tensor module and the
# differential checker.
normalize_axis = resolve_axis


def resolve_axes(axes: Iterable[int], rank: int) -> tuple[int, ...]:
    """Resolve a collection of signed axes against one input rank."""

    return tuple(resolve_axis(axis, rank) for axis in axes)


def resolve_permutation(permutation: Sequence[int], rank: int) -> tuple[int, ...]:
    """Resolve and validate a full transpose permutation.

    Every entry is interpreted against the transpose input rank; the resulting
    permutation must be a bijection over ``range(rank)``.
    """

    resolved = tuple(resolve_axis(axis, rank) for axis in permutation)
    if len(resolved) != rank:
        raise ValueError(f"transpose permutation must match input rank {rank}")
    if len(set(resolved)) != rank:
        raise ValueError("transpose permutation must contain each axis once")
    return resolved
