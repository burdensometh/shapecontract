"""Backward tracing of broadcast dimensions through shape propagation.

The broadcast compiler records the immediate graph tensors on both sides of
every per-axis condition.  This module walks those coordinates back through
the producing operators (transpose permutations, reshape products, concat
sums, ...) so a diagnostic can still name the original contract input axis
after shapes have been propagated.

The axis mapping rules mirror :class:`shapecontract.inference.explain.
InferenceExplainer`; keeping them in one place here lets constraint
provenance and the human-readable shape trace never disagree.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Mapping, Sequence

from ..constraints.system import TraceLink
from ..graph.model import Model, Node

if TYPE_CHECKING:
    from ..constraints.expr import DimExpr
    from .engine import TensorInfo


def map_output_axis(
    node: Node,
    output_axis: int,
    output_rank: int,
    input_shapes: Sequence[Sequence["DimExpr"]],
) -> tuple[tuple[int, int, str], ...]:
    """Map one output axis of ``node`` to ``(input_index, input_axis, rule)``.

    Returns every input coordinate the output axis depends on (reshape and
    concat-axis fan out to several).  The mapping is purely positional and
    therefore works on symbolic shapes as well as concrete ones.
    """

    op = node.op
    if op == "identity":
        return ((0, output_axis, "identity"),)

    if op in {"add", "mul"}:
        references: list[tuple[int, int, str]] = []
        for index, shape in enumerate(input_shapes):
            input_axis = output_axis - (output_rank - len(shape))
            if input_axis >= 0:
                references.append((index, input_axis, "right-aligned-broadcast"))
        return tuple(references)

    if op == "matmul":
        left_rank = len(input_shapes[0])
        right_rank = len(input_shapes[1])
        if output_axis == output_rank - 2:
            return ((0, left_rank - 2, "matmul-row"),)
        if output_axis == output_rank - 1:
            return ((1, right_rank - 1, "matmul-column"),)
        references = []
        batch_rank = output_rank - 2
        for index, shape in enumerate(input_shapes):
            input_batch_rank = len(shape) - 2
            input_axis = output_axis - (batch_rank - input_batch_rank)
            if input_axis >= 0:
                references.append((index, input_axis, "matmul-batch-broadcast"))
        return tuple(references)

    if op == "reshape":
        # The preserved element-count equality ties every input axis to the
        # reshaped output; each input coordinate is part of the provenance.
        return tuple(
            (0, axis, "reshape-element-product")
            for axis in range(len(input_shapes[0]))
        )

    if op == "transpose":
        raw = node.attrs.get("perm")
        rank = len(input_shapes[0])
        if raw is None:
            permutation = tuple(reversed(range(rank)))
        else:
            permutation = tuple(_normalize(int(axis), rank) for axis in raw)
        input_axis = permutation[output_axis]
        return ((0, input_axis, "transpose-permutation"),)

    if op == "concat":
        rank = len(input_shapes[0])
        concat_axis = _normalize(int(node.attrs.get("axis", 0)), rank)
        rule = "concat-axis-sum" if output_axis == concat_axis else "concat-axis-equality"
        return tuple((index, output_axis, rule) for index in range(len(input_shapes)))

    if op == "reduce_sum":
        rank = len(input_shapes[0])
        axes = {_normalize(int(axis), rank) for axis in node.attrs["axes"]}
        keepdims = bool(node.attrs.get("keepdims", False))
        if keepdims:
            if output_axis in axes:
                # The kept axis is the constant extent 1; it has no source
                # coordinate.
                return ()
            return ((0, output_axis, "reduce-preserved-axis"),)
        remaining = [axis for axis in range(rank) if axis not in axes]
        return ((0, remaining[output_axis], "reduce-remove-axis"),)

    if op == "slice":
        rank = len(input_shapes[0])
        slice_axis = _normalize(int(node.attrs.get("axis", 0)), rank)
        rule = "slice-window" if output_axis == slice_axis else "slice-preserve-axis"
        return ((0, output_axis, rule),)

    return ()


def trace_axis_chain(
    model: Model,
    tensors: Mapping[str, "TensorInfo"],
    root_tensor: str,
    root_axis: int,
    *,
    site_node: str,
) -> tuple[TraceLink, ...]:
    """Return the deterministic backward trace for one broadcast side axis.

    The first link is the immediate operand coordinate at the broadcast site;
    subsequent links are upstream coordinates reached through producer
    nodes.  Graph validation guarantees producers precede consumers, so the
    walk is acyclic; the ``seen`` guard and depth cap are defensive.
    """

    nodes_by_output = {
        output: node for node in model.nodes for output in node.outputs
    }
    links: list[TraceLink] = [
        TraceLink(root_tensor, root_axis, "broadcast", site_node)
    ]
    visited: set[tuple[str, int]] = {(root_tensor, root_axis)}
    frontier: deque[tuple[str, int]] = deque([(root_tensor, root_axis)])
    depth = 0
    while frontier and depth < 32:
        depth += 1
        tensor_name, axis = frontier.popleft()
        info = tensors.get(tensor_name)
        if info is None or info.producer == "<input>":
            continue
        node = nodes_by_output.get(tensor_name)
        if node is None:
            continue
        input_shapes = [tensors[name].shape for name in node.inputs]
        references = map_output_axis(node, axis, len(info.shape), input_shapes)
        for input_index, input_axis, rule in references:
            input_name = node.inputs[input_index]
            key = (input_name, input_axis)
            links.append(TraceLink(input_name, input_axis, rule, node.name))
            if key not in visited:
                visited.add(key)
                frontier.append(key)
    return tuple(links)


def _normalize(axis: int, rank: int) -> int:
    normalized = axis + rank if axis < 0 else axis
    if normalized < 0 or normalized >= rank:
        raise ValueError(f"axis {axis} is outside rank {rank}")
    return normalized
