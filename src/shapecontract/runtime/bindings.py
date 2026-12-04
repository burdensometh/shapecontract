"""Request shape binding and pre-allocation contract validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Layout, Model
from ..inference.engine import InferenceResult
from .tensor import Tensor


@dataclass(frozen=True, slots=True)
class BoundRequest:
    inputs: Mapping[str, Tensor]
    bindings: Mapping[str, int]
    shapes: Mapping[str, tuple[int, ...]]
    facts: tuple[Fact, ...]
    outputs: tuple[str, ...]
    nodes: tuple[str, ...]


class RequestBinder:
    def bind(
        self,
        model: Model,
        inference: InferenceResult,
        inputs: Mapping[str, Tensor],
        *,
        outputs: Iterable[str] | None = None,
    ) -> BoundRequest:
        expected = model.input_map()
        missing = sorted(expected.keys() - inputs.keys())
        extra = sorted(inputs.keys() - expected.keys())
        if missing:
            raise ContractError(
                ErrorCode.INPUT_MISSING,
                f"missing model inputs: {', '.join(missing)}",
                stage="bind",
                details={"inputs": missing},
            )
        if extra:
            raise ContractError(
                ErrorCode.INPUT_EXTRA,
                f"unknown model inputs: {', '.join(extra)}",
                stage="bind",
                details={"inputs": extra},
            )
        selected, node_names = _select_outputs(model, outputs)
        if outputs is None:
            system = inference.constraints.clone()
        else:
            # A partial request is validated against its dependency cone only:
            # constraints owned by unselected sibling branches cannot block it,
            # while shared producers keep their full constraint set.
            system = inference.constraints.scoped(node_names)
        request_facts: list[Fact] = []
        for name, spec in expected.items():
            tensor = inputs[name]
            if tensor.dtype != spec.dtype:
                raise ContractError(
                    ErrorCode.INPUT_DTYPE,
                    f"input {name!r} has dtype {tensor.dtype}, expected {spec.dtype}",
                    stage="bind",
                    facts=(Fact(f"request:{name}:dtype", "request dtype disagrees with model contract", owner=name),),
                )
            if spec.layout != Layout.ANY and tensor.layout != spec.layout:
                raise ContractError(
                    ErrorCode.INPUT_LAYOUT,
                    f"input {name!r} has layout {tensor.layout.value}, expected {spec.layout.value}",
                    stage="bind",
                    facts=(Fact(f"request:{name}:layout", "request layout disagrees with model contract", owner=name),),
                )
            symbolic = inference.tensors[name].shape
            if len(tensor.shape) != len(symbolic):
                raise ContractError(
                    ErrorCode.SHAPE_CONTRADICTION,
                    f"input {name!r} has rank {len(tensor.shape)}, expected {len(symbolic)}",
                    stage="bind",
                    facts=(Fact(f"request:{name}:rank", "request rank disagrees with model contract", owner=name),),
                )
            for axis, (expression, concrete) in enumerate(zip(symbolic, tensor.shape)):
                fact = Fact(
                    f"request:{name}:axis:{axis}",
                    f"request input {name} axis {axis} has extent {concrete}",
                    owner=name,
                )
                request_facts.append(fact)
                system.add_equality(expression, concrete, fact)

        solved = system.validate_complete({})
        if outputs is None:
            shapes = inference.concrete_shapes(solved.bindings)
        else:
            keep = set(expected)
            wanted = set(node_names)
            for node in model.nodes:
                if node.name in wanted:
                    keep.update(node.outputs)
            shapes = {
                name: inference.concrete_shape(name, solved.bindings)
                for name in inference.tensors
                if name in keep
            }
        return BoundRequest(dict(inputs), solved.bindings, shapes, tuple(request_facts), selected, node_names)


def _select_outputs(
    model: Model,
    outputs: Iterable[str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Normalize the requested outputs and the nodes needed to serve them.

    ``None`` keeps the historical whole-graph request: every declared output
    and every node, including ones no output depends on.  An explicit
    selection is validated against the declared outputs and pruned to its
    dependency cone.
    """

    if outputs is None:
        return tuple(model.outputs), tuple(node.name for node in model.nodes)
    if isinstance(outputs, str):
        outputs = (outputs,)
    selected = tuple(dict.fromkeys(outputs))
    if not selected:
        raise ContractError(
            ErrorCode.OUTPUT_UNKNOWN,
            "request selects no outputs",
            stage="bind",
            details={"outputs": [], "available": list(model.outputs)},
        )
    unknown = [name for name in selected if name not in model.outputs]
    if unknown:
        raise ContractError(
            ErrorCode.OUTPUT_UNKNOWN,
            f"unknown model outputs: {', '.join(unknown)}",
            stage="bind",
            details={"outputs": list(unknown), "available": list(model.outputs)},
        )
    return selected, model.required_nodes(selected)
