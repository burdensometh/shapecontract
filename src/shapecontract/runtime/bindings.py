"""Request shape binding and pre-allocation contract validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Layout, Model
from ..inference.engine import InferenceResult
from .reshape import materialize_reshape_nodes
from .tensor import Tensor


@dataclass(frozen=True, slots=True)
class BoundRequest:
    inputs: Mapping[str, Tensor]
    bindings: Mapping[str, int]
    shapes: Mapping[str, tuple[int, ...]]
    facts: tuple[Fact, ...]


class RequestBinder:
    def bind(
        self,
        model: Model,
        inference: InferenceResult,
        inputs: Mapping[str, Tensor],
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

        system = inference.constraints.clone()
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

        # First solve pass: hard contradictions (inconsistent request axes,
        # range violations, broadcast failures) raise SC2001 here exactly as
        # before.  The result may still leave synthetic reshape slots
        # unresolved; those are materialized explicitly below so that a
        # non-integral -1 or a symbol conflict is rejected by the shape
        # contract (SC2001) instead of surfacing as a vague unresolved symbol.
        solved = system.solve({})

        # Per-request materialization of symbolic reshape templates.  This is
        # the pre-planning gate: every reshape target is frozen to the concrete
        # shape for THIS binding, and divisibility/conflict failures raise
        # before the memory planner or cache commit are touched.
        reshape_shapes = materialize_reshape_nodes(model, inference, inputs, solved.bindings)

        solved = system.validate_complete({})
        shapes = inference.concrete_shapes(solved.bindings)
        # The contract materializer is the authoritative per-request target
        # for reshape outputs; it agrees with the solver-derived shape for
        # every accepted request and keeps all later stages on one rule.
        for output_name, target in reshape_shapes.items():
            shapes[output_name] = target
        return BoundRequest(dict(inputs), solved.bindings, shapes, tuple(request_facts))

