"""Request shape binding and pre-allocation contract validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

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

        solved = self._validate(system, inference, inputs)
        shapes = inference.concrete_shapes(solved.bindings)
        return BoundRequest(dict(inputs), solved.bindings, shapes, tuple(request_facts))

    def _validate(self, system, inference: InferenceResult, inputs: Mapping[str, Tensor]):
        try:
            return system.validate_complete({})
        except ContractError as error:
            if error.code not in {ErrorCode.SHAPE_CONTRADICTION, ErrorCode.SHAPE_UNRESOLVED}:
                raise
            raise _with_relation_context(error, inference, inputs) from error


def _with_relation_context(
    error: ContractError,
    inference: InferenceResult,
    inputs: Mapping[str, Tensor],
) -> ContractError:
    """Attach concrete input and relation evidence to a binding conflict.

    The failing solve already records the involved model/request facts.  Here
    we identify which declared relations those facts came from and list the
    concrete extents the request supplied at each declared selector, so the
    message names the inputs and relations instead of only constraint symbols.
    """

    conflict_facts = {fact.fact_id for fact in error.facts}
    unresolved = set(error.details.get("symbols", ()))
    relations = [
        relation
        for relation in inference.relations
        if f"relation:{relation.relation_id}" in conflict_facts
        or (_relation_symbols(relation) & unresolved)
    ]
    details = dict(error.details)
    if relations:
        details["relations"] = [
            {
                "id": relation.relation_id,
                "kind": relation.kind,
                "declaration": relation.declaration,
                "source": None if relation.source is None else relation.source.render(),
            }
            for relation in relations
        ]
    extents: dict[str, list[dict[str, int]]] = {}
    # Record the concrete extents named by the conflicting relations' selectors.
    for relation in relations:
        for selector in relation.selectors:
            tensor = inputs.get(selector.tensor)
            if tensor is None or selector.axis >= len(tensor.shape):
                continue
            extents.setdefault(selector.tensor, [])
            entry = {"axis": selector.axis, "extent": int(tensor.shape[selector.axis])}
            if entry not in extents[selector.tensor]:
                extents[selector.tensor].append(entry)
    for name in extents:
        extents[name].sort(key=lambda item: item["axis"])
    if extents:
        details["input_extents"] = extents
    if relations:
        joined = ", ".join(f"{item.relation_id}: {item.declaration}" for item in relations)
        if error.code == ErrorCode.SHAPE_UNRESOLVED:
            message = f"{error.message}; relation(s) involving unresolved symbols: {joined}"
        else:
            message = f"{error.message}; relation(s) in conflict: {joined}"
    else:
        message = error.message
    return ContractError(
        error.code,
        message,
        stage=error.stage,
        facts=error.facts,
        details=details,
    )


def _relation_symbols(relation) -> set[str]:
    result: set[str] = set()
    for side in (relation.left, relation.right, relation.lower, relation.upper):
        if side is None:
            continue
        result.update(side.symbols())
    return result

