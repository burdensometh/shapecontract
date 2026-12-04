"""Per-request materialization of symbolic ``reshape`` target templates.

A reshape ``shape`` attribute is a *template*, not necessarily a concrete
shape:

* plain integers are fixed extents;
* ``-1`` marks the single inferred extent, derived from the source element
  count after every other extent has been materialized;
* strings name dimension symbols (for example ``"B"``) that may be shared
  with input shape contracts and are bound by the current request;
* dictionaries are canonical dimension expressions (``{"mul": [...]}`` /
  ``{"add": [...]}``) understood by :mod:`shapecontract.constraints.expr`.

Shape inference proves the element-count equality symbolically at model
construction time.  Once a request has supplied its bindings, binding
validation, memory planning, the main executor and the differential
reference executor must all materialize the *same* concrete target through
the rule in this module.  Centralizing the rule repairs the stage-to-stage
breakage where the frozen runtime entries re-parsed the raw template and
treated string dimensions as non-concrete (SC5001).

Every rejection here is a shape-contract rejection
(``ErrorCode.SHAPE_CONTRADICTION``) raised at the ``bind`` stage, i.e.
before the memory planner runs.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from ..constraints.expr import DimExpr, parse_dim
from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Model, Node, reshape_inferred_symbol
from ..inference.engine import InferenceResult
from .tensor import Tensor, element_count

INFERRED_DIM = -1


def internal_reshape_symbols(model: Model) -> frozenset[str]:
    """Return the synthetic ``-1`` symbols introduced by this model's reshapes."""

    names: set[str] = set()
    for node in model.nodes:
        if node.op != "reshape":
            continue
        raw = node.attrs.get("shape")
        if isinstance(raw, list) and any(
            item == INFERRED_DIM and not isinstance(item, bool) for item in raw
        ):
            names.add(reshape_inferred_symbol(node.name))
    return frozenset(names)


def reshape_fact(node: Node, suffix: str, message: str) -> Fact:
    """Build a source-aware fact anchored on a reshape node."""

    return Fact(
        f"node:{node.name}:reshape:{suffix}",
        message,
        source=node.source,
        owner=node.name,
    )


def _template_text(raw_shape: Sequence[object]) -> str:
    return "[" + ", ".join(str(item) for item in raw_shape) + "]"


def _resolve_fixed_dimension(
    item: object,
    bindings: Mapping[str, int],
    node: Node,
    axis: int,
) -> int:
    """Materialize one non-``-1`` template entry against the request binding."""

    # ``bool`` is a subclass of ``int`` but never a legal dimension token.
    if isinstance(item, bool):
        raise _invalid_template(node, raw=None, axis=axis, item=item)
    if isinstance(item, int):
        if item < 0:
            raise ContractError(
                ErrorCode.GRAPH_INVALID,
                f"reshape node {node.name!r} has invalid negative target dimension {item} at axis {axis}",
                stage="infer",
                facts=(reshape_fact(node, "dimension", f"target dimension {item} is negative"),),
            )
        return item
    if isinstance(item, str):
        value = bindings.get(item)
        if value is None:
            raise ContractError(
                ErrorCode.SHAPE_UNRESOLVED,
                f"reshape node {node.name!r} target dimension {item!r} at axis {axis} "
                "is not resolved by this request binding",
                stage="bind",
                details={"node": node.name, "axis": axis, "symbol": item},
                facts=(
                    reshape_fact(
                        node,
                        "unresolved",
                        f"target symbol {item!r} at axis {axis} has no concrete request value",
                    ),
                ),
            )
        return int(value)
    if isinstance(item, DimExpr):
        expression = item
    elif isinstance(item, Mapping):
        try:
            expression = parse_dim(item)
        except ValueError as exc:
            raise _invalid_template(node, raw=None, axis=axis, item=item) from exc
    else:
        raise _invalid_template(node, raw=None, axis=axis, item=item)

    value = expression.evaluate(bindings)
    if value is None:
        raise ContractError(
            ErrorCode.SHAPE_UNRESOLVED,
            f"reshape node {node.name!r} target dimension at axis {axis} ({expression}) "
            "is not resolved by this request binding",
            stage="bind",
            details={"node": node.name, "axis": axis, "expression": str(expression)},
            facts=(
                reshape_fact(
                    node,
                    "unresolved",
                    f"target expression {expression!s} at axis {axis} has unresolved symbols",
                ),
            ),
        )
    return int(value)


def _invalid_template(node: Node, *, raw: Sequence[object] | None, axis: int, item: object) -> ContractError:
    target = _template_text(raw) if raw is not None else repr(item)
    return ContractError(
        ErrorCode.GRAPH_INVALID,
        f"reshape node {node.name!r} has an invalid target dimension {item!r} at axis {axis} in {target}",
        stage="infer",
        facts=(reshape_fact(node, "template", f"invalid reshape target dimension {item!r}"),),
    )


def materialize_reshape_target(
    node: Node,
    raw_shape: Sequence[object] | None,
    source_shape: Sequence[int],
    bindings: Mapping[str, int] | None = None,
) -> tuple[int, ...]:
    """Materialize one reshape target for a concrete request.

    Parameters
    ----------
    node:
        The reshape graph node (used for stable source-aware facts).
    raw_shape:
        The raw ``attrs["shape"]`` template.
    source_shape:
        The concrete shape of the reshape input for this request.
    bindings:
        The per-request symbol bindings produced by the constraint solver.

    Returns
    -------
    tuple[int, ...]
        The fully concrete target shape, with the single ``-1`` slot (if
        any) replaced by the uniquely determined extent.

    Raises
    ------
    ContractError
        ``SC2001`` when the element count cannot be preserved (non-integral
        ``-1`` inference or a symbol conflict); ``SC2002`` when a template
        symbol remains unbound.
    """

    bindings = dict(bindings or {})
    if not isinstance(raw_shape, Sequence) or isinstance(raw_shape, (str, bytes)) or not raw_shape:
        raise ContractError(
            ErrorCode.GRAPH_INVALID,
            f"reshape node {node.name!r} requires a non-empty shape attribute",
            stage="infer",
            facts=(reshape_fact(node, "template", "reshape requires a non-empty shape list"),),
        )

    inferred_at = [index for index, item in enumerate(raw_shape) if item == INFERRED_DIM and not isinstance(item, bool)]
    if len(inferred_at) > 1:
        raise ContractError(
            ErrorCode.GRAPH_INVALID,
            f"reshape node {node.name!r} permits at most one -1 dimension, found {len(inferred_at)}",
            stage="infer",
            facts=(reshape_fact(node, "template", "at most one target dimension may be -1"),),
        )
    infer_index = inferred_at[0] if inferred_at else None

    concrete: list[int] = []
    known_product = 1
    for axis, item in enumerate(raw_shape):
        if axis == infer_index:
            # The inferred slot is solved from the element count below.
            concrete.append(0)
            continue
        extent = _resolve_fixed_dimension(item, bindings, node, axis)
        if extent < 0:
            raise ContractError(
                ErrorCode.SHAPE_CONTRADICTION,
                f"reshape node {node.name!r} target axis {axis} materialized to negative extent {extent}",
                stage="bind",
                facts=(reshape_fact(node, "dimension", f"target axis {axis} has negative extent {extent}"),),
            )
        concrete.append(extent)
        known_product *= extent

    source_count = element_count(tuple(int(dim) for dim in source_shape))
    element_fact = reshape_fact(
        node,
        "elements",
        f"reshape must preserve the element count of {node.inputs[0]!r}",
    )

    if infer_index is not None:
        if known_product == 0:
            raise ContractError(
                ErrorCode.SHAPE_CONTRADICTION,
                f"reshape node {node.name!r} target {_template_text(raw_shape)} cannot infer axis "
                f"{infer_index}: the other target dimensions multiply to 0 while the source has "
                f"{source_count} elements, so the -1 extent is not uniquely determined",
                stage="bind",
                facts=(
                    element_fact,
                    reshape_fact(
                        node,
                        "divisibility",
                        "a zero known product makes the inferred -1 dimension non-unique",
                    ),
                ),
                details={
                    "node": node.name,
                    "axis": infer_index,
                    "source_elements": source_count,
                    "known_product": known_product,
                    "template": list(raw_shape),
                },
            )
        remainder = source_count % known_product
        if remainder != 0:
            raise ContractError(
                ErrorCode.SHAPE_CONTRADICTION,
                f"reshape node {node.name!r} target {_template_text(raw_shape)} cannot preserve the "
                f"element count: source {node.inputs[0]!r} has {source_count} elements but the fixed "
                f"target dimensions multiply to {known_product} and {source_count} % {known_product} "
                f"= {remainder}; the -1 dimension at axis {infer_index} would not be an integer",
                stage="bind",
                facts=(
                    element_fact,
                    reshape_fact(
                        node,
                        "divisibility",
                        f"{source_count} elements is not divisible by fixed target product {known_product}",
                    ),
                ),
                details={
                    "node": node.name,
                    "axis": infer_index,
                    "source_elements": source_count,
                    "known_product": known_product,
                    "remainder": remainder,
                    "template": list(raw_shape),
                },
            )
        inferred = source_count // known_product
        concrete[infer_index] = inferred
        if inferred < 0:  # pragma: no cover - guarded by non-negative inputs
            raise ContractError(
                ErrorCode.SHAPE_CONTRADICTION,
                f"reshape node {node.name!r} inferred negative dimension {inferred}",
                stage="bind",
                facts=(reshape_fact(node, "divisibility", "inferred dimension is negative"),),
            )
    else:
        target_product = 1
        for extent in concrete:
            target_product *= extent
        if target_product != source_count:
            raise ContractError(
                ErrorCode.SHAPE_CONTRADICTION,
                f"reshape node {node.name!r} target {tuple(concrete)} has {target_product} elements "
                f"but source {node.inputs[0]!r} has {source_count}; the request binding conflicts with "
                "the reshape element-count contract",
                stage="bind",
                facts=(
                    element_fact,
                    reshape_fact(
                        node,
                        "conflict",
                        f"target product {target_product} != source element count {source_count}",
                    ),
                ),
                details={
                    "node": node.name,
                    "source_elements": source_count,
                    "target_elements": target_product,
                    "template": list(raw_shape),
                },
            )

    return tuple(concrete)


def materialize_reshape_nodes(
    model: Model,
    inference: InferenceResult,
    request_inputs: Mapping[str, Tensor],
    bindings: Mapping[str, int],
) -> dict[str, tuple[int, ...]]:
    """Materialize every reshape output for one request, in graph order.

    Returns a mapping from reshape output tensor name to its authoritative
    concrete shape.  Source shapes are taken from the actual request tensors
    for model inputs and from already-materialized reshape outputs / symbolic
    evaluation for intermediate producers.
    """

    concrete: dict[str, tuple[int, ...]] = {
        name: tuple(tensor.shape) for name, tensor in request_inputs.items()
    }
    materialized: dict[str, tuple[int, ...]] = {}
    for node in model.nodes:
        if node.op != "reshape":
            continue
        source_name = node.inputs[0]
        source_shape = concrete.get(source_name)
        if source_shape is None:
            source_shape = inference.concrete_shape(source_name, bindings)
        target = materialize_reshape_target(
            node,
            node.attrs.get("shape"),
            source_shape,
            bindings,
        )
        output_name = node.outputs[0]
        concrete[output_name] = target
        materialized[output_name] = target
    return materialized
