"""Declarative cross-input relation protocol compiled into constraints.

Relations are authored against *named inputs and axes* -- e.g. ``image[0]``
and ``mask[0]`` -- so that two inputs with coincidentally equal symbol names do
not silently align.  Each declaration carries the source location it was
imported from, which is attached to every fact it compiles to.  When a request
binding later contradicts a relation, the solver can therefore report both the
offending relation and the concrete input extents that conflict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..diagnostics.errors import Fact
from ..graph.model import AxisRef, DeclaredRelation, SourceRef
from .expr import DimExpr, parse_dim
from .system import ConstraintSystem

# A resolved dimension is either a symbolic expression or an integer constant.
Operand = DimExpr | int


@dataclass(frozen=True, slots=True)
class Relation:
    """An imported relation after axis selectors were resolved to shapes."""

    relation_id: str
    kind: str
    left: Operand
    right: Operand | None
    lower: Operand | None
    upper: Operand | None
    source: SourceRef | None
    # Rendering of the author's original declaration, e.g. ``image[0] = mask[0]``.
    declaration: str = ""
    # Axis selectors named in the declaration, kept for conflict diagnostics.
    selectors: tuple[AxisRef, ...] = ()

    def compile(self, system: ConstraintSystem) -> None:
        fact = Fact(
            f"relation:{self.relation_id}",
            self.describe(),
            source=self.source,
            owner=self.relation_id,
        )
        if self.kind == "equal":
            if self.right is None:
                raise ValueError("equal relation needs a right expression")
            system.add_equality(self.left, self.right, fact)
        elif self.kind == "multiple":
            if self.right is None:
                raise ValueError("multiple relation needs a right expression")
            system.add_multiple(self.left, self.right, fact)
        elif self.kind == "broadcast":
            if self.right is None:
                raise ValueError("broadcast relation needs a right expression")
            system.add_broadcast(self.left, self.right, fact)
        elif self.kind == "range":
            if self.lower is None:
                raise ValueError("range relation needs a lower bound")
            system.add_range(self.left, self.lower, self.upper, fact)
        else:
            raise ValueError(f"unknown relation kind {self.kind!r}")

    def describe(self) -> str:
        if self.kind == "range":
            upper = "inf" if self.upper is None else _render(self.upper)
            return f"{self.lower} <= {self.left} <= {upper}"
        token = {"equal": "=", "multiple": "is a multiple of", "broadcast": "broadcasts with"}[self.kind]
        return f"{self.left} {token} {self.right}"


def parse_relations(
    payload: Iterable[Mapping[str, Any]],
    *,
    document: str = "<memory>",
    path: str = "$.relations",
) -> tuple[DeclaredRelation, ...]:
    """Parse raw relation declarations straight into the graph protocol."""

    result: list[DeclaredRelation] = []
    ids: set[str] = set()
    for index, raw in enumerate(payload):
        item_path = f"{path}[{index}]"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{item_path} must be an object")
        relation_id = str(raw.get("id") or f"relation-{index}")
        if relation_id in ids:
            raise ValueError(f"duplicate relation id {relation_id!r}")
        ids.add(relation_id)
        kind = str(raw.get("kind", "equal"))
        if kind not in DeclaredRelation.KINDS:
            raise ValueError(f"{item_path} has unknown kind {kind!r}")
        if "left" not in raw:
            raise ValueError(f"{item_path} requires left")
        result.append(
            DeclaredRelation(
                relation_id,
                kind,
                parse_operand(raw["left"], item_path, "left"),
                None if "right" not in raw else parse_operand(raw["right"], item_path, "right"),
                None if "lower" not in raw else parse_operand(raw["lower"], item_path, "lower"),
                None if "upper" not in raw else parse_operand(raw["upper"], item_path, "upper"),
                SourceRef(document, item_path),
            )
        )
    return tuple(result)


def parse_operand(raw: Any, path: str, field: str) -> object:
    """Parse one relation operand, accepting an explicit ``input/axis`` selector."""

    if isinstance(raw, Mapping) and "input" in raw:
        extra = set(raw) - {"input", "axis"}
        if extra:
            raise ValueError(f"{path}.{field} has unknown selector fields {sorted(extra)}")
        if "axis" not in raw:
            raise ValueError(f"{path}.{field} selector requires axis")
        axis = raw["axis"]
        if not isinstance(axis, int):
            raise ValueError(f"{path}.{field} axis must be an integer")
        return AxisRef(str(raw["input"]), axis)
    if isinstance(raw, (str, int)):
        return parse_dim(raw)
    if isinstance(raw, Mapping) and ("mul" in raw or "add" in raw):
        return parse_dim(raw)
    raise ValueError(f"{path}.{field} must be an input/axis selector or dimension expression")


def resolve_relation(declared: DeclaredRelation, shapes: Mapping[str, object]) -> Relation:
    """Resolve selectors against imported input shapes.

    ``shapes`` maps input names to their symbolic shapes (tuples of DimExpr).
    An axis selector must index an existing input axis; resolving here keeps
    the error attached to the declaration's source location.
    """

    def resolve(operand: object, field: str) -> Operand | None:
        if operand is None:
            return None
        if isinstance(operand, AxisRef):
            shape = shapes.get(operand.tensor)
            if shape is None:
                raise ValueError(
                    f"relation {declared.relation_id!r} {field} references unknown input {operand.tensor!r}"
                )
            if operand.axis >= len(shape):
                raise ValueError(
                    f"relation {declared.relation_id!r} {field} axis {operand.axis} "
                    f"is outside input {operand.tensor!r} rank {len(shape)}"
                )
            return shape[operand.axis]
        return parse_dim(operand)

    left = resolve(declared.left, "left")
    right = resolve(declared.right, "right")
    lower = resolve(declared.lower, "lower")
    upper = resolve(declared.upper, "upper")
    if left is None:
        raise ValueError(f"relation {declared.relation_id!r} is missing a left expression")
    if declared.kind in {"equal", "multiple", "broadcast"} and right is None:
        raise ValueError(f"relation {declared.relation_id!r} {declared.kind} requires right")
    if declared.kind == "range" and lower is None:
        raise ValueError(f"relation {declared.relation_id!r} range requires lower")
    return Relation(
        declared.relation_id,
        declared.kind,
        left,
        right,
        lower,
        upper,
        declared.source,
        _render_declaration(declared),
        _selectors(declared),
    )


def _selectors(relation: DeclaredRelation) -> tuple[AxisRef, ...]:
    result: list[AxisRef] = []
    for operand in (relation.left, relation.right, relation.lower, relation.upper):
        if isinstance(operand, AxisRef):
            result.append(operand)
    return tuple(result)


def compile_relations(
    system: ConstraintSystem,
    relations: Iterable[Relation | DeclaredRelation],
    *,
    shapes: Mapping[str, object] | None = None,
) -> tuple[Relation, ...]:
    """Compile relations into ``system``.

    Accepts already-resolved :class:`Relation` objects or raw
    :class:`DeclaredRelation` declarations.  Raw declarations that name axis
    selectors need ``shapes`` (input name to symbolic shape) to resolve them.
    """

    resolved: list[Relation] = []
    for relation in relations:
        if isinstance(relation, DeclaredRelation):
            relation = resolve_relation(relation, shapes or {})
        relation.compile(system)
        resolved.append(relation)
    return tuple(resolved)


def _render(operand: object) -> str:
    return str(operand)


def _render_declaration(relation: DeclaredRelation) -> str:
    left = _render_declared(relation.left)
    if relation.kind == "range":
        upper = "inf" if relation.upper is None else _render_declared(relation.upper)
        return f"{_render_declared(relation.lower)} <= {left} <= {upper}"
    token = {"equal": "=", "multiple": "is a multiple of", "broadcast": "broadcasts with"}[relation.kind]
    return f"{left} {token} {_render_declared(relation.right)}"


def _render_declared(operand: object) -> str:
    if isinstance(operand, AxisRef):
        return operand.render()
    return str(operand)
