"""Declarative cross-input relation protocol compiled into constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..diagnostics.errors import Fact
from ..graph.model import SourceRef
from .expr import DimExpr, parse_dim
from .system import ConstraintSystem


@dataclass(frozen=True, slots=True)
class Relation:
    relation_id: str
    kind: str
    left: DimExpr
    right: DimExpr | None
    lower: int | None
    upper: int | None
    source: SourceRef | None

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
            return f"{self.lower} <= {self.left} <= {self.upper if self.upper is not None else 'inf'}"
        token = "=" if self.kind == "equal" else "broadcasts with"
        return f"{self.left} {token} {self.right}"


def parse_relations(
    payload: Iterable[Mapping[str, Any]],
    *,
    document: str = "<memory>",
    path: str = "$.relations",
) -> tuple[Relation, ...]:
    result = []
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
        if "left" not in raw:
            raise ValueError(f"{item_path} requires left")
        left = parse_dim(raw["left"])
        right = None if "right" not in raw else parse_dim(raw["right"])
        lower = None if "lower" not in raw else int(raw["lower"])
        upper = None if "upper" not in raw else int(raw["upper"])
        if kind in {"equal", "broadcast"} and right is None:
            raise ValueError(f"{item_path} {kind} requires right")
        if kind == "range" and lower is None:
            raise ValueError(f"{item_path} range requires lower")
        result.append(Relation(relation_id, kind, left, right, lower, upper, SourceRef(document, item_path)))
    return tuple(result)


def compile_relations(system: ConstraintSystem, relations: Iterable[Relation]) -> None:
    for relation in relations:
        relation.compile(system)

