"""Semantic model diffs used by migration and cache review tools."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .model import Model, Node, TensorSpec


class ChangeKind(str, Enum):
    ADDED = "added"
    REMOVED = "removed"
    CONTRACT = "contract"
    OPERATOR = "operator"
    ATTRIBUTE = "attribute"
    WIRING = "wiring"
    OUTPUT = "output"


@dataclass(frozen=True, slots=True)
class ModelChange:
    kind: ChangeKind
    owner: str
    field: str
    before: Any
    after: Any
    affects_cache_identity: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "owner": self.owner,
            "field": self.field,
            "before": self.before,
            "after": self.after,
            "affects_cache_identity": self.affects_cache_identity,
        }


@dataclass(frozen=True, slots=True)
class ModelDiff:
    changes: tuple[ModelChange, ...]

    @property
    def equivalent(self) -> bool:
        return not self.changes

    @property
    def invalidates_plans(self) -> bool:
        return any(change.affects_cache_identity for change in self.changes)

    def by_owner(self) -> Mapping[str, tuple[ModelChange, ...]]:
        result: dict[str, list[ModelChange]] = {}
        for change in self.changes:
            result.setdefault(change.owner, []).append(change)
        return {owner: tuple(items) for owner, items in sorted(result.items())}


def diff_models(before: Model, after: Model) -> ModelDiff:
    changes: list[ModelChange] = []
    _diff_named(
        {item.name: item for item in before.inputs},
        {item.name: item for item in after.inputs},
        "input",
        changes,
        _diff_input,
    )
    _diff_named(
        {item.name: item for item in before.nodes},
        {item.name: item for item in after.nodes},
        "node",
        changes,
        _diff_node,
    )
    if before.outputs != after.outputs:
        changes.append(
            ModelChange(
                ChangeKind.OUTPUT,
                "model",
                "outputs",
                list(before.outputs),
                list(after.outputs),
                True,
            )
        )
    _diff_relations(before.relations, after.relations, changes)
    changes.sort(key=lambda item: (item.owner, item.kind.value, item.field))
    return ModelDiff(tuple(changes))


def _diff_relations(before, after, changes: list[ModelChange]) -> None:
    before_map = {item.relation_id: item for item in before}
    after_map = {item.relation_id: item for item in after}
    for relation_id in sorted(before_map.keys() - after_map.keys()):
        changes.append(
            ModelChange(ChangeKind.REMOVED, f"relation:{relation_id}", "self", relation_id, None, True)
        )
    for relation_id in sorted(after_map.keys() - before_map.keys()):
        changes.append(
            ModelChange(ChangeKind.ADDED, f"relation:{relation_id}", "self", None, relation_id, True)
        )
    for relation_id in sorted(before_map.keys() & after_map.keys()):
        first, second = before_map[relation_id], after_map[relation_id]
        left, right = first.to_dict(), second.to_dict()
        for field in sorted(set(left) | set(right)):
            if left.get(field) != right.get(field):
                changes.append(
                    ModelChange(
                        ChangeKind.CONTRACT,
                        f"relation:{relation_id}",
                        field,
                        left.get(field),
                        right.get(field),
                        True,
                    )
                )


def _diff_named(before, after, prefix, changes, comparer) -> None:
    for name in sorted(before.keys() - after.keys()):
        changes.append(ModelChange(ChangeKind.REMOVED, f"{prefix}:{name}", "self", name, None, True))
    for name in sorted(after.keys() - before.keys()):
        changes.append(ModelChange(ChangeKind.ADDED, f"{prefix}:{name}", "self", None, name, True))
    for name in sorted(before.keys() & after.keys()):
        comparer(before[name], after[name], changes)


def _diff_input(before: TensorSpec, after: TensorSpec, changes: list[ModelChange]) -> None:
    owner = f"input:{before.name}"
    fields = {
        "shape": ([str(item) for item in before.shape], [str(item) for item in after.shape]),
        "dtype": (before.dtype, after.dtype),
        "layout": (before.layout.value, after.layout.value),
        "upper_bounds": (dict(before.upper_bounds), dict(after.upper_bounds)),
    }
    for field, (left, right) in fields.items():
        if left != right:
            changes.append(ModelChange(ChangeKind.CONTRACT, owner, field, left, right, True))


def _diff_node(before: Node, after: Node, changes: list[ModelChange]) -> None:
    owner = f"node:{before.name}"
    if before.op != after.op:
        changes.append(ModelChange(ChangeKind.OPERATOR, owner, "op", before.op, after.op, True))
    if before.inputs != after.inputs:
        changes.append(
            ModelChange(ChangeKind.WIRING, owner, "inputs", list(before.inputs), list(after.inputs), True)
        )
    if before.outputs != after.outputs:
        changes.append(
            ModelChange(ChangeKind.WIRING, owner, "outputs", list(before.outputs), list(after.outputs), True)
        )
    before_attrs, after_attrs = dict(before.attrs), dict(after.attrs)
    for key in sorted(before_attrs.keys() | after_attrs.keys()):
        left, right = before_attrs.get(key), after_attrs.get(key)
        if left != right:
            changes.append(ModelChange(ChangeKind.ATTRIBUTE, owner, key, left, right, True))

