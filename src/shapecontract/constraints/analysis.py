"""Constraint introspection and deletion-based contradiction reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from ..diagnostics.errors import ContractError, Fact
from .system import Broadcast, ConstraintSystem, Equality, Multiple, Range, SolveResult


@dataclass(frozen=True, slots=True)
class ConstraintRecord:
    kind: str
    fact: Fact
    expression: str


@dataclass(frozen=True, slots=True)
class ConflictCore:
    facts: tuple[Fact, ...]
    message: str
    checks: int


def describe(system: ConstraintSystem) -> tuple[ConstraintRecord, ...]:
    records: list[ConstraintRecord] = []
    for item in system.equalities:
        records.append(ConstraintRecord("equality", item.fact, f"{item.left} = {item.right}"))
    for item in system.ranges:
        upper = "inf" if item.upper is None else str(item.upper)
        records.append(ConstraintRecord("range", item.fact, f"{item.lower} <= {item.expression} <= {upper}"))
    for item in system.broadcasts:
        records.append(ConstraintRecord("broadcast", item.fact, f"broadcast({item.left}, {item.right})"))
    for item in system.multiples:
        records.append(ConstraintRecord("multiple", item.fact, f"multiple({item.left}, {item.right})"))
    return tuple(sorted(records, key=lambda item: (item.fact.fact_id, item.kind, item.expression)))


def reduced_conflict(
    system: ConstraintSystem,
    initial: Mapping[str, int] | None = None,
) -> ConflictCore | None:
    """Return an inclusion-minimal set of constraint facts that still fails.

    This is intentionally deletion based rather than solver-specific.  It is
    suitable for the small product graphs and keeps diagnostics stable when
    propagation order changes.  Request bindings supplied through ``initial``
    remain fixed and are represented by the resulting error facts.
    """

    try:
        system.solve(initial)
        return None
    except ContractError as first:
        message = first.message

    fact_ids = [record.fact.fact_id for record in describe(system)]
    active = list(dict.fromkeys(fact_ids))
    checks = 1
    index = 0
    while index < len(active):
        candidate = active[:index] + active[index + 1 :]
        subset = select_facts(system, candidate)
        checks += 1
        try:
            subset.solve(initial)
        except ContractError as error:
            active = candidate
            message = error.message
            continue
        index += 1

    facts = _facts_by_id(system)
    return ConflictCore(tuple(facts[fact_id] for fact_id in active), message, checks)


def select_facts(system: ConstraintSystem, fact_ids: Iterable[str]) -> ConstraintSystem:
    selected = frozenset(fact_ids)
    return ConstraintSystem(
        equalities=[item for item in system.equalities if item.fact.fact_id in selected],
        ranges=[item for item in system.ranges if item.fact.fact_id in selected],
        broadcasts=[item for item in system.broadcasts if item.fact.fact_id in selected],
        multiples=[item for item in system.multiples if item.fact.fact_id in selected],
    )


def verify_solution(system: ConstraintSystem, result: SolveResult) -> tuple[str, ...]:
    """Independently evaluate every concrete constraint in a solve result."""

    errors: list[str] = []
    bindings = result.bindings
    for item in system.equalities:
        left, right = item.left.evaluate(bindings), item.right.evaluate(bindings)
        if left is not None and right is not None and left != right:
            errors.append(f"{item.fact.fact_id}: equality has {left} != {right}")
    for item in system.ranges:
        value = item.expression.evaluate(bindings)
        lower = item.lower.evaluate(bindings)
        upper = None if item.upper is None else item.upper.evaluate(bindings)
        if value is None or lower is None or (item.upper is not None and upper is None):
            continue
        if value < lower or (upper is not None and value > upper):
            errors.append(f"{item.fact.fact_id}: range rejects {value}")
    for item in system.broadcasts:
        left, right = item.left.evaluate(bindings), item.right.evaluate(bindings)
        if left is None or right is None:
            continue
        if not (left == right or left == 1 or right == 1 or (left == 0 and right in {0, 1}) or (right == 0 and left in {0, 1})):
            errors.append(f"{item.fact.fact_id}: {left} and {right} cannot broadcast")
    for item in system.multiples:
        left, right = item.left.evaluate(bindings), item.right.evaluate(bindings)
        if left is None or right is None:
            continue
        ok = left == 0 if right == 0 else left % right == 0
        if not ok:
            errors.append(f"{item.fact.fact_id}: {left} is not a multiple of {right}")
    return tuple(errors)


def _facts_by_id(system: ConstraintSystem) -> dict[str, Fact]:
    result: dict[str, Fact] = {}
    for record in describe(system):
        result.setdefault(record.fact.fact_id, record.fact)
    return result

