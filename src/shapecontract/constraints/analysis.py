"""Constraint introspection and single-pass contradiction analysis.

Conflict reduction used to re-solve the system repeatedly with facts deleted,
which selected reasons independently from the solver's hot path and could not
represent request bindings supplied through ``initial``.  The solver now
records every derivation in its :mod:`responsibility` layer, so the minimal
reason set is computed once during the failing propagation and this module is
a thin adapter over that single verdict — the two paths can no longer drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from ..diagnostics.errors import ContractError, Fact
from .responsibility import unique_facts
from .system import ConstraintSystem, SolveResult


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
    return tuple(sorted(records, key=lambda item: (item.fact.fact_id, item.kind, item.expression)))


def reduced_conflict(
    system: ConstraintSystem,
    initial: Mapping[str, int] | None = None,
) -> ConflictCore | None:
    """Return the minimal set of facts responsible for a contradiction.

    The reason set is produced by the solver's responsibility layer during the
    single propagation run: it is the support closure of the failing
    constraint, keyed and sorted by fact identity, so it does not depend on
    the order constraints were added.  Request bindings supplied through
    ``initial`` participate as ``request:binding:*`` facts and therefore appear
    in the core whenever they contribute to the conflict.

    No additional solver runs are performed — a feasible system costs exactly
    one solve, the same one a caller would have run anyway.  ``checks`` stays
    available for diagnostics and is always ``1`` when a conflict is reported.
    """

    try:
        system.solve(initial)
    except ContractError as error:
        return ConflictCore(unique_facts(error.facts), error.message, 1)
    return None


def select_facts(system: ConstraintSystem, fact_ids: Iterable[str]) -> ConstraintSystem:
    selected = frozenset(fact_ids)
    return ConstraintSystem(
        equalities=[item for item in system.equalities if item.fact.fact_id in selected],
        ranges=[item for item in system.ranges if item.fact.fact_id in selected],
        broadcasts=[item for item in system.broadcasts if item.fact.fact_id in selected],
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
        if value is None:
            continue
        if value < item.lower or (item.upper is not None and value > item.upper):
            errors.append(f"{item.fact.fact_id}: range rejects {value}")
    for item in system.broadcasts:
        left, right = item.left.evaluate(bindings), item.right.evaluate(bindings)
        if left is None or right is None:
            continue
        if not (left == right or left == 1 or right == 1 or (left == 0 and right in {0, 1}) or (right == 0 and left in {0, 1})):
            errors.append(f"{item.fact.fact_id}: {left} and {right} cannot broadcast")
    return tuple(errors)
