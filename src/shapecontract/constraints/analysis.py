"""Constraint introspection and deletion-based contradiction reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from .system import (
    Broadcast,
    BroadcastViolation,
    ConstraintSystem,
    Equality,
    Range,
    SolveResult,
    format_broadcast_message,
)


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


@dataclass(frozen=True, slots=True)
class BroadcastConflictReport:
    """Stable, minimal set of broadcast conditions that fail under bindings.

    Unlike :func:`reduced_conflict`, which returns one inclusion-minimal
    unsatisfiable core (and therefore collapses independent axis failures),
    this report keeps every distinct failed per-axis condition while dropping
    legal ``1``/equal axes and deduplicating causal facts.  It is the
    structured payload attached to broadcast ``SC2001`` bind errors.
    """

    violations: tuple[BroadcastViolation, ...]
    facts: tuple[Fact, ...]
    message: str

    @property
    def fact_ids(self) -> tuple[str, ...]:
        return tuple(fact.fact_id for fact in self.facts)

    @property
    def condition_ids(self) -> tuple[str, ...]:
        return tuple(violation.fact_id for violation in self.violations)

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "broadcast",
            "count": len(self.violations),
            "conditions": [violation.to_dict() for violation in self.violations],
            "fact_ids": [fact.fact_id for fact in self.facts],
            "message": self.message,
        }


def broadcast_conflicts(
    system: ConstraintSystem,
    bindings: Mapping[str, int],
) -> BroadcastConflictReport:
    """Collect all broadcast violations for fully concrete ``bindings``.

    The bindings must evaluate every broadcast operand; unresolved
    expressions are skipped (they are not failures yet).  Ordering and
    deduplication are deterministic.
    """

    violations = system.collect_broadcast_violations(dict(bindings))
    facts = tuple(
        _unique_facts(fact for violation in violations for fact in violation.causes)
    )
    return BroadcastConflictReport(
        violations=violations,
        facts=facts,
        message=format_broadcast_message(violations),
    )


def broadcast_conflict_core(
    system: ConstraintSystem,
    initial: Mapping[str, int] | None = None,
) -> BroadcastConflictReport | None:
    """Run ``system.solve`` and return its broadcast conflict report.

    Returns ``None`` when the system solves.  Equality/range contradictions
    are re-raised unchanged because this helper specializes in broadcast
    provenance.  The live violation objects are attached to the raised
    broadcast error by the solver.
    """

    try:
        system.solve(initial)
    except ContractError as error:
        if error.code is not ErrorCode.SHAPE_CONTRADICTION or error.details.get(
            "conflict_kind"
        ) != "broadcast":
            raise
        violations = tuple(getattr(error, "broadcast_violations", ()))
        return BroadcastConflictReport(
            violations=violations,
            facts=tuple(error.facts),
            message=error.message,
        )
    return None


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
        broadcasts=[
            Broadcast(item.left, item.right, item.fact, item.origin)
            for item in system.broadcasts
            if item.fact.fact_id in selected
        ],
    )


def _unique_facts(facts: Iterable[Fact]) -> tuple[Fact, ...]:
    by_id: dict[str, Fact] = {}
    for fact in facts:
        by_id.setdefault(fact.fact_id, fact)
    return tuple(by_id[key] for key in sorted(by_id))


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


def _facts_by_id(system: ConstraintSystem) -> dict[str, Fact]:
    result: dict[str, Fact] = {}
    for record in describe(system):
        result.setdefault(record.fact.fact_id, record.fact)
    return result

