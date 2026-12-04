"""A small, provenance-preserving symbolic constraint solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import SourceRef
from .expr import DimExpr, as_expr


@dataclass(frozen=True, slots=True)
class Equality:
    left: DimExpr
    right: DimExpr
    fact: Fact


@dataclass(frozen=True, slots=True)
class Range:
    expression: DimExpr
    lower: int
    upper: int | None
    fact: Fact


@dataclass(frozen=True, slots=True)
class TraceLink:
    """One coordinate in a backward shape-propagation chain.

    The link says that ``axis`` of tensor ``tensor`` participates in the
    condition; ``rule``/``node`` describe the operator that produced it from
    the next link(s) upstream.  Links are ordered breadth-first from the
    broadcast operand back toward graph inputs and are fully deterministic.
    """

    tensor: str
    axis: int
    rule: str
    node: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"tensor": self.tensor, "axis": self.axis, "rule": self.rule, "node": self.node}


@dataclass(frozen=True, slots=True)
class BroadcastSide:
    """One operand of a per-axis broadcast condition.

    ``axis`` is the axis index inside the named tensor's own shape; it is
    ``None`` when right-alignment fills a leading implicit ``1`` (a legal
    expansion that can never itself be the failing side of a mismatch).
    """

    tensor: str
    axis: int | None
    expression: str
    producer: str | None = None
    trace: tuple[TraceLink, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor": self.tensor,
            "axis": self.axis,
            "expression": self.expression,
            "producer": self.producer,
            "trace": [link.to_dict() for link in self.trace],
        }


@dataclass(frozen=True, slots=True)
class BroadcastProvenance:
    """Structured identity of one per-axis broadcast condition.

    ``axis`` is the right-aligned (output) axis coordinate used while
    compiling the condition — the same coordinate that names the stable fact
    id ``node:<node>:broadcast:<axis>``.  ``left``/``right`` name the two
    graph tensors and their own axes, including propagation chains.
    """

    node: str
    op: str
    axis: int
    left: BroadcastSide
    right: BroadcastSide
    source: SourceRef | None = None

    @property
    def fact_suffix(self) -> str:
        return f"broadcast:{self.axis}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "op": self.op,
            "axis": self.axis,
            "source": None if self.source is None else self.source.render(),
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class Broadcast:
    left: DimExpr
    right: DimExpr
    fact: Fact
    origin: BroadcastProvenance | None = None

    @property
    def provenance(self) -> BroadcastProvenance | None:
        """Alias for :attr:`origin` (the structured node/axis/source record)."""

        return self.origin

    @property
    def location(self) -> BroadcastProvenance | None:
        """Alias for :attr:`origin` used by location-oriented callers."""

        return self.origin


@dataclass(frozen=True, slots=True)
class BroadcastViolation:
    """One broadcast condition whose evaluated extents cannot broadcast."""

    fact_id: str
    left: DimExpr
    right: DimExpr
    left_value: int
    right_value: int
    fact: Fact
    origin: BroadcastProvenance | None = None
    causes: tuple[Fact, ...] = ()

    @property
    def node(self) -> str | None:
        return self.origin.node if self.origin is not None else None

    @property
    def axis(self) -> int | None:
        return self.origin.axis if self.origin is not None else None

    @property
    def provenance(self) -> BroadcastProvenance | None:
        return self.origin

    def to_dict(self) -> dict[str, Any]:
        provenance = self.origin.to_dict() if self.origin is not None else None
        left_side = self.origin.left if self.origin is not None else None
        right_side = self.origin.right if self.origin is not None else None
        return {
            "fact_id": self.fact_id,
            "node": self.node,
            "op": self.origin.op if self.origin is not None else None,
            "axis": self.axis,
            "left_value": self.left_value,
            "right_value": self.right_value,
            "left_expression": str(self.left),
            "right_expression": str(self.right),
            "left_tensor": left_side.tensor if left_side is not None else None,
            "left_axis": left_side.axis if left_side is not None else None,
            "right_tensor": right_side.tensor if right_side is not None else None,
            "right_axis": right_side.axis if right_side is not None else None,
            "left": {
                "expression": str(self.left),
                "value": self.left_value,
                **(_side_dict(self.origin.left) if self.origin is not None else {}),
            },
            "right": {
                "expression": str(self.right),
                "value": self.right_value,
                **(_side_dict(self.origin.right) if self.origin is not None else {}),
            },
            "causes": [fact.fact_id for fact in self.causes],
            "provenance": provenance,
        }


def _side_dict(side: BroadcastSide) -> dict[str, Any]:
    return {
        "tensor": side.tensor,
        "tensor_axis": side.axis,
        "producer": side.producer,
        "trace": [link.to_dict() for link in side.trace],
    }


@dataclass(frozen=True, slots=True)
class SolveResult:
    bindings: Mapping[str, int]
    unresolved: frozenset[str]
    facts: tuple[Fact, ...]


@dataclass
class ConstraintSystem:
    equalities: list[Equality] = field(default_factory=list)
    ranges: list[Range] = field(default_factory=list)
    broadcasts: list[Broadcast] = field(default_factory=list)

    def clone(self) -> "ConstraintSystem":
        return ConstraintSystem(list(self.equalities), list(self.ranges), list(self.broadcasts))

    def add_equality(self, left: object, right: object, fact: Fact) -> None:
        self.equalities.append(Equality(as_expr(left), as_expr(right), fact))

    def add_range(
        self,
        expression: object,
        lower: int,
        upper: int | None,
        fact: Fact,
    ) -> None:
        if lower < 0 or (upper is not None and upper < lower):
            raise ValueError("invalid dimension range")
        self.ranges.append(Range(as_expr(expression), lower, upper, fact))

    def add_broadcast(
        self,
        left: object,
        right: object,
        fact: Fact,
        origin: BroadcastProvenance | None = None,
        *,
        provenance: BroadcastProvenance | None = None,
    ) -> None:
        record = origin if origin is not None else provenance
        self.broadcasts.append(Broadcast(as_expr(left), as_expr(right), fact, record))

    def all_symbols(self) -> frozenset[str]:
        result: set[str] = set()
        for item in self.equalities:
            result.update(item.left.symbols())
            result.update(item.right.symbols())
        for item in self.ranges:
            result.update(item.expression.symbols())
        for item in self.broadcasts:
            result.update(item.left.symbols())
            result.update(item.right.symbols())
        return frozenset(result)

    def solve(self, initial: Mapping[str, int] | None = None) -> SolveResult:
        bindings = {str(key): int(value) for key, value in (initial or {}).items()}
        reasons: dict[str, list[Fact]] = {key: [] for key in bindings}
        for key, value in bindings.items():
            if value < 0:
                raise self._contradiction(
                    f"symbol {key} has negative value {value}",
                    [Fact(f"binding:{key}", f"request binds {key}={value}", owner="request")],
                )

        changed = True
        rounds = 0
        max_rounds = max(4, len(self.equalities) * 2 + len(bindings) + 1)
        while changed and rounds < max_rounds:
            changed = False
            rounds += 1
            for equality in self.equalities:
                left = equality.left.evaluate(bindings)
                right = equality.right.evaluate(bindings)
                if left is not None and right is not None:
                    if left != right:
                        raise self._contradiction(
                            f"equality {equality.left} = {equality.right} evaluates to {left} != {right}",
                            self._causes(equality, reasons),
                        )
                    continue
                candidate = self._single_unknown(equality.left, right, bindings)
                if candidate is None:
                    candidate = self._single_unknown(equality.right, left, bindings)
                if candidate is not None:
                    symbol, value = candidate
                    if symbol in bindings and bindings[symbol] != value:
                        raise self._contradiction(
                            f"symbol {symbol} requires both {bindings[symbol]} and {value}",
                            self._causes(equality, reasons),
                        )
                    if symbol not in bindings:
                        bindings[symbol] = value
                        reasons[symbol] = [equality.fact]
                        changed = True

        for item in self.ranges:
            value = item.expression.evaluate(bindings)
            if value is None:
                continue
            if value < item.lower or (item.upper is not None and value > item.upper):
                limit = f"[{item.lower}, {item.upper if item.upper is not None else 'inf'}]"
                raise self._contradiction(
                    f"{item.expression}={value} falls outside {limit}",
                    [item.fact, *self._reasons_for(item.expression, reasons)],
                )

        violations = self.collect_broadcast_violations(bindings, reasons)
        if violations:
            raise self._broadcast_contradiction(violations)

        unresolved = self.all_symbols() - bindings.keys()
        facts: list[Fact] = []
        for items in reasons.values():
            facts.extend(items)
        return SolveResult(dict(sorted(bindings.items())), frozenset(unresolved), tuple(_unique(facts)))

    def validate_complete(self, bindings: Mapping[str, int]) -> SolveResult:
        result = self.solve(bindings)
        if result.unresolved:
            names = ", ".join(sorted(result.unresolved))
            raise ContractError(
                ErrorCode.SHAPE_UNRESOLVED,
                f"shape symbols remain unresolved: {names}",
                stage="bind",
                details={"symbols": sorted(result.unresolved)},
            )
        return result

    @staticmethod
    def _single_unknown(
        expression: DimExpr,
        known_value: int | None,
        bindings: Mapping[str, int],
    ) -> tuple[str, int] | None:
        if known_value is None:
            return None
        missing = expression.symbols() - bindings.keys()
        if len(missing) != 1:
            return None
        symbol = next(iter(missing))
        if expression.op == "symbol":
            return symbol, known_value
        if expression.op == "product":
            known_factor = 1
            occurrences = 0
            for part in expression.args:
                if symbol in part.symbols():
                    occurrences += 1
                else:
                    value = part.evaluate(bindings)
                    if value is None:
                        return None
                    known_factor *= value
            if occurrences == 1 and known_factor != 0 and known_value % known_factor == 0:
                return symbol, known_value // known_factor
        if expression.op == "sum":
            known_sum = 0
            occurrences = 0
            for part in expression.args:
                if symbol in part.symbols():
                    occurrences += 1
                else:
                    value = part.evaluate(bindings)
                    if value is None:
                        return None
                    known_sum += value
            if occurrences == 1 and known_value >= known_sum:
                return symbol, known_value - known_sum
        return None

    @staticmethod
    def _reasons_for(expression: DimExpr, reasons: Mapping[str, list[Fact]]) -> list[Fact]:
        result: list[Fact] = []
        for symbol in expression.symbols():
            result.extend(reasons.get(symbol, []))
        return result

    def _causes(self, equality: Equality, reasons: Mapping[str, list[Fact]]) -> list[Fact]:
        return [
            equality.fact,
            *self._reasons_for(equality.left, reasons),
            *self._reasons_for(equality.right, reasons),
        ]

    def collect_broadcast_violations(
        self,
        bindings: Mapping[str, int],
        reasons: Mapping[str, list[Fact]] | None = None,
    ) -> tuple[BroadcastViolation, ...]:
        """Evaluate every broadcast condition and return all real failures.

        Only axes whose concrete extents are neither equal nor a legal unit
        (plus the zero rules) are returned.  Legal ``1`` expansions and
        equal dimensions are therefore never listed as causes.  The result
        is ordered by stable fact id so diagnostics do not depend on
        propagation or scheduling order.
        """

        reason_map = reasons or {}
        violations: list[BroadcastViolation] = []
        for item in self.broadcasts:
            left = item.left.evaluate(bindings)
            right = item.right.evaluate(bindings)
            if left is None or right is None:
                continue
            if _broadcastable(left, right):
                continue
            causes = tuple(
                _unique(
                    [
                        item.fact,
                        *self._reasons_for(item.left, reason_map),
                        *self._reasons_for(item.right, reason_map),
                    ]
                )
            )
            violations.append(
                BroadcastViolation(
                    fact_id=item.fact.fact_id,
                    left=item.left,
                    right=item.right,
                    left_value=int(left),
                    right_value=int(right),
                    fact=item.fact,
                    origin=item.origin,
                    causes=causes,
                )
            )
        return tuple(sorted(violations, key=lambda violation: violation.fact_id))

    @staticmethod
    def _broadcast_contradiction(violations: tuple[BroadcastViolation, ...]) -> ContractError:
        # The minimal explaining set is one fact per genuinely failed axis
        # plus only the binding facts that determine those axes.  Legal axes
        # never contribute a fact here; dedupe and stable-sort so repeated
        # requests and concurrent workers emit identical envelopes.
        facts = tuple(
            _unique(fact for violation in violations for fact in violation.causes)
        )
        conditions = [violation.to_dict() for violation in violations]
        conflict: dict[str, Any] = {
            "kind": "broadcast",
            "count": len(violations),
            "conditions": conditions,
            "fact_ids": [fact.fact_id for fact in facts],
        }
        details = {
            "conflict_kind": "broadcast",
            "broadcast_conflicts": conditions,
            "conflicts": conditions,
            "conflict_count": len(violations),
            "minimal_fact_ids": [fact.fact_id for fact in facts],
        }
        error = ContractError(
            ErrorCode.SHAPE_CONTRADICTION,
            format_broadcast_message(violations),
            stage="bind",
            facts=facts,
            details=details,
            conflict=conflict,
        )
        # Retain the typed violation objects for in-process reduction helpers;
        # the envelope-facing payload lives in details/conflict above.
        error.broadcast_violations = tuple(violations)  # type: ignore[attr-defined]
        return error

    @staticmethod
    def _contradiction(message: str, facts: Iterable[Fact]) -> ContractError:
        return ContractError(
            ErrorCode.SHAPE_CONTRADICTION,
            message,
            stage="bind",
            facts=_unique(facts),
        )


def _broadcastable(left: int, right: int) -> bool:
    if left == right:
        return True
    if left == 1 or right == 1:
        return True
    # A zero extent broadcasts only with zero or one.  This matches the array
    # executor and prevents the common max(0, n) inference error.
    if left == 0:
        return right in {0, 1}
    if right == 0:
        return left in {0, 1}
    return False


def format_broadcast_message(violations: Iterable[BroadcastViolation]) -> str:
    """Render the stable top-level message for one or more broadcast failures.

    Every condition names its operator, aligned axis and both source tensor
    axes alongside the concrete extents, so the message never reduces to two
    anonymous integers.  Conditions are already stably ordered by fact id.
    """

    items = tuple(violations)
    summaries = [_broadcast_summary(item) for item in items]
    if len(summaries) == 1:
        return summaries[0]
    return f"{len(summaries)} broadcast conditions failed: " + "; ".join(summaries)


def _broadcast_summary(violation: BroadcastViolation) -> str:
    origin = violation.origin
    if origin is None:
        return (
            f"dimensions {violation.left_value} and {violation.right_value} "
            "cannot broadcast"
        )
    left = origin.left
    right = origin.right
    left_source = _side_location(left, violation.left_value)
    right_source = _side_location(right, violation.right_value)
    location = (
        f"node {origin.node!r} ({origin.op}) axis {origin.axis}: "
        f"{left_source} vs {right_source}"
    )
    return f"{location}: extents {violation.left_value} and {violation.right_value} cannot broadcast"


def _side_location(side: BroadcastSide, value: int) -> str:
    axis = "?" if side.axis is None else str(side.axis)
    location = f"{side.tensor}[axis {axis}]"
    if side.expression and side.expression != str(value):
        location += f" (expression {side.expression}={value})"
    else:
        location += f" extent {value}"
    chain = _trace_summary(side.trace)
    if chain:
        location += f" [traced {chain}]"
    return location


def _trace_summary(trace: tuple[TraceLink, ...]) -> str:
    # Only show propagation hops beyond the immediate operand coordinate.
    hops = [link for link in trace if link.rule != "broadcast"]
    if not hops:
        return ""
    parts: list[str] = []
    for link in hops:
        via = f" via {link.node}.{link.rule}" if link.node else f" via {link.rule}"
        parts.append(f"{link.tensor}[axis {link.axis}]{via}")
    return " <- ".join(parts)


def _unique(facts: Iterable[Fact]) -> tuple[Fact, ...]:
    by_id: dict[str, Fact] = {}
    for fact in facts:
        by_id.setdefault(fact.fact_id, fact)
    return tuple(by_id[key] for key in sorted(by_id))

