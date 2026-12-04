"""A small, provenance-preserving symbolic constraint solver."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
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
class Broadcast:
    left: DimExpr
    right: DimExpr
    fact: Fact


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

    def add_broadcast(self, left: object, right: object, fact: Fact) -> None:
        self.broadcasts.append(Broadcast(as_expr(left), as_expr(right), fact))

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

        # Incremental propagation.  A worklist holds equalities that may now
        # derive a new binding; an equality is queued only when one of the
        # symbols it mentions becomes known.  Each equality is therefore
        # revisited once per newly bound symbol it touches, so a linear chain of
        # ``n`` equalities over ``n`` symbols needs ``O(n)`` visits instead of the
        # former full O(n^2) fixed-point sweep.
        #
        # Equalities are ordered by their canonical textual form, not by the
        # order facts were appended.  Propagation therefore visits them in the
        # same order for every equivalent system, which keeps the derived
        # bindings and the reported conflict stable when an author reorders
        # facts.
        ordered = self._canonical_equalities()
        watchers = self._symbol_watchers(ordered)

        pending: list[int] = list(range(len(ordered)))
        heapq.heapify(pending)
        queued: set[int] = set(pending)

        def wake(position: int) -> None:
            if position not in queued:
                queued.add(position)
                heapq.heappush(pending, position)

        for symbol in bindings:
            for position in watchers.get(symbol, ()):  # pragma: no branch - loop over tuple
                wake(position)

        while pending:
            position = heapq.heappop(pending)
            queued.discard(position)
            equality = ordered[position]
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
                    for other in watchers.get(symbol, ()):  # pragma: no branch - loop over tuple
                        wake(other)

        for item in self._canonical_ranges():
            value = item.expression.evaluate(bindings)
            if value is None:
                continue
            if value < item.lower or (item.upper is not None and value > item.upper):
                limit = f"[{item.lower}, {item.upper if item.upper is not None else 'inf'}]"
                raise self._contradiction(
                    f"{item.expression}={value} falls outside {limit}",
                    [item.fact, *self._reasons_for(item.expression, reasons)],
                )

        for item in self._canonical_broadcasts():
            left = item.left.evaluate(bindings)
            right = item.right.evaluate(bindings)
            if left is None or right is None:
                continue
            if not _broadcastable(left, right):
                raise self._contradiction(
                    f"dimensions {left} and {right} cannot broadcast",
                    [item.fact, *self._reasons_for(item.left, reasons), *self._reasons_for(item.right, reasons)],
                )

        unresolved = self.all_symbols() - bindings.keys()
        facts: list[Fact] = []
        for items in reasons.values():
            facts.extend(items)
        return SolveResult(dict(sorted(bindings.items())), frozenset(unresolved), tuple(_unique(facts)))

    def _canonical_equalities(self) -> list[Equality]:
        """Return equalities in a fact-order-independent canonical order."""

        return sorted(self.equalities, key=_equality_key)

    def _canonical_ranges(self) -> list[Range]:
        return sorted(self.ranges, key=_range_key)

    def _canonical_broadcasts(self) -> list[Broadcast]:
        return sorted(self.broadcasts, key=_broadcast_key)

    def _symbol_watchers(self, ordered: Iterable[Equality]) -> dict[str, tuple[int, ...]]:
        """Map each symbol to the positions of equalities that mention it.

        Positions index ``ordered`` (the canonical order used by :meth:`solve`),
        so waking a watcher never depends on insertion order.
        """

        watchers: dict[str, list[int]] = {}
        for position, equality in enumerate(ordered):
            for symbol in equality.left.symbols() | equality.right.symbols():
                watchers.setdefault(symbol, []).append(position)
        return {symbol: tuple(positions) for symbol, positions in watchers.items()}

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
        missing = [name for name in expression.symbols() if name not in bindings]
        if len(missing) != 1:
            return None
        symbol = missing[0]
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


def _equality_key(item: Equality) -> tuple[str, str, str]:
    return (str(item.left), str(item.right), item.fact.fact_id)


def _range_key(item: Range) -> tuple[str, int, int, str]:
    return (str(item.expression), item.lower, item.upper if item.upper is not None else -1, item.fact.fact_id)


def _broadcast_key(item: Broadcast) -> tuple[str, str, str]:
    return (str(item.left), str(item.right), item.fact.fact_id)


def _unique(facts: Iterable[Fact]) -> tuple[Fact, ...]:
    by_id: dict[str, Fact] = {}
    for fact in facts:
        by_id.setdefault(fact.fact_id, fact)
    return tuple(by_id[key] for key in sorted(by_id))

