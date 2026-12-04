"""A small, provenance-preserving symbolic constraint solver."""

from __future__ import annotations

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

    def scoped(self, node_owners: Iterable[str]) -> "ConstraintSystem":
        """Clone restricted to constraints owned by the given nodes.

        Ranges are kept whole: they carry input upper-bound contracts that
        apply to every request.  Equalities and broadcasts are contributed
        by inference nodes, so only entries owned by ``node_owners``
        survive; ownerless facts are kept because they cannot be attributed
        to a pruned node.
        """

        owners = frozenset(node_owners)
        return ConstraintSystem(
            [item for item in self.equalities if item.fact.owner is None or item.fact.owner in owners],
            list(self.ranges),
            [item for item in self.broadcasts if item.fact.owner is None or item.fact.owner in owners],
        )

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

        for item in self.broadcasts:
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


def _unique(facts: Iterable[Fact]) -> tuple[Fact, ...]:
    by_id: dict[str, Fact] = {}
    for fact in facts:
        by_id.setdefault(fact.fact_id, fact)
    return tuple(by_id[key] for key in sorted(by_id))

