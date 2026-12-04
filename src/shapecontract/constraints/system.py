"""A small, provenance-preserving symbolic constraint solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from .expr import DimExpr, as_expr
from .responsibility import ResponsibilityLayer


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
        layer = self._new_layer(initial)
        bindings = {str(key): int(value) for key, value in (initial or {}).items()}
        for key, value in bindings.items():
            if value < 0:
                # The request binding fact already lives in the layer.
                raise layer.contradiction(
                    f"symbol {key} has negative value {value}",
                    [layer.resolve(layer.request_binding_fact_id(key))],
                )

        # Identity-sorted iteration makes the first-writer-wins derivation in
        # the responsibility layer independent of constraint insertion order.
        ordered_equalities = _sorted_equalities(self.equalities)

        changed = True
        rounds = 0
        max_rounds = max(4, len(ordered_equalities) * 2 + len(bindings) + 1)
        while changed and rounds < max_rounds:
            changed = False
            rounds += 1
            for equality in ordered_equalities:
                left = equality.left.evaluate(bindings)
                right = equality.right.evaluate(bindings)
                if left is not None and right is not None:
                    if left != right:
                        raise layer.contradiction(
                            f"equality {equality.left} = {equality.right} evaluates to {left} != {right}",
                            [equality.fact],
                            equality.left.symbols() | equality.right.symbols(),
                        )
                    continue
                candidate = self._single_unknown(equality.left, right, bindings)
                if candidate is None:
                    candidate = self._single_unknown(equality.right, left, bindings)
                if candidate is not None:
                    symbol, value = candidate
                    if symbol in bindings and bindings[symbol] != value:
                        raise layer.contradiction(
                            f"symbol {symbol} requires both {bindings[symbol]} and {value}",
                            [equality.fact],
                            equality.left.symbols() | equality.right.symbols(),
                        )
                    if symbol not in bindings:
                        bindings[symbol] = value
                        layer.derive(
                            symbol,
                            equality.fact,
                            layer.support_for(equality.left.symbols() | equality.right.symbols()),
                        )
                        changed = True

        for item in self.ranges:
            value = item.expression.evaluate(bindings)
            if value is None:
                continue
            if value < item.lower or (item.upper is not None and value > item.upper):
                limit = f"[{item.lower}, {item.upper if item.upper is not None else 'inf'}]"
                raise layer.contradiction(
                    f"{item.expression}={value} falls outside {limit}",
                    [item.fact],
                    item.expression.symbols(),
                )

        for item in self.broadcasts:
            left = item.left.evaluate(bindings)
            right = item.right.evaluate(bindings)
            if left is None or right is None:
                continue
            if not _broadcastable(left, right):
                raise layer.contradiction(
                    f"dimensions {left} and {right} cannot broadcast",
                    [item.fact],
                    item.left.symbols() | item.right.symbols(),
                )

        unresolved = self.all_symbols() - bindings.keys()
        return SolveResult(dict(sorted(bindings.items())), frozenset(unresolved), layer.used_facts())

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

    def _new_layer(self, initial: Mapping[str, int] | None) -> ResponsibilityLayer:
        layer = ResponsibilityLayer()
        for item in self.equalities:
            layer.register(item.fact)
        for item in self.ranges:
            layer.register(item.fact)
        for item in self.broadcasts:
            layer.register(item.fact)
        for key, value in (initial or {}).items():
            layer.request_binding_fact(str(key), int(value))
        return layer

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


def _sorted_equalities(equalities: Iterable[Equality]) -> tuple[Equality, ...]:
    """Deterministic propagation order keyed by fact identity.

    Ties on identity (the same fact backs several equalities, e.g. one node
    fact used across axes) break on the expression text so the order stays
    fully deterministic.
    """

    return tuple(sorted(equalities, key=lambda item: (item.fact.fact_id, str(item.left), str(item.right))))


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
