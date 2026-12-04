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
    lower: DimExpr
    upper: DimExpr | None
    fact: Fact


@dataclass(frozen=True, slots=True)
class Broadcast:
    left: DimExpr
    right: DimExpr
    fact: Fact


@dataclass(frozen=True, slots=True)
class Multiple:
    """``left`` must be an integer multiple of ``right``."""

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
    multiples: list[Multiple] = field(default_factory=list)

    def clone(self) -> "ConstraintSystem":
        return ConstraintSystem(
            list(self.equalities),
            list(self.ranges),
            list(self.broadcasts),
            list(self.multiples),
        )

    def add_equality(self, left: object, right: object, fact: Fact) -> None:
        self.equalities.append(Equality(as_expr(left), as_expr(right), fact))

    def add_range(
        self,
        expression: object,
        lower: object,
        upper: object | None,
        fact: Fact,
    ) -> None:
        lower_expr = as_expr(lower)
        upper_expr = None if upper is None else as_expr(upper)
        if lower_expr.op == "const":
            if int(lower_expr.value) < 0:
                raise ValueError("invalid dimension range")
            if upper_expr is not None and upper_expr.op == "const" and int(upper_expr.value) < int(lower_expr.value):
                raise ValueError("invalid dimension range")
        self.ranges.append(Range(as_expr(expression), lower_expr, upper_expr, fact))

    def add_broadcast(self, left: object, right: object, fact: Fact) -> None:
        self.broadcasts.append(Broadcast(as_expr(left), as_expr(right), fact))

    def add_multiple(self, left: object, right: object, fact: Fact) -> None:
        self.multiples.append(Multiple(as_expr(left), as_expr(right), fact))

    def all_symbols(self) -> frozenset[str]:
        result: set[str] = set()
        for item in self.equalities:
            result.update(item.left.symbols())
            result.update(item.right.symbols())
        for item in self.ranges:
            result.update(item.expression.symbols())
            result.update(item.lower.symbols())
            if item.upper is not None:
                result.update(item.upper.symbols())
        for item in self.broadcasts:
            result.update(item.left.symbols())
            result.update(item.right.symbols())
        for item in self.multiples:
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
            lower = item.lower.evaluate(bindings)
            upper = None if item.upper is None else item.upper.evaluate(bindings)
            if value is None or lower is None:
                continue
            if item.upper is not None and upper is None:
                continue
            if value < lower or (upper is not None and value > upper):
                limit = f"[{lower}, {upper if upper is not None else 'inf'}]"
                raise self._contradiction(
                    f"{item.expression}={value} falls outside {limit}",
                    [
                        item.fact,
                        *self._reasons_for(item.expression, reasons),
                        *self._reasons_for(item.lower, reasons),
                        *([] if item.upper is None else self._reasons_for(item.upper, reasons)),
                    ],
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

        for item in self.multiples:
            left = item.left.evaluate(bindings)
            right = item.right.evaluate(bindings)
            if left is None or right is None:
                continue
            if right == 0:
                ok = left == 0
            else:
                ok = left % right == 0
            if not ok:
                raise self._contradiction(
                    f"{item.left}={left} is not a multiple of {item.right}={right}",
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

