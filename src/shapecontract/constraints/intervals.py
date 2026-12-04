"""Sound interval reasoning for pre-request capacity analysis."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Iterable, Mapping

from ..diagnostics.errors import Fact
from .expr import DimExpr
from .system import ConstraintSystem


@dataclass(frozen=True, slots=True)
class Interval:
    lower: int
    upper: int | None

    def __post_init__(self) -> None:
        if self.lower < 0 or (self.upper is not None and self.upper < self.lower):
            raise ValueError("invalid non-negative interval")

    @classmethod
    def exact(cls, value: int) -> "Interval":
        return cls(value, value)

    @property
    def exact_value(self) -> int | None:
        return self.lower if self.upper == self.lower else None

    def intersect(self, other: "Interval") -> "Interval | None":
        lower = max(self.lower, other.lower)
        if self.upper is None:
            upper = other.upper
        elif other.upper is None:
            upper = self.upper
        else:
            upper = min(self.upper, other.upper)
        if upper is not None and lower > upper:
            return None
        return Interval(lower, upper)

    def multiply(self, other: "Interval") -> "Interval":
        upper = None if self.upper is None or other.upper is None else self.upper * other.upper
        return Interval(self.lower * other.lower, upper)

    def add(self, other: "Interval") -> "Interval":
        upper = None if self.upper is None or other.upper is None else self.upper + other.upper
        return Interval(self.lower + other.lower, upper)

    def contains(self, value: int) -> bool:
        return value >= self.lower and (self.upper is None or value <= self.upper)

    def to_dict(self) -> dict[str, int | None]:
        return {"lower": self.lower, "upper": self.upper}


@dataclass(frozen=True, slots=True)
class IntervalConflict:
    symbol: str | None
    message: str
    facts: tuple[Fact, ...]


@dataclass(frozen=True, slots=True)
class IntervalResult:
    symbols: Mapping[str, Interval]
    conflict: IntervalConflict | None
    rounds: int
    changed_symbols: tuple[str, ...]

    @property
    def feasible(self) -> bool:
        return self.conflict is None


class IntervalAnalyzer:
    """Conservatively propagate ranges through the current constraint set.

    The analyzer never guesses a finite upper bound.  Equality propagation can
    narrow a symbol only when the opposite expression has a sound interval.
    Product back-propagation is limited to positive known factors so division
    cannot lose a zero-valued solution.
    """

    def analyze(
        self,
        system: ConstraintSystem,
        initial: Mapping[str, Interval | int] | None = None,
    ) -> IntervalResult:
        intervals: dict[str, Interval] = {
            symbol: (value if isinstance(value, Interval) else Interval.exact(int(value)))
            for symbol, value in (initial or {}).items()
        }
        reasons: dict[str, list[Fact]] = {symbol: [] for symbol in intervals}
        changed_symbols: set[str] = set()

        def narrow(symbol: str, interval: Interval, fact: Fact) -> IntervalConflict | None:
            current = intervals.get(symbol, Interval(0, None))
            combined = current.intersect(interval)
            if combined is None:
                return IntervalConflict(
                    symbol,
                    f"symbol {symbol} has disjoint intervals {current} and {interval}",
                    tuple(_unique([*reasons.get(symbol, []), fact])),
                )
            if combined != current or symbol not in intervals:
                intervals[symbol] = combined
                reasons.setdefault(symbol, []).append(fact)
                changed_symbols.add(symbol)
            return None

        for item in system.ranges:
            if item.expression.op == "symbol" and item.lower.op == "const" and (
                item.upper is None or item.upper.op == "const"
            ):
                conflict = narrow(
                    str(item.expression.value),
                    Interval(
                        int(item.lower.value),
                        None if item.upper is None else int(item.upper.value),
                    ),
                    item.fact,
                )
                if conflict:
                    return IntervalResult(intervals, conflict, 0, tuple(sorted(changed_symbols)))

        rounds = 0
        changed = True
        limit = max(4, len(system.equalities) * 3 + len(system.ranges) + 1)
        while changed and rounds < limit:
            before = dict(intervals)
            rounds += 1
            for equality in system.equalities:
                left = evaluate_interval(equality.left, intervals)
                right = evaluate_interval(equality.right, intervals)
                intersection = left.intersect(right)
                if intersection is None:
                    facts = [equality.fact]
                    for symbol in equality.left.symbols() | equality.right.symbols():
                        facts.extend(reasons.get(symbol, []))
                    conflict = IntervalConflict(
                        None,
                        f"equality {equality.left} = {equality.right} has disjoint ranges {left} and {right}",
                        tuple(_unique(facts)),
                    )
                    return IntervalResult(intervals, conflict, rounds, tuple(sorted(changed_symbols)))
                conflict = self._push(equality.left, intersection, equality.fact, intervals, narrow)
                if conflict:
                    return IntervalResult(intervals, conflict, rounds, tuple(sorted(changed_symbols)))
                conflict = self._push(equality.right, intersection, equality.fact, intervals, narrow)
                if conflict:
                    return IntervalResult(intervals, conflict, rounds, tuple(sorted(changed_symbols)))
            changed = before != intervals

        for item in system.broadcasts:
            left = evaluate_interval(item.left, intervals)
            right = evaluate_interval(item.right, intervals)
            if _broadcast_intervals_disjoint(left, right):
                facts = [item.fact]
                for symbol in item.left.symbols() | item.right.symbols():
                    facts.extend(reasons.get(symbol, []))
                return IntervalResult(
                    intervals,
                    IntervalConflict(
                        None,
                        f"ranges {left} and {right} contain no broadcast-compatible pair",
                        tuple(_unique(facts)),
                    ),
                    rounds,
                    tuple(sorted(changed_symbols)),
                )
        for item in system.multiples:
            left = evaluate_interval(item.left, intervals)
            right = evaluate_interval(item.right, intervals)
            if right.exact_value is not None and right.exact_value not in {0, 1}:
                if left.exact_value is not None and left.exact_value % right.exact_value != 0:
                    facts = [item.fact]
                    for symbol in item.left.symbols() | item.right.symbols():
                        facts.extend(reasons.get(symbol, []))
                    return IntervalResult(
                        intervals,
                        IntervalConflict(
                            None,
                            f"{left.exact_value} is not a multiple of {right.exact_value}",
                            tuple(_unique(facts)),
                        ),
                        rounds,
                        tuple(sorted(changed_symbols)),
                    )
        return IntervalResult(dict(sorted(intervals.items())), None, rounds, tuple(sorted(changed_symbols)))

    def _push(
        self,
        expression: DimExpr,
        target: Interval,
        fact: Fact,
        intervals: Mapping[str, Interval],
        narrow,
    ) -> IntervalConflict | None:
        if expression.op == "symbol":
            return narrow(str(expression.value), target, fact)
        missing = [symbol for symbol in expression.symbols() if symbol not in intervals]
        if len(missing) != 1:
            return None
        symbol = missing[0]
        if expression.op == "sum":
            known_lower = 0
            known_upper = 0
            for part in expression.args:
                if symbol in part.symbols():
                    continue
                part_interval = evaluate_interval(part, intervals)
                known_lower += part_interval.lower
                if part_interval.upper is None:
                    return None
                known_upper += part_interval.upper
            lower = max(0, target.lower - known_upper)
            upper = None if target.upper is None else max(0, target.upper - known_lower)
            return narrow(symbol, Interval(lower, upper), fact)
        if expression.op == "product":
            known = Interval.exact(1)
            occurrences = 0
            for part in expression.args:
                if symbol in part.symbols():
                    occurrences += 1
                else:
                    known = known.multiply(evaluate_interval(part, intervals))
            if occurrences != 1 or known.lower <= 0 or known.upper is None:
                return None
            lower = (target.lower + known.upper - 1) // known.upper
            upper = None if target.upper is None else target.upper // known.lower
            return narrow(symbol, Interval(lower, upper), fact)
        return None


def evaluate_interval(expression: DimExpr, symbols: Mapping[str, Interval]) -> Interval:
    if expression.op == "const":
        return Interval.exact(int(expression.value))
    if expression.op == "symbol":
        return symbols.get(str(expression.value), Interval(0, None))
    if expression.op == "product":
        result = Interval.exact(1)
        for part in expression.args:
            result = result.multiply(evaluate_interval(part, symbols))
        return result
    if expression.op == "sum":
        result = Interval.exact(0)
        for part in expression.args:
            result = result.add(evaluate_interval(part, symbols))
        return result
    if expression.op == "broadcast":
        left = evaluate_interval(expression.args[0], symbols)
        right = evaluate_interval(expression.args[1], symbols)
        if left.exact_value == 1:
            return right
        if right.exact_value == 1:
            return left
        lower = max(left.lower, right.lower)
        upper_candidates = [value for value in (left.upper, right.upper) if value is not None]
        upper = max(upper_candidates) if len(upper_candidates) == 2 else None
        return Interval(lower, upper)
    raise ValueError(f"unsupported interval expression {expression.op!r}")


def shape_interval(shape: Iterable[DimExpr], symbols: Mapping[str, Interval]) -> Interval:
    result = Interval.exact(1)
    for dimension in shape:
        result = result.multiply(evaluate_interval(dimension, symbols))
    return result


def enumerate_domain(intervals: Mapping[str, Interval], *, maximum_points: int = 10000):
    """Yield finite bindings for author-side small-domain reference checks."""

    names = sorted(intervals)
    domains: list[range] = []
    points = 1
    for name in names:
        interval = intervals[name]
        if interval.upper is None:
            raise ValueError(f"symbol {name} has no finite upper bound")
        domain = range(interval.lower, interval.upper + 1)
        points *= len(domain)
        if points > maximum_points:
            raise ValueError(f"domain has {points} points, limit is {maximum_points}")
        domains.append(domain)
    from itertools import product

    for values in product(*domains):
        yield dict(zip(names, values))


def _broadcast_intervals_disjoint(left: Interval, right: Interval) -> bool:
    if left.contains(1) or right.contains(1):
        return False
    intersection = left.intersect(right)
    return intersection is None


def _unique(facts: Iterable[Fact]) -> tuple[Fact, ...]:
    result: dict[str, Fact] = {}
    for fact in facts:
        result.setdefault(fact.fact_id, fact)
    return tuple(result[key] for key in sorted(result))

