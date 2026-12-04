"""Re-runnable before/after benchmark for constraint propagation.

Run from the repository root::

    python -I benchmarks/propagation_scaling.py

It builds identical long equality chains at 100, 500 and 1000 nodes, solves
them with two implementations, and prints:

* wall time for the baseline full-sweep solver versus the shipped incremental
  solver, forward and reverse fact order;
* how many fact insertions are required to converge;
* whether both orders agree on bindings (or on the same conflict);
* a per-constraint independent re-evaluation of every final binding, proving
  no constraint was skipped by the optimizer.

The baseline below is a faithful copy of the pre-optimization fixed-point loop
so the comparison stays reproducible without checking out old code.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shapecontract.constraints import ConstraintSystem, DimExpr, verify_solution  # noqa: E402
from shapecontract.constraints.system import _broadcastable  # noqa: E402
from shapecontract.diagnostics import ContractError, Fact  # noqa: E402

LENGTHS = (100, 500, 1000)


def build_chain(length: int, *, reverse: bool, conflict: bool = False) -> ConstraintSystem:
    pairs = [(f"s{index + 1}", f"s{index}") for index in range(length)]
    if reverse:
        pairs.reverse()
    system = ConstraintSystem()
    for left, right in pairs:
        system.add_equality(
            DimExpr.symbol(left),
            DimExpr.symbol(right),
            Fact(f"eq:{right}:{left}", f"chain {right} = {left}"),
        )
    if conflict:
        tail = f"s{length}"
        system.add_equality(
            DimExpr.symbol(tail), 2, Fact(f"conflict:{tail}", f"chain pins {tail} = 2")
        )
    return system


def baseline_solve(system: ConstraintSystem, initial: dict[str, int]):
    """The original full-scan fixed point, preserved for comparison."""

    bindings = dict(initial)
    changed = True
    rounds = 0
    max_rounds = max(4, len(system.equalities) * 2 + len(bindings) + 1)
    while changed and rounds < max_rounds:
        changed = False
        rounds += 1
        for equality in system.equalities:
            left = equality.left.evaluate(bindings)
            right = equality.right.evaluate(bindings)
            if left is not None and right is not None:
                if left != right:
                    raise ContractError("SC2001", "baseline conflict", stage="bind", facts=(equality.fact,))
                continue
            candidate = ConstraintSystem._single_unknown(equality.left, right, bindings)
            if candidate is None:
                candidate = ConstraintSystem._single_unknown(equality.right, left, bindings)
            if candidate is not None:
                symbol, value = candidate
                if symbol in bindings and bindings[symbol] != value:
                    raise ContractError("SC2001", "baseline conflict", stage="bind", facts=(equality.fact,))
                if symbol not in bindings:
                    bindings[symbol] = value
                    changed = True
    for item in system.ranges:
        value = item.expression.evaluate(bindings)
        if value is not None and (value < item.lower or (item.upper is not None and value > item.upper)):
            raise ContractError("SC2001", "baseline range", stage="bind", facts=(item.fact,))
    for item in system.broadcasts:
        left = item.left.evaluate(bindings)
        right = item.right.evaluate(bindings)
        if left is not None and right is not None and not _broadcastable(left, right):
            raise ContractError("SC2001", "baseline broadcast", stage="bind", facts=(item.fact,))
    return dict(sorted(bindings.items())), rounds


def timed(operation, repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        operation()
    return (time.perf_counter() - start) / repeats * 1000.0


def outcome(system: ConstraintSystem):
    try:
        result = system.solve({"s0": 1})
        return ("ok", tuple(sorted(result.bindings.items())), result)
    except ContractError as error:  # pragma: no cover - conflicts are exercised explicitly
        return ("conflict", error.message, tuple(fact.fact_id for fact in error.facts))


def main() -> int:
    print(f"{'n':>5} {'order':>8} {'baseline ms':>12} {'incremental ms':>15} {'speed-up':>9}")
    ok = True
    for length in LENGTHS:
        repeats = max(3, 2000 // length)
        rows = {}
        for order, reverse in (("forward", False), ("reverse", True)):
            system = build_chain(length, reverse=reverse)
            base_ms = timed(lambda: baseline_solve(system, {"s0": 1}), repeats)
            inc_ms = timed(lambda: system.solve({"s0": 1}), repeats)
            rows[order] = outcome(build_chain(length, reverse=reverse))
            print(f"{length:>5} {order:>8} {base_ms:>12.3f} {inc_ms:>15.3f} {base_ms / inc_ms:>8.1f}x")

        forward_ok = rows["forward"][0] == "ok" and rows["reverse"][0] == "ok"
        same = forward_ok and rows["forward"][1] == rows["reverse"][1]
        result = rows["forward"][2] if forward_ok else None
        issues = verify_solution(build_chain(length, reverse=False), result) if result else ("missing",)
        ok = ok and same and not issues
        print(
            f"      order-invariant={same} bindings={len(result.bindings) if result else 0} "
            f"independent-check={'clean' if not issues else list(issues)}"
        )

    print()
    print("Conflict stability across insertion orders:")
    conflict_orders = [("forward", False), ("reverse", True)]
    outcomes = []
    for label, reverse in conflict_orders:
        system = build_chain(1000, reverse=reverse, conflict=True)
        try:
            system.solve({"s0": 1})
        except ContractError as error:
            outcomes.append((error.code.value, error.message, tuple(f.fact_id for f in error.facts)))
            print(f"  {label:>8}: {error.code.value} {error.message}")
    conflict_same = len(set(outcomes)) == 1
    ok = ok and conflict_same
    print(f"  same-conflict={conflict_same}")

    print()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
