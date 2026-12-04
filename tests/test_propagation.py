"""Incremental constraint propagation: scaling, order invariance, soundness.

The solver used to re-scan every equality for every newly derived binding, so a
chain of ``n`` equalities cost ``O(n^2)`` on a thousand-dimension workload.  The
tests here pin three properties of the incremental replacement:

* a long chain still derives every binding in linear work;
* the same facts inserted in any order converge to the same bindings and the
  same conflict;
* product, sum, range and broadcast constraints are still honoured, checked by
  re-evaluating every constraint directly against the final bindings.
"""

from __future__ import annotations

import random
import unittest
from unittest import mock

import shapecontract.constraints.system as system_module
from shapecontract.constraints import ConstraintSystem, DimExpr, reduced_conflict, verify_solution
from shapecontract.diagnostics import ContractError, Fact

CHAIN_LENGTHS = (100, 500, 1000)


def _chain(length: int, *, reverse: bool = False, conflict: bool = False) -> ConstraintSystem:
    """Build ``length`` equalities linking ``s0 .. s{length}``.

    ``reverse`` inserts the same semantic facts in the opposite order; ``conflict``
    adds ``s{length} = 2`` so a request binding ``s0 = 1`` is contradictory.
    Fact ids are derived from the symbol pair, never from insertion position.
    """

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
            DimExpr.symbol(tail),
            2,
            Fact(f"conflict:{tail}", f"chain pins {tail} = 2"),
        )
    return system


class ChainScalingTests(unittest.TestCase):
    def test_long_chains_derive_every_binding(self):
        for length in CHAIN_LENGTHS:
            with self.subTest(length=length):
                system = _chain(length)
                result = system.solve({"s0": 1})
                expected = {f"s{index}": 1 for index in range(length + 1)}
                self.assertEqual(dict(result.bindings), expected)
                # One derivation fact per newly bound symbol; ``s0`` came from
                # the request binding and carries no derivation fact.
                self.assertEqual(len(result.facts), length)
                # Independent re-evaluation of every constraint must agree.
                self.assertEqual(verify_solution(system, result), ())

    def test_propagation_work_is_linear(self):
        """Count evaluations; a full sweep would be quadratic in operands."""

        def measured(system: ConstraintSystem) -> tuple[int, int]:
            counts = {"evaluate": 0, "single_unknown": 0}
            original_evaluate = DimExpr.evaluate
            original_unknown = ConstraintSystem._single_unknown

            def counting_evaluate(self, bindings):
                counts["evaluate"] += 1
                return original_evaluate(self, bindings)

            def counting_unknown(*args):
                counts["single_unknown"] += 1
                return original_unknown(*args)

            with mock.patch.object(DimExpr, "evaluate", counting_evaluate), mock.patch.object(
                ConstraintSystem, "_single_unknown", staticmethod(counting_unknown)
            ):
                system.solve({"s0": 1})
            return counts["evaluate"], counts["single_unknown"]

        previous: tuple[int, int] | None = None
        for length in CHAIN_LENGTHS:
            with self.subTest(length=length):
                forward = measured(_chain(length))
                backward = measured(_chain(length, reverse=True))
                # The same work regardless of insertion order.
                self.assertEqual(forward, backward)
                # Bounded by a small constant per equality, not by n^2.
                self.assertLessEqual(forward[0], 8 * length)
                self.assertLessEqual(forward[1], 4 * length)

    def test_conflict_matches_for_all_insertion_orders(self):
        rng = random.Random(7)
        for length in CHAIN_LENGTHS:
            with self.subTest(length=length):
                base = [(f"s{index + 1}", f"s{index}") for index in range(length)]
                orders = [base, list(reversed(base))]
                shuffled = list(base)
                rng.shuffle(shuffled)
                orders.append(shuffled)

                outcomes = []
                for order in orders:
                    system = ConstraintSystem()
                    for left, right in order:
                        system.add_equality(
                            DimExpr.symbol(left),
                            DimExpr.symbol(right),
                            Fact(f"eq:{right}:{left}", f"chain {right} = {left}"),
                        )
                    tail = f"s{length}"
                    system.add_equality(
                        DimExpr.symbol(tail), 2, Fact(f"conflict:{tail}", f"chain pins {tail} = 2")
                    )
                    with self.assertRaises(ContractError) as raised:
                        system.solve({"s0": 1})
                    error = raised.exception
                    outcomes.append(
                        (error.code, error.message, tuple(fact.fact_id for fact in error.facts))
                    )

                self.assertEqual(len(set(outcomes)), 1, "conflict differs across insertion orders")
                self.assertEqual(outcomes[0][0].value, "SC2001")


class MixedOperatorOrderTests(unittest.TestCase):
    """Product, sum, range and broadcast semantics survive reordering."""

    @staticmethod
    def _facts(reverse: bool) -> list[tuple[str, object]]:
        # ``B`` is inferred from a product; ``C`` from a sum; ``D`` is equal to
        # ``C``; the range and broadcast then agree with the derived values.
        facts: list[tuple[str, object]] = [
            ("product", (DimExpr.product(["B", 4]), 20, Fact("prod", "B * 4 = 20"))),
            ("sum", (DimExpr.sum(["C", 2]), 7, Fact("sum", "C + 2 = 7"))),
            ("equal", (DimExpr.symbol("D"), DimExpr.symbol("C"), Fact("same", "D = C"))),
            ("range", (DimExpr.symbol("B"), 0, 8, Fact("bound", "0 <= B <= 8"))),
            ("broadcast", (DimExpr.symbol("D"), DimExpr.symbol("B"), Fact("cast", "D broadcasts B"))),
        ]
        if reverse:
            facts.reverse()
        return facts

    @staticmethod
    def _build(reverse: bool) -> ConstraintSystem:
        system = ConstraintSystem()
        for kind, payload in MixedOperatorOrderTests._facts(reverse):
            if kind in {"product", "sum", "equal"}:
                left, right, fact = payload
                system.add_equality(left, right, fact)
            elif kind == "range":
                symbol, lower, upper, fact = payload
                system.add_range(symbol, lower, upper, fact)
            else:
                left, right, fact = payload
                system.add_broadcast(left, right, fact)
        return system

    def test_mixed_constraints_converge_independently_of_order(self):
        results = []
        for reverse in (False, True):
            system = self._build(reverse)
            solved = system.validate_complete({})
            self.assertEqual(verify_solution(system, solved), ())
            results.append(dict(solved.bindings))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], {"B": 5, "C": 5, "D": 5})


class IndependentEvaluationTests(unittest.TestCase):
    def test_independent_evaluator_catches_a_skipped_constraint(self):
        """Prove the safety net used to vet the optimizer is not a no-op."""

        system = ConstraintSystem()
        system.add_equality("X", 7, Fact("x", "X = 7"))
        system.add_equality("Y", 3, Fact("y", "Y = 3"))
        honest = system.solve({})
        self.assertEqual(verify_solution(system, honest), ())

        # Fabricate a "solution" that silently ignored the Y constraint.
        skipped = type(honest)(bindings={"X": 7, "Y": 5}, unresolved=frozenset(), facts=honest.facts)
        issues = verify_solution(system, skipped)
        self.assertTrue(issues)
        self.assertIn("y", issues[0])

    def test_reduced_conflict_still_isolates_the_core(self):
        system = _chain(100)
        system.add_equality("s100", 3, Fact("tail", "s100 = 3"))
        core = reduced_conflict(system, {"s0": 1})
        self.assertIsNotNone(core)
        self.assertIn("tail", {fact.fact_id for fact in core.facts})


if __name__ == "__main__":
    unittest.main()
