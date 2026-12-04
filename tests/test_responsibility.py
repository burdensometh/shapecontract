import unittest

from shapecontract.constraints import (
    ConflictCore,
    ConstraintSystem,
    reduced_conflict,
    select_facts,
)
from shapecontract.diagnostics import ContractError, ErrorCode, Fact


class ResponsibilityLayerTests(unittest.TestCase):
    def _conflicting_system(self, *, reverse: bool) -> ConstraintSystem:
        system = ConstraintSystem()
        additions = [
            ("model", lambda: system.add_equality("B", 2, Fact("model-b", "model requires B=2", owner="model"))),
            ("request", lambda: system.add_equality("B", 3, Fact("request-b", "request supplies B=3", owner="request"))),
            ("noise", lambda: system.add_range("C", 0, 10, Fact("irrelevant", "unrelated C range"))),
        ]
        for _, add in reversed(additions) if reverse else additions:
            add()
        return system

    def _raised_facts(self, system: ConstraintSystem, initial=None) -> tuple[Fact, ...]:
        with self.assertRaises(ContractError) as raised:
            system.solve(initial)
        return raised.exception.facts

    def test_minimal_reason_set_is_order_independent(self):
        forward = self._conflicting_system(reverse=False)
        backward = self._conflicting_system(reverse=True)

        forward_facts = [fact.fact_id for fact in self._raised_facts(forward)]
        backward_facts = [fact.fact_id for fact in self._raised_facts(backward)]

        self.assertEqual(forward_facts, ["model-b", "request-b"])
        self.assertEqual(forward_facts, backward_facts)

    def test_hot_path_and_reduced_conflict_share_one_verdict(self):
        system = self._conflicting_system(reverse=False)
        raised_facts = self._raised_facts(system)

        core = reduced_conflict(system)
        self.assertIsInstance(core, ConflictCore)
        self.assertEqual(
            [fact.fact_id for fact in core.facts],
            [fact.fact_id for fact in raised_facts],
        )
        # The analysis consumes the single failing propagation: no deletion
        # loop and therefore no second reason-selection mechanism.
        self.assertEqual(core.checks, 1)

        with self.assertRaises(ContractError) as raised:
            system.solve()
        self.assertEqual(core.message, raised.exception.message)

    def test_reduced_conflict_excludes_irrelevant_fact(self):
        system = self._conflicting_system(reverse=True)
        core = reduced_conflict(system)
        self.assertIsNotNone(core)
        self.assertEqual({fact.fact_id for fact in core.facts}, {"model-b", "request-b"})

    def test_feasible_system_runs_one_solve_only(self):
        class CountingSystem(ConstraintSystem):
            def __init__(self) -> None:
                super().__init__()
                self.solve_calls = 0

            def solve(self, initial=None):
                self.solve_calls += 1
                return super().solve(initial)

        system = CountingSystem()
        system.add_equality("B", 2, Fact("model-b", "B=2"))
        system.add_equality("C", "B", Fact("chain", "C=B"))

        result = system.solve()
        self.assertEqual(system.solve_calls, 1)
        # Explanations on the success path come from the recorded support,
        # never from re-running the solver.
        self.assertEqual({fact.fact_id for fact in result.facts}, {"model-b", "chain"})

        self.assertIsNone(reduced_conflict(system))
        self.assertEqual(system.solve_calls, 2)

    def test_initial_bindings_become_request_facts_in_the_core(self):
        system = ConstraintSystem()
        system.add_range("B", 0, 8, Fact("upper", "model bounds B", owner="model"))

        facts = self._raised_facts(system, {"B": 9})
        by_id = {fact.fact_id: fact for fact in facts}
        self.assertEqual(set(by_id), {"request:binding:B", "upper"})
        self.assertEqual(by_id["request:binding:B"].owner, "request")

        core = reduced_conflict(system, {"B": 9})
        self.assertEqual({fact.fact_id for fact in core.facts}, {"request:binding:B", "upper"})

    def test_negative_binding_is_a_request_side_contradiction(self):
        system = ConstraintSystem()
        with self.assertRaises(ContractError) as raised:
            system.solve({"B": -1})
        error = raised.exception
        self.assertEqual(error.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertEqual([fact.fact_id for fact in error.facts], ["request:binding:B"])

    def test_chain_contradiction_is_inclusion_minimal(self):
        system = ConstraintSystem()
        system.add_equality("A", 1, Fact("f1", "A=1"))
        system.add_equality("B", "A", Fact("f2", "B=A"))
        system.add_equality("B", 2, Fact("f3", "B=2"))
        system.add_range("D", 0, 5, Fact("unrelated", "D range"))

        facts = self._raised_facts(system)
        self.assertEqual([fact.fact_id for fact in facts], ["f1", "f2", "f3"])

        # Every fact in the core is necessary: removing any one makes the
        # remaining subsystem feasible.
        core_ids = [fact.fact_id for fact in facts]
        for removed in core_ids:
            subset = select_facts(system, [fact_id for fact_id in core_ids if fact_id != removed])
            self.assertIsNone(reduced_conflict(subset), f"core was not minimal: {removed} removable")

    def test_broadcast_contradiction_keeps_both_side_support(self):
        system = ConstraintSystem()
        system.add_equality("A", 0, Fact("fa", "A=0"))
        system.add_equality("B", 4, Fact("fb", "B=4"))
        system.add_broadcast("A", "B", Fact("fbc", "broadcast"))

        facts = self._raised_facts(system)
        self.assertEqual({fact.fact_id for fact in facts}, {"fa", "fb", "fbc"})

    def test_error_code_and_stage_remain_stable(self):
        system = self._conflicting_system(reverse=False)
        with self.assertRaises(ContractError) as raised:
            system.solve()
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertEqual(raised.exception.stage, "bind")


if __name__ == "__main__":
    unittest.main()
