import unittest

from shapecontract.constraints import ConstraintSystem, DimExpr
from shapecontract.diagnostics import ContractError, Fact


class ConstraintTests(unittest.TestCase):
    def test_product_infers_single_unknown(self):
        system = ConstraintSystem()
        system.add_equality(
            DimExpr.product(["B", 4]),
            20,
            Fact("reshape", "reshape keeps the element count"),
        )
        result = system.validate_complete({})
        self.assertEqual(result.bindings["B"], 5)

    def test_conflict_keeps_request_and_model_facts(self):
        system = ConstraintSystem()
        system.add_equality("B", 2, Fact("model-b", "model requires B=2"))
        system.add_equality("B", 3, Fact("request-b", "request supplies B=3"))
        with self.assertRaises(ContractError) as raised:
            system.solve()
        self.assertEqual({fact.fact_id for fact in raised.exception.facts}, {"model-b", "request-b"})

    def test_zero_broadcast_rejects_non_unit_extent(self):
        system = ConstraintSystem()
        system.add_broadcast("A", "B", Fact("broadcast", "axes must broadcast"))
        with self.assertRaises(ContractError):
            system.solve({"A": 0, "B": 4})

    def test_range_is_checked_after_derivation(self):
        system = ConstraintSystem()
        system.add_equality("B", 9, Fact("input", "input binds B"))
        system.add_range("B", 0, 8, Fact("upper", "model bounds B"))
        with self.assertRaises(ContractError) as raised:
            system.solve()
        self.assertIn("outside", raised.exception.message)


if __name__ == "__main__":
    unittest.main()

