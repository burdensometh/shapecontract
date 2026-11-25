import unittest

from shapecontract import ContractModel, Tensor
from shapecontract.constraints import ConstraintSystem, reduced_conflict, verify_solution
from shapecontract.diagnostics import Fact
from shapecontract.graph import canonical_json, import_model, model_digest
from shapecontract.memory import verify_plan


class AnalysisTests(unittest.TestCase):
    def test_reduced_conflict_removes_irrelevant_fact(self):
        system = ConstraintSystem()
        system.add_equality("B", 2, Fact("model", "model B"))
        system.add_equality("B", 3, Fact("request", "request B"))
        system.add_range("C", 0, 10, Fact("irrelevant", "unrelated C range"))
        core = reduced_conflict(system)
        self.assertIsNotNone(core)
        self.assertEqual({fact.fact_id for fact in core.facts}, {"model", "request"})

    def test_solution_independent_check(self):
        system = ConstraintSystem()
        system.add_equality("B", 2, Fact("b", "B is two"))
        result = system.solve()
        self.assertEqual(verify_solution(system, result), ())

    def test_canonical_model_digest_ignores_document_source(self):
        payload = {
            "version": 2,
            "inputs": [{"name": "x", "shape": [2]}],
            "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
            "outputs": ["y"],
        }
        first = import_model(payload, document="one.json")
        second = import_model(payload, document="two.json")
        self.assertEqual(model_digest(first), model_digest(second))
        self.assertEqual(canonical_json(first), canonical_json(second))

    def test_plan_verifier_and_differential_executor(self):
        payload = {
            "version": 2,
            "inputs": [{"name": "x", "shape": [2, 2]}, {"name": "b", "shape": [2]}],
            "nodes": [{"name": "add", "op": "add", "inputs": ["x", "b"], "outputs": ["y"]}],
            "outputs": ["y"],
        }
        model = ContractModel.from_dict(payload)
        inputs = {"x": Tensor.arange((2, 2)), "b": Tensor.from_nested([10, 20])}
        result = model.run(inputs)
        self.assertEqual(verify_plan(model.model, model.inference, result.plan), ())
        self.assertTrue(model.verify(result, inputs).ok)


if __name__ == "__main__":
    unittest.main()
