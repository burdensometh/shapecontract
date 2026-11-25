import unittest

from shapecontract import ContractError, ContractModel, Tensor
from shapecontract.constraints import ConstraintSystem, Interval, IntervalAnalyzer, parse_relations, compile_relations
from shapecontract.diagnostics import DiagnosticEnvelope, Fact, render_text
from shapecontract.graph import AliasTable, GraphAuditor, diff_models, import_model
from shapecontract.memory import build_timeline, compare_timeline
from shapecontract.runtime import BatchRequest, BatchRunner, BatchState
from shapecontract.verification import SamplingVerifier


def model_payload():
    return {
        "version": 2,
        "name": "extended",
        "inputs": [
            {"name": "x", "shape": ["B", 2], "upper_bounds": {"B": 3}},
            {"name": "bias", "shape": [2]},
        ],
        "nodes": [{"name": "add", "op": "add", "inputs": ["x", "bias"], "outputs": ["y"]}],
        "outputs": ["y"],
    }


class ExtendedTests(unittest.TestCase):
    def test_graph_audit_and_shape_explanation(self):
        model = ContractModel.from_dict(model_payload())
        self.assertTrue(model.audit.ok)
        trace = model.explain_shape("y")
        self.assertEqual(len(trace.shape), 2)
        self.assertIn("x", trace.dependencies)
        self.assertTrue(model.describe_contract()["audit"]["ok"])

    def test_interval_capacity_and_timeline(self):
        model = ContractModel.from_dict(model_payload())
        capacity = model.capacity()
        self.assertEqual(capacity.symbols["B"], Interval(0, 3))
        self.assertIsNotNone(capacity.peak_upper_bytes)
        prepared = model.prepare({"x": Tensor.arange((2, 2)), "bias": Tensor.arange((2,))})
        timeline = build_timeline(prepared.plan)
        self.assertEqual(compare_timeline(prepared.plan, timeline), ())

    def test_versioned_envelope_preserves_unknown_fields(self):
        model = ContractModel.from_dict(model_payload())
        captured = None
        try:
            model.prepare({"x": Tensor.arange((4, 2)), "bias": Tensor.arange((2,))})
        except ContractError as error:
            captured = error
        self.assertIsNotNone(captured)
        envelope = DiagnosticEnvelope.from_error(captured)
        payload = envelope.to_dict()
        payload["future"] = {"value": 7}
        parsed = DiagnosticEnvelope.parse(payload)
        self.assertEqual(parsed.to_dict()["future"], {"value": 7})
        self.assertIn(captured.code.value, render_text(parsed))
        self.assertNotIn("future", parsed.as_v1_view())

    def test_alias_table_and_semantic_diff(self):
        first = import_model(model_payload())
        aliases = AliasTable.for_model(first, {"x": ["input_0"]})
        self.assertEqual(aliases.resolve_name("input_0").canonical_name, "x")
        changed = model_payload()
        changed["inputs"][0]["upper_bounds"]["B"] = 4
        difference = diff_models(first, import_model(changed))
        self.assertTrue(difference.invalidates_plans)

    def test_batch_requests_keep_failures_isolated(self):
        model = ContractModel.from_dict(model_payload())
        requests = [
            BatchRequest("good", {"x": Tensor.arange((2, 2)), "bias": Tensor.arange((2,))}),
            BatchRequest("bad", {"x": Tensor.arange((4, 2)), "bias": Tensor.arange((2,))}),
        ]
        result = BatchRunner(model, workers=2).run(requests)
        self.assertEqual(result.by_id()["good"].state, BatchState.SUCCEEDED)
        self.assertEqual(result.by_id()["bad"].state, BatchState.FAILED)

    def test_sampling_reference_covers_finite_domain(self):
        model = ContractModel.from_dict(model_payload())
        report = SamplingVerifier(model).verify({"B": [0, 1, 2, 3]})
        self.assertTrue(report.ok)
        self.assertEqual(report.accepted, 4)

    def test_relation_protocol_compiles(self):
        system = ConstraintSystem()
        relations = parse_relations(
            [
                {"id": "same", "kind": "equal", "left": "A", "right": "B"},
                {"id": "bound", "kind": "range", "left": "A", "lower": 1, "upper": 4},
            ]
        )
        compile_relations(system, relations)
        solved = system.solve({"B": 3})
        self.assertEqual(solved.bindings["A"], 3)

    def test_interval_conflict_has_fact(self):
        system = ConstraintSystem()
        system.add_range("B", 0, 2, Fact("low", "B low"))
        system.add_range("B", 3, 4, Fact("high", "B high"))
        result = IntervalAnalyzer().analyze(system)
        self.assertFalse(result.feasible)
        self.assertTrue(result.conflict.facts)


if __name__ == "__main__":
    unittest.main()
