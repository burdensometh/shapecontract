import unittest

from shapecontract import ContractModel, Tensor
from shapecontract.constraints import parse_relations, compile_relations
from shapecontract.memory import (
    BudgetStatus,
    CapacityAnalyzer,
    consistent_budget_verdicts,
    verify_envelope_against_plan,
)
from shapecontract.runtime import AdmissionController, AdmissionStatus


def simple_dynamic_model():
    return {
        "version": 2,
        "name": "dynamic",
        "inputs": [
            {"name": "x", "shape": ["B", 2], "upper_bounds": {"B": 4}},
        ],
        "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
        "outputs": ["y"],
    }


def branchy_model():
    # A and B are anti-correlated through A+B=4.  The identity outputs p and q
    # are simultaneously alive, so their independent maxima cannot be reached
    # by one binding even though each maximum is individually feasible.
    payload = {
        "version": 2,
        "name": "branchy",
        "inputs": [
            {"name": "x", "shape": ["A"], "upper_bounds": {"A": 4}},
            {"name": "y", "shape": ["B"], "upper_bounds": {"B": 4}},
        ],
        "nodes": [
            {"name": "p", "op": "identity", "inputs": ["x"], "outputs": ["p"]},
            {"name": "q", "op": "identity", "inputs": ["y"], "outputs": ["q"]},
            {"name": "cat", "op": "concat", "inputs": ["p", "q"], "outputs": ["c"], "attrs": {"axis": 0}},
        ],
        "outputs": ["c"],
    }
    model = ContractModel.from_dict(payload)
    compile_relations(
        model.inference.constraints,
        parse_relations([{"id": "sum4", "kind": "equal", "left": {"add": ["A", "B"]}, "right": 4}]),
    )
    return model


class CapacityEnvelopeTests(unittest.TestCase):
    def test_separates_symbolic_bound_achievable_and_binding(self):
        model = ContractModel.from_dict(simple_dynamic_model())
        envelope = model.capacity()

        # Symbolic upper bound: the independent per-tensor maximum.
        self.assertEqual(envelope.peak_upper_bytes, 32)
        # Achievable joint peak: enumerated over real feasible bindings.
        self.assertTrue(envelope.enumerable)
        self.assertEqual(envelope.peak_achievable_bytes, 32)
        self.assertEqual(envelope.feasible_points, 5)  # B in 0..4
        self.assertEqual(envelope.achievable_scenario.bindings, {"B": 4})

        # A single binding projection does not allocate and matches the plan.
        projection = envelope.project_binding({"B": 2})
        prepared = model.prepare({"x": Tensor.arange((2, 2))})
        self.assertEqual(projection.bytes, prepared.plan.peak.nbytes)
        self.assertEqual(projection.step, prepared.plan.peak.step)
        self.assertEqual(tuple(projection.tensors), prepared.plan.peak.tensors)
        self.assertEqual(projection.bindings, {"B": 2})

    def test_branch_peaks_are_distinguished_from_joint_peak(self):
        model = branchy_model()
        envelope = model.capacity()

        # Independent maxima: p=16 and q=16 plus c=32 at step 2 -> 64 summed.
        self.assertEqual(envelope.peak_upper_bytes, 64)
        # No single binding reaches 64 because A+B=4; the joint max is 32.
        self.assertEqual(envelope.peak_achievable_bytes, 32)
        branch_steps = {item.step: item for item in envelope.branch_peaks}
        self.assertIn(1, branch_steps)  # p and q alive together
        self.assertEqual(branch_steps[1].conservative_bytes, 32)
        self.assertEqual(branch_steps[1].joint_bytes, 16)
        self.assertEqual(set(branch_steps[1].tensors), {"p", "q"})
        # Each branch carries the binding that maximizes its own tensor.
        self.assertEqual(branch_steps[1].witness_bindings["p"], {"A": 4, "B": 0})
        self.assertEqual(branch_steps[1].witness_bindings["q"], {"A": 0, "B": 4})

    def test_single_tensor_gap_is_not_reported_as_branch_peak(self):
        model = branchy_model()
        envelope = model.capacity()
        # Step 3 holds only c; its interval gap is relational abstraction,
        # not a cross-tensor branch, so it must not appear as a branch peak.
        for item in envelope.branch_peaks:
            self.assertGreaterEqual(len(item.tensors), 2)

    def test_achievable_peak_is_actually_realized_by_a_plan(self):
        model = branchy_model()
        envelope = model.capacity()
        bindings = envelope.achievable_scenario.bindings
        prepared = model.prepare(
            {"x": Tensor.arange((bindings["A"],)), "y": Tensor.arange((bindings["B"],))}
        )
        # Buffer reuse can only shrink the plan relative to tensor totals;
        # here nothing is reusable, so they coincide.
        self.assertEqual(prepared.plan.peak.nbytes, envelope.peak_achievable_bytes)

    def test_unbounded_symbol_defers_without_guessing_a_peak(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "open",
                "inputs": [{"name": "x", "shape": ["N", 2]}],
                "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
                "outputs": ["y"],
            }
        )
        envelope = model.capacity()
        self.assertFalse(envelope.enumerable)
        self.assertIsNone(envelope.peak_upper_bytes)
        self.assertIsNone(envelope.peak_achievable_bytes)
        self.assertIsNotNone(envelope.enumeration_reason)
        self.assertEqual(envelope.branch_peaks, ())
        # Projection still works for a concrete binding without allocating.
        projection = envelope.project_binding({"N": 3})
        self.assertEqual(projection.bytes, 24)

    def test_large_domain_skips_enumeration_but_keeps_safe_bound(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "large",
                "inputs": [{"name": "x", "shape": ["B", 8], "upper_bounds": {"B": 5000}}],
                "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
                "outputs": ["y"],
            }
        )
        envelope = model.capacity()
        self.assertFalse(envelope.enumerable)
        self.assertIsNone(envelope.peak_achievable_bytes)
        # The conservative symbolic bound remains finite and decisive.
        self.assertEqual(envelope.peak_upper_bytes, 5000 * 8 * 4)

    def test_budget_verdict_is_tri_state_and_consistent_with_plan(self):
        model = ContractModel.from_dict(simple_dynamic_model())
        envelope = model.capacity()
        prepared = model.prepare({"x": Tensor.arange((2, 2))})

        self.assertEqual(envelope.budget_verdict(8).status, BudgetStatus.UNKNOWN)
        self.assertEqual(envelope.budget_verdict(32).status, BudgetStatus.FITS)
        # Lower peak is 0 here, so exceeded needs a fixed-size model.
        fixed = ContractModel.from_dict(
            {
                "version": 2,
                "name": "fixed",
                "inputs": [{"name": "x", "shape": [10]}],
                "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
                "outputs": ["y"],
            }
        ).capacity()
        self.assertEqual(fixed.budget_verdict(8).status, BudgetStatus.EXCEEDED)

        # Shared verdict never contradicts the concrete plan.
        verdict = consistent_budget_verdicts(envelope, prepared.plan, 8)
        self.assertEqual(verdict.status, BudgetStatus.EXCEEDED)
        self.assertEqual(consistent_budget_verdicts(envelope, prepared.plan, 64).status, BudgetStatus.FITS)

    def test_envelope_and_plan_peak_agree_on_step_and_live_tensors(self):
        model = ContractModel.from_dict(simple_dynamic_model())
        envelope = model.capacity()
        prepared = model.prepare({"x": Tensor.arange((3, 2))})
        issues = verify_envelope_against_plan(envelope, prepared.plan, prepared.bound.bindings)
        self.assertEqual(issues, ())
        self.assertLessEqual(prepared.plan.peak.nbytes, envelope.peak_upper_bytes)
        self.assertGreaterEqual(prepared.plan.peak.nbytes, envelope.peak_lower_bytes)

    def test_buffer_reuse_keeps_plan_within_envelope_bounds(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "chain",
                "inputs": [{"name": "x", "shape": ["B", 4], "upper_bounds": {"B": 4}}],
                "nodes": [
                    {"name": "n1", "op": "identity", "inputs": ["x"], "outputs": ["t1"]},
                    {"name": "n2", "op": "identity", "inputs": ["t1"], "outputs": ["t2"]},
                    {"name": "n3", "op": "identity", "inputs": ["t2"], "outputs": ["t3"]},
                ],
                "outputs": ["t3"],
            }
        )
        envelope = model.capacity()
        prepared = model.prepare({"x": Tensor.arange((2, 4))})
        # Identity aliasing reuses one buffer; the tensor-level envelope peak
        # is larger but the cross-layer invariants still hold.
        self.assertLess(prepared.plan.peak.nbytes, envelope.peak_upper_bytes)
        issues = verify_envelope_against_plan(envelope, prepared.plan, prepared.bound.bindings)
        self.assertEqual(issues, ())
        # The per-binding projection still reports the tensor-level total.
        projection = envelope.project_binding(prepared.bound.bindings)
        self.assertEqual(
            projection.step_totals[prepared.plan.peak.step],
            sum(
                envelope.tensor_bytes_for_binding(name, prepared.bound.bindings)
                for name in prepared.plan.peak.tensors
            ),
        )

    def test_projection_rejects_infeasible_and_unknown_bindings(self):
        model = ContractModel.from_dict(simple_dynamic_model())
        envelope = model.capacity()
        with self.assertRaises(ValueError):
            envelope.project_binding({"B": 99})  # outside the declared bound
        with self.assertRaises(ValueError):
            envelope.project_binding({"Z": 1})  # unknown symbol

    def test_admission_uses_envelope_without_treating_bound_as_size(self):
        model = branchy_model()
        envelope = model.capacity()

        # Budget between the achievable joint peak and the conservative bound
        # is deferred: the envelope never forces the conservative allocation.
        controller = AdmissionController(capacity_bytes=40)
        decision = controller.symbolic(envelope)
        self.assertEqual(decision.status, AdmissionStatus.DEFERRED)
        self.assertIn("achievable joint peak", decision.reason)

        # A budget under the lower peak rejects before any array arrives.
        tight = AdmissionController(capacity_bytes=1)
        # Lower peak is zero, so use a fixed model for a hard rejection.
        fixed_model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "fixed",
                "inputs": [{"name": "x", "shape": [10]}],
                "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
                "outputs": ["y"],
            }
        )
        rejected = tight.symbolic(fixed_model.capacity())
        self.assertEqual(rejected.status, AdmissionStatus.REJECTED)

        # A budget covering the conservative upper bound accepts up front.
        accepting = AdmissionController(capacity_bytes=1000)
        self.assertEqual(accepting.symbolic(envelope).status, AdmissionStatus.ACCEPTED)

    def test_serialized_envelope_carries_all_three_quantities(self):
        model = ContractModel.from_dict(simple_dynamic_model())
        payload = model.capacity().to_dict()
        self.assertIn("achievable_bytes", payload["peak"])
        self.assertIn("upper_bytes", payload["peak"])
        self.assertIn("achievable_scenario", payload)
        self.assertIn("branch_peaks", payload)
        self.assertTrue(any("provisioning guidance" in note for note in payload["notes"]))
        for step in payload["steps"]:
            self.assertIn("achievable_bytes", step)


if __name__ == "__main__":
    unittest.main()
