"""Regression coverage for symbolic reshape across the request pipeline.

The frozen baseline inferred a reshape target that referenced input symbols
and could solve the shared symbol ``B``, but the runtime entries re-parsed the
raw ``attrs["shape"]`` template: the main executor rejected string dimensions
with SC5001 and the independent differential executor failed on ``int("B")``.
These tests pin the repaired contract:

* every request materializes its reshape target from that request's binding;
* ``-1`` together with named symbols yields one unique integer extent;
* non-divisibility and symbol conflicts are rejected as SC2001 shape
  contradictions at bind time, before planning or cache commit;
* the main executor and the independent executor agree on the result;
* batch isolation and finite-domain sampling keep working.
"""

import unittest

from shapecontract import ContractError, ContractModel, ErrorCode, Tensor
from shapecontract.runtime import BatchRequest, BatchRunner, BatchState, Executor
from shapecontract.runtime.bindings import RequestBinder
from shapecontract.runtime.reshape import materialize_reshape_target
from shapecontract.verification import DifferentialChecker, SamplingVerifier


def symbolic_ref_model():
    # Target references the input symbol B directly; inference solves B from
    # the request axis and the element-count equality.
    return {
        "version": 2,
        "name": "symbolic-ref-reshape",
        "inputs": [{"name": "x", "shape": ["B", 4], "upper_bounds": {"B": 8}}],
        "nodes": [
            {
                "name": "r",
                "op": "reshape",
                "inputs": ["x"],
                "outputs": ["y"],
                "attrs": {"shape": ["B", 2, 2]},
            }
        ],
        "outputs": ["y"],
    }


def minus_one_symbol_model():
    return {
        "version": 2,
        "name": "minus-one-symbol",
        "inputs": [{"name": "x", "shape": ["B", 6], "upper_bounds": {"B": 8}}],
        "nodes": [
            {
                "name": "r",
                "op": "reshape",
                "inputs": ["x"],
                "outputs": ["y"],
                "attrs": {"shape": ["B", -1]},
            }
        ],
        "outputs": ["y"],
    }


class SymbolicReshapeTests(unittest.TestCase):
    def test_symbolic_target_referencing_input_symbol_runs_and_verifies(self):
        model = ContractModel.from_dict(symbolic_ref_model())
        inputs = {"x": Tensor.arange((3, 4))}
        result = model.run(inputs)
        self.assertEqual(result.outputs["y"].shape, (3, 2, 2))
        self.assertEqual(result.outputs["y"].data, tuple(range(12)))
        verification = model.verify(result, inputs)
        self.assertTrue(verification.ok, [issue.message for issue in verification.issues])

    def test_each_request_materializes_target_from_its_own_binding(self):
        model = ContractModel.from_dict(symbolic_ref_model())
        first = model.run({"x": Tensor.arange((2, 4))})
        second = model.run({"x": Tensor.arange((7, 4))})
        self.assertEqual(first.outputs["y"].shape, (2, 2, 2))
        self.assertEqual(second.outputs["y"].shape, (7, 2, 2))
        self.assertEqual(second.outputs["y"].data, tuple(range(28)))
        # Concrete shapes drive distinct cache entries and plans.
        self.assertEqual(model.plan_cache_size, 2)
        # Re-running the first binding reuses its plan but still materializes
        # the first request's target (no cross-request leakage).
        again = model.run({"x": Tensor.arange((2, 4))})
        self.assertEqual(again.outputs["y"].shape, (2, 2, 2))
        self.assertTrue(again.cache_hit)
        self.assertTrue(model.verify(again, {"x": Tensor.arange((2, 4))}).ok)

    def test_minus_one_with_named_symbol_is_unique_in_both_positions(self):
        model = ContractModel.from_dict(minus_one_symbol_model())
        for batch, expected_tail in ((2, 6), (7, 6)):
            with self.subTest(B=batch):
                result = model.run({"x": Tensor.arange((batch, 6))})
                self.assertEqual(result.outputs["y"].shape, (batch, expected_tail))
                self.assertTrue(
                    model.verify(result, {"x": Tensor.arange((batch, 6))}).ok
                )

        reversed_model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "minus-one-reversed",
                "inputs": [{"name": "x", "shape": [6, "B"], "upper_bounds": {"B": 8}}],
                "nodes": [
                    {
                        "name": "r",
                        "op": "reshape",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "attrs": {"shape": [-1, "B"]},
                    }
                ],
                "outputs": ["y"],
            }
        )
        result = reversed_model.run({"x": Tensor.arange((6, 2))})
        # 12 elements / bound B=2 -> the -1 axis is uniquely 6.
        self.assertEqual(result.outputs["y"].shape, (6, 2))
        self.assertTrue(reversed_model.verify(result, {"x": Tensor.arange((6, 2))}).ok)

    def test_minus_one_between_two_named_symbols(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "mix-three",
                "inputs": [
                    {"name": "x", "shape": ["B", "C", 4], "upper_bounds": {"B": 4, "C": 5}}
                ],
                "nodes": [
                    {
                        "name": "r",
                        "op": "reshape",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "attrs": {"shape": ["B", -1, "C"]},
                    }
                ],
                "outputs": ["y"],
            }
        )
        result = model.run({"x": Tensor.arange((2, 3, 4))})
        # 24 elements; fixed B*C = 6; -1 = 4 -> (2, 4, 3).
        self.assertEqual(result.outputs["y"].shape, (2, 4, 3))
        self.assertTrue(model.verify(result, {"x": Tensor.arange((2, 3, 4))}).ok)

    def test_non_divisible_minus_one_rejected_before_planning(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "non-divisible",
                "inputs": [{"name": "x", "shape": ["B", 3], "upper_bounds": {"B": 8}}],
                "nodes": [
                    {
                        "name": "r",
                        "op": "reshape",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "attrs": {"shape": ["B", -1, 2]},
                    }
                ],
                "outputs": ["y"],
            }
        )
        bad_inputs = {"x": Tensor.arange((4, 3))}  # 12 elements; fixed B*2 = 8
        with self.assertRaises(ContractError) as raised:
            model.prepare(bad_inputs)
        error = raised.exception
        self.assertEqual(error.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertEqual(error.stage, "bind")
        self.assertEqual(model.plan_cache_size, 0)
        self.assertTrue(
            any("divisibility" in fact.fact_id for fact in error.facts),
            {fact.fact_id for fact in error.facts},
        )
        self.assertEqual(error.details["remainder"], 4)
        # The convenience entry rejects at the same contract gate.
        with self.assertRaises(ContractError) as run_raised:
            model.run(bad_inputs)
        self.assertEqual(run_raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertEqual(model.plan_cache_size, 0)

    def test_symbol_conflict_rejected_before_planning(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "symbol-conflict",
                "inputs": [{"name": "x", "shape": ["B", 2], "upper_bounds": {"B": 8}}],
                "nodes": [
                    {
                        "name": "r",
                        "op": "reshape",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "attrs": {"shape": ["B", "B"]},
                    }
                ],
                "outputs": ["y"],
            }
        )
        with self.assertRaises(ContractError) as raised:
            model.prepare({"x": Tensor.arange((3, 2))})
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertEqual(raised.exception.stage, "bind")
        self.assertEqual(model.plan_cache_size, 0)

        product_conflict = ContractModel.from_dict(
            {
                "version": 2,
                "name": "product-conflict",
                "inputs": [{"name": "x", "shape": ["B", 4], "upper_bounds": {"B": 8}}],
                "nodes": [
                    {
                        "name": "r",
                        "op": "reshape",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "attrs": {"shape": ["B", 3]},
                    }
                ],
                "outputs": ["y"],
            }
        )
        with self.assertRaises(ContractError) as raised_second:
            product_conflict.prepare({"x": Tensor.arange((2, 4))})
        self.assertEqual(raised_second.exception.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertEqual(product_conflict.plan_cache_size, 0)

    def test_symbolic_reshape_keeps_buffer_alias_after_identity(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "name": "symbolic-alias",
                "inputs": [{"name": "x", "shape": ["B", 4], "upper_bounds": {"B": 8}}],
                "nodes": [
                    {"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["copy"]},
                    {
                        "name": "flat",
                        "op": "reshape",
                        "inputs": ["copy"],
                        "outputs": ["flat"],
                        "attrs": {"shape": ["B", 2, 2]},
                    },
                ],
                "outputs": ["flat"],
            }
        )
        result = model.run({"x": Tensor.arange((3, 4))})
        self.assertEqual(result.outputs["flat"].shape, (3, 2, 2))
        self.assertEqual(result.plan.buffer_for("copy"), result.plan.buffer_for("flat"))
        self.assertTrue(model.verify(result, {"x": Tensor.arange((3, 4))}).ok)

    def test_batch_runner_isolates_symbolic_reshape_requests(self):
        model = ContractModel.from_dict(symbolic_ref_model())
        requests = [
            BatchRequest("b2", {"x": Tensor.arange((2, 4))}),
            BatchRequest("b7", {"x": Tensor.arange((7, 4))}),
            BatchRequest("bad", {"x": Tensor.arange((4, 3))}),
        ]
        result = BatchRunner(model, workers=2).run(requests)
        outcomes = result.by_id()
        self.assertEqual(outcomes["b2"].state, BatchState.SUCCEEDED)
        self.assertEqual(outcomes["b2"].result.outputs["y"].shape, (2, 2, 2))
        self.assertEqual(outcomes["b7"].state, BatchState.SUCCEEDED)
        self.assertEqual(outcomes["b7"].result.outputs["y"].shape, (7, 2, 2))
        self.assertEqual(outcomes["bad"].state, BatchState.FAILED)
        self.assertEqual(outcomes["bad"].error.code, ErrorCode.SHAPE_CONTRADICTION)

    def test_sampling_verifier_covers_symbolic_reshape_domain(self):
        model = ContractModel.from_dict(minus_one_symbol_model())
        report = SamplingVerifier(model).verify({"B": [1, 2, 3]})
        self.assertTrue(report.ok, [str(failure) for failure in report.failures])
        self.assertEqual(report.accepted, 3)
        self.assertEqual(report.rejected, 0)

    def test_independent_checker_materializes_with_request_bindings(self):
        model = ContractModel.from_dict(symbolic_ref_model())
        checker = DifferentialChecker()
        reference = checker.reference(
            model.model,
            {"x": Tensor.arange((4, 4))},
            bindings={"B": 4},
        )
        self.assertEqual(reference["y"].shape, (4, 2, 2))

        # Without a binding the symbolic template cannot be concretized: the
        # shared rule reports an unresolved shape instead of an SC5001.
        with self.assertRaises(ContractError) as raised:
            checker.reference(model.model, {"x": Tensor.arange((4, 4))})
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_UNRESOLVED)

    def test_executor_and_binder_share_materialization_rule(self):
        model = ContractModel.from_dict(symbolic_ref_model())
        inputs = {"x": Tensor.arange((2, 4))}
        bound = RequestBinder().bind(model.model, model.inference, inputs)
        self.assertEqual(bound.shapes["y"], (2, 2, 2))
        outputs = Executor().execute(
            model.model,
            bound.inputs,
            shapes=bound.shapes,
            bindings=bound.bindings,
        )
        self.assertEqual(outputs["y"].shape, (2, 2, 2))

        node = model.model.nodes[0]
        target = materialize_reshape_target(
            node,
            node.attrs["shape"],
            (5, 4),
            {"B": 5},
        )
        self.assertEqual(target, (5, 2, 2))


if __name__ == "__main__":
    unittest.main()
