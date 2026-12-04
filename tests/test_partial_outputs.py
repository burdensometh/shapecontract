import unittest

from shapecontract import ContractError, ContractModel, ErrorCode, Tensor
from shapecontract.memory import build_timeline, compare_timeline
from shapecontract.runtime import BatchRequest, BatchRunner, BatchState, FaultHooks


def branching_model():
    """One shared producer feeding a good branch and a fragile branch.

    ``bad`` concatenates the shared tensor with ``y`` along axis 1, which is
    only shape-compatible when B == C.  ``good_out`` never depends on ``y``.
    """

    return {
        "version": 2,
        "name": "partial",
        "inputs": [
            {"name": "x", "shape": ["B", 3], "upper_bounds": {"B": 4}},
            {"name": "w", "shape": ["K", 3]},
            {"name": "y", "shape": ["C", 3], "upper_bounds": {"C": 4}},
        ],
        "nodes": [
            {"name": "shared", "op": "matmul", "inputs": ["x", "w"], "outputs": ["shared"]},
            {
                "name": "good",
                "op": "reduce_sum",
                "inputs": ["shared"],
                "outputs": ["good_out"],
                "attrs": {"axes": [1]},
            },
            {
                "name": "bad",
                "op": "concat",
                "inputs": ["shared", "y"],
                "outputs": ["bad_out"],
                "attrs": {"axis": 1},
            },
        ],
        "outputs": ["good_out", "bad_out"],
    }


IDENTITY_3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def compatible_inputs():
    # B == C == 2, so every branch is shape-compatible.
    return {
        "x": Tensor.from_nested([[1, 2, 3], [4, 5, 6]]),
        "w": Tensor.from_nested(IDENTITY_3),
        "y": Tensor.from_nested([[7, 8, 9], [10, 11, 12]]),
    }


def incompatible_inputs():
    # B == 2 but C == 3: the ``bad`` branch cannot run, the good one can.
    return {
        "x": Tensor.from_nested([[1, 2, 3], [4, 5, 6]]),
        "w": Tensor.from_nested(IDENTITY_3),
        "y": Tensor.arange((3, 3)),
    }


class PartialOutputTests(unittest.TestCase):
    def setUp(self):
        self.model = ContractModel.from_dict(branching_model())

    def test_partial_request_limits_computation_and_allocation(self):
        fired = []
        hooks = FaultHooks({"before_node:bad": lambda tensors: fired.append("bad")})
        result = self.model.run(compatible_inputs(), outputs=["good_out"], hooks=hooks)
        self.assertEqual(tuple(result.outputs), ("good_out",))
        self.assertEqual(result.selected_outputs, ("good_out",))
        self.assertEqual(result.outputs["good_out"].to_nested(), [6, 15])
        self.assertEqual(fired, [])
        self.assertNotIn("bad_out", result.plan.allocations)
        self.assertIn("shared", result.plan.allocations)

    def test_incompatible_sibling_branch_does_not_block_partial_request(self):
        inputs = incompatible_inputs()
        with self.assertRaises(ContractError) as raised:
            self.model.run(inputs)
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)
        with self.assertRaises(ContractError) as raised:
            self.model.run(inputs, outputs=["bad_out"])
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)

        result = self.model.run(inputs, outputs=["good_out"])
        self.assertEqual(result.outputs["good_out"].to_nested(), [6, 15])

    def test_shared_producer_still_fully_validated(self):
        # w has inner dimension 4 while x declares 3: the conflict is raised
        # by the shared matmul node, which good_out depends on.
        inputs = {
            "x": Tensor.arange((2, 3)),
            "w": Tensor.arange((4, 3)),
            "y": Tensor.arange((2, 3)),
        }
        with self.assertRaises(ContractError) as raised:
            self.model.run(inputs, outputs=["good_out"])
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertIn("shared", {fact.owner for fact in raised.exception.facts})

    def test_partial_results_match_full_model_outputs(self):
        inputs = compatible_inputs()
        full = self.model.run(inputs)
        for name in ("good_out", "bad_out"):
            partial = self.model.run(inputs, outputs=[name])
            self.assertEqual(partial.outputs[name].shape, full.outputs[name].shape)
            self.assertEqual(partial.outputs[name].data, full.outputs[name].data)
        self.assertEqual(full.outputs["bad_out"].to_nested(), [[1, 2, 3, 7, 8, 9], [4, 5, 6, 10, 11, 12]])

    def test_output_selection_order_and_duplicates(self):
        result = self.model.run(compatible_inputs(), outputs=["bad_out", "good_out", "bad_out"])
        self.assertEqual(tuple(result.outputs), ("bad_out", "good_out"))
        self.assertEqual(result.selected_outputs, ("bad_out", "good_out"))

    def test_output_set_change_does_not_reuse_cached_plan(self):
        inputs = compatible_inputs()
        first = self.model.prepare(inputs, outputs=["good_out"])
        second = self.model.prepare(inputs, outputs=["good_out"])
        third = self.model.prepare(inputs, outputs=["bad_out"])
        fourth = self.model.prepare(inputs)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.cache_key, second.cache_key)
        self.assertFalse(third.cache_hit)
        self.assertNotEqual(first.cache_key, third.cache_key)
        self.assertFalse(fourth.cache_hit)
        self.assertNotIn("bad_out", first.plan.allocations)
        self.assertIn("bad_out", third.plan.allocations)
        self.assertIn("bad_out", fourth.plan.allocations)
        self.assertEqual(self.model.plan_cache_size, 3)

    def test_partial_plan_fits_budget_that_full_request_exceeds(self):
        inputs = compatible_inputs()
        prepared = self.model.prepare(inputs, outputs=["good_out"], budget_bytes=64)
        self.assertLessEqual(prepared.plan.peak.nbytes, 64)
        with self.assertRaises(ContractError) as raised:
            self.model.prepare(inputs, budget_bytes=64)
        self.assertEqual(raised.exception.code, ErrorCode.MEMORY_BUDGET)

    def test_budget_error_names_selected_outputs(self):
        inputs = compatible_inputs()
        with self.assertRaises(ContractError) as raised:
            self.model.prepare(inputs, outputs=["good_out"], budget_bytes=8)
        error = raised.exception
        self.assertEqual(error.code, ErrorCode.MEMORY_BUDGET)
        self.assertEqual(error.details["outputs"], ["good_out"])
        self.assertIn("good_out", error.message)
        self.assertNotIn("bad_out", error.details["live_tensors"])

        with self.assertRaises(ContractError) as raised:
            self.model.prepare(inputs, budget_bytes=8)
        self.assertEqual(raised.exception.details["outputs"], ["good_out", "bad_out"])

    def test_verify_recomputes_and_reports_only_selected_outputs(self):
        result = self.model.run(incompatible_inputs(), outputs=["good_out"])
        check = self.model.verify(result, incompatible_inputs())
        self.assertTrue(check.ok)
        self.assertEqual(check.outputs, ("good_out",))
        self.assertEqual(tuple(check.reference_outputs), ("good_out",))

    def test_unknown_and_empty_output_selection_rejected(self):
        with self.assertRaises(ContractError) as raised:
            self.model.prepare(compatible_inputs(), outputs=["nope"])
        self.assertEqual(raised.exception.code, ErrorCode.OUTPUT_UNKNOWN)
        self.assertEqual(raised.exception.details["outputs"], ["nope"])
        with self.assertRaises(ContractError) as raised:
            self.model.prepare(compatible_inputs(), outputs=[])
        self.assertEqual(raised.exception.code, ErrorCode.OUTPUT_UNKNOWN)
        self.assertEqual(self.model.plan_cache_size, 0)

    def test_prepared_request_exposes_selection_and_consistent_timeline(self):
        prepared = self.model.prepare(compatible_inputs(), outputs=["good_out"])
        self.assertEqual(prepared.selected_outputs, ("good_out",))
        timeline = build_timeline(prepared.plan)
        self.assertEqual(compare_timeline(prepared.plan, timeline), ())
        result = self.model.run_prepared(prepared)
        self.assertEqual(tuple(result.outputs), ("good_out",))

    def test_batch_request_passes_output_selection_through(self):
        requests = [BatchRequest("partial", incompatible_inputs(), outputs=("good_out",))]
        result = BatchRunner(self.model).run(requests)
        outcome = result.by_id()["partial"]
        self.assertEqual(outcome.state, BatchState.SUCCEEDED)
        self.assertEqual(tuple(outcome.result.outputs), ("good_out",))


if __name__ == "__main__":
    unittest.main()
