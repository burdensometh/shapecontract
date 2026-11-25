import unittest

from shapecontract import ContractError, ContractModel, ErrorCode, Tensor
from shapecontract.runtime import FaultHooks


class FaultTests(unittest.TestCase):
    def setUp(self):
        self.model = ContractModel.from_dict(
            {
                "version": 2,
                "inputs": [{"name": "x", "shape": ["B", 2], "upper_bounds": {"B": 4}}],
                "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["out"]}],
                "outputs": ["out"],
            }
        )
        self.inputs = {"x": Tensor.arange((2, 2))}

    def test_interruption_before_cache_commit_leaves_no_plan(self):
        def interrupt(_):
            raise RuntimeError("simulated process interruption")

        hooks = FaultHooks({"after_plan_before_commit": interrupt})
        with self.assertRaises(ContractError) as raised:
            self.model.prepare(self.inputs, hooks=hooks)
        self.assertEqual(raised.exception.code, ErrorCode.FAULT_INJECTED)
        self.assertEqual(self.model.plan_cache_size, 0)
        prepared = self.model.prepare(self.inputs)
        self.assertFalse(prepared.cache_hit)

    def test_node_failure_has_no_partial_output_result(self):
        def interrupt(_):
            raise RuntimeError("stop before node")

        prepared = self.model.prepare(self.inputs)
        with self.assertRaises(ContractError):
            self.model.run_prepared(prepared, hooks=FaultHooks({"before_node:copy": interrupt}))


if __name__ == "__main__":
    unittest.main()

