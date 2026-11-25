import unittest

from shapecontract import ContractError, ContractModel, ErrorCode, Tensor


def dynamic_add_model():
    return {
        "version": 2,
        "name": "dynamic-add",
        "inputs": [
            {"name": "left", "shape": ["B", 3], "upper_bounds": {"B": 8}},
            {"name": "right", "shape": [1, 3]},
        ],
        "nodes": [
            {"name": "sum", "op": "add", "inputs": ["left", "right"], "outputs": ["out"]}
        ],
        "outputs": ["out"],
    }


class ContractTests(unittest.TestCase):
    def test_dynamic_binding_plan_and_run(self):
        model = ContractModel.from_dict(dynamic_add_model())
        result = model.run(
            {
                "left": Tensor.arange((2, 3)),
                "right": Tensor.from_nested([[10, 20, 30]]),
            }
        )
        self.assertEqual(result.bindings, {"B": 2})
        self.assertEqual(result.outputs["out"].shape, (2, 3))
        self.assertEqual(result.outputs["out"].data, (10, 21, 32, 13, 24, 35))
        self.assertGreater(result.plan.peak.nbytes, 0)

    def test_conflicting_shared_symbol_rejected_before_plan(self):
        payload = dynamic_add_model()
        payload["inputs"][1]["shape"] = ["B", 3]
        model = ContractModel.from_dict(payload)
        with self.assertRaises(ContractError) as raised:
            model.prepare(
                {"left": Tensor.arange((2, 3)), "right": Tensor.arange((3, 3))}
            )
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertEqual(model.plan_cache_size, 0)

    def test_upper_bound_rejected(self):
        model = ContractModel.from_dict(dynamic_add_model())
        with self.assertRaises(ContractError) as raised:
            model.prepare(
                {"left": Tensor.arange((9, 3)), "right": Tensor.arange((1, 3))}
            )
        self.assertEqual(raised.exception.code, ErrorCode.SHAPE_CONTRADICTION)

    def test_memory_budget_includes_live_tensor_evidence(self):
        model = ContractModel.from_dict(dynamic_add_model())
        with self.assertRaises(ContractError) as raised:
            model.prepare(
                {"left": Tensor.arange((8, 3)), "right": Tensor.arange((1, 3))},
                budget_bytes=8,
            )
        self.assertEqual(raised.exception.code, ErrorCode.MEMORY_BUDGET)
        self.assertGreater(raised.exception.details["peak_bytes"], 8)
        self.assertTrue(raised.exception.details["live_tensors"])

    def test_equivalent_request_reuses_plan(self):
        model = ContractModel.from_dict(dynamic_add_model())
        inputs = {"left": Tensor.arange((2, 3)), "right": Tensor.arange((1, 3))}
        first = model.prepare(inputs)
        second = model.prepare(inputs)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.cache_key, second.cache_key)


if __name__ == "__main__":
    unittest.main()

