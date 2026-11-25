import unittest

from shapecontract import ContractModel, Tensor


class OperatorTests(unittest.TestCase):
    def run_model(self, inputs, nodes, outputs):
        payload = {
            "version": 2,
            "name": "operators",
            "inputs": [
                {"name": name, "shape": list(tensor.shape), "dtype": tensor.dtype}
                for name, tensor in inputs.items()
            ],
            "nodes": nodes,
            "outputs": outputs,
        }
        return ContractModel.from_dict(payload).run(inputs).outputs

    def test_batched_matmul_matches_manual_result(self):
        outputs = self.run_model(
            {
                "x": Tensor.from_nested([[[1, 2, 3], [4, 5, 6]], [[2, 0, 1], [1, 1, 1]]]),
                "w": Tensor.from_nested([[[1, 0], [0, 1], [1, 1]]]),
            },
            [{"name": "mm", "op": "matmul", "inputs": ["x", "w"], "outputs": ["y"]}],
            ["y"],
        )
        self.assertEqual(outputs["y"].to_nested(), [[[4, 5], [10, 11]], [[3, 1], [2, 2]]])

    def test_transpose_concat_reduce_and_slice(self):
        outputs = self.run_model(
            {"a": Tensor.from_nested([[1, 2], [3, 4]]), "b": Tensor.from_nested([[5, 6], [7, 8]])},
            [
                {"name": "ta", "op": "transpose", "inputs": ["a"], "outputs": ["ta"], "attrs": {"perm": [1, 0]}},
                {"name": "join", "op": "concat", "inputs": ["ta", "b"], "outputs": ["joined"], "attrs": {"axis": 0}},
                {"name": "cut", "op": "slice", "inputs": ["joined"], "outputs": ["cut"], "attrs": {"axis": 0, "start": 1, "stop": 4}},
                {"name": "sum", "op": "reduce_sum", "inputs": ["cut"], "outputs": ["out"], "attrs": {"axes": [0]}},
            ],
            ["out"],
        )
        self.assertEqual(outputs["out"].to_nested(), [14, 18])

    def test_reshape_aliases_buffer_after_producer(self):
        inputs = {"x": Tensor.from_nested([[1, 2], [3, 4]])}
        payload = {
            "version": 2,
            "inputs": [{"name": "x", "shape": [2, 2]}],
            "nodes": [
                {"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["copy"]},
                {"name": "flat", "op": "reshape", "inputs": ["copy"], "outputs": ["flat"], "attrs": {"shape": [4]}},
            ],
            "outputs": ["flat"],
        }
        result = ContractModel.from_dict(payload).run(inputs)
        self.assertEqual(result.outputs["flat"].shape, (4,))
        self.assertEqual(result.plan.buffer_for("copy"), result.plan.buffer_for("flat"))


if __name__ == "__main__":
    unittest.main()

