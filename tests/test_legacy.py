import json
import tempfile
import unittest
from pathlib import Path

from shapecontract import ContractModel, Tensor
from shapecontract.graph import dump_v1


class LegacyTests(unittest.TestCase):
    def test_real_v1_writer_round_trip_and_execution(self):
        legacy = {
            "name": "legacy-bias",
            "inputs": [("x", [2, 3]), ("bias", [3])],
            "nodes": [
                {"name": "biased", "op": "add", "inputs": ["x", "bias"], "output": "y", "attrs": {}}
            ],
            "outputs": [0],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            dump_v1(legacy, path)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["version"], 1)
            model = ContractModel.from_path(path)
            result = model.run({"x": Tensor.arange((2, 3)), "bias": Tensor.from_nested([10, 20, 30])})
        self.assertEqual(result.outputs["y"].data, (10, 21, 32, 13, 24, 35))
        self.assertEqual(model.model.metadata["upgraded_from"], 1)


if __name__ == "__main__":
    unittest.main()

