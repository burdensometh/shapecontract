"""Acceptance tests for the v1 implicit-axis -> explicit-axis migration.

These tests pin the task contract:

* legacy v1 documents stay readable through the normal entry points;
* signed (negative) axes are preserved by migration and resolved against the
  operator's own input rank -- never rewritten with the model input rank;
* normalized nodes keep their original JSON locations and migration errors
  point at the exact legacy field;
* equivalent v1 and v2 transpose/concat/reduce graphs agree on shapes and
  values;
* re-saving a migrated model emits only the version-2 protocol.
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from shapecontract import ContractError, ContractModel, ErrorCode, Tensor
from shapecontract.graph import dump_v1, import_model, migrate_v1, migrate_v1_file, write_model

ROOT = Path(__file__).resolve().parents[1]


def positive_axis_v1():
    return {
        "version": 1,
        "name": "axis-parity-v1",
        "inputs": [["a", [2, 2]], ["b", [2, 2]]],
        "nodes": [
            {"name": "ta", "op": "transpose", "inputs": ["a"], "output": "ta",
             "attrs": {"perm": [1, 0]}},
            {"name": "join", "op": "concat", "inputs": ["ta", "b"], "output": "joined",
             "attrs": {"axis": 0}},
            {"name": "sum", "op": "reduce_sum", "inputs": ["joined"], "output": "out",
             "attrs": {"axes": [0]}},
        ],
        "outputs": [2],
    }


def positive_axis_v2():
    return {
        "version": 2,
        "name": "axis-parity-v2",
        "inputs": [
            {"name": "a", "shape": [2, 2]},
            {"name": "b", "shape": [2, 2]},
        ],
        "nodes": [
            {"name": "ta", "op": "transpose", "inputs": ["a"], "outputs": ["ta"],
             "attrs": {"perm": [1, 0]}},
            {"name": "join", "op": "concat", "inputs": ["ta", "b"], "outputs": ["joined"],
             "attrs": {"axis": 0}},
            {"name": "sum", "op": "reduce_sum", "inputs": ["joined"], "outputs": ["out"],
             "attrs": {"axes": [0]}},
        ],
        "outputs": ["out"],
    }


def negative_axis_graph(version):
    nodes = [
        {"name": "ta", "op": "transpose", "inputs": ["x"],
         "attrs": {"perm": [-1, -2]},
         **({"output": "ta"} if version == 1 else {"outputs": ["ta"]})},
        {"name": "join", "op": "concat", "inputs": ["ta", "b"],
         "attrs": {"axis": -1},
         **({"output": "joined"} if version == 1 else {"outputs": ["joined"]})},
        {"name": "sum", "op": "reduce_sum", "inputs": ["joined"],
         "attrs": {"axes": [-1]},
         **({"output": "out"} if version == 1 else {"outputs": ["out"]})},
    ]
    if version == 1:
        return {
            "version": 1, "name": "negative-v1",
            "inputs": [["x", [2, 3]], ["b", [3, 2]]],
            "nodes": nodes, "outputs": [2],
        }
    return {
        "version": 2, "name": "negative-v2",
        "inputs": [
            {"name": "x", "shape": [2, 3]},
            {"name": "b", "shape": [3, 2]},
        ],
        "nodes": nodes, "outputs": ["out"],
    }


class AxisMigrationParityTests(unittest.TestCase):
    def test_positive_transpose_concat_reduce_parity(self):
        inputs = {
            "a": Tensor.from_nested([[1, 2], [3, 4]]),
            "b": Tensor.from_nested([[5, 6], [7, 8]]),
        }
        v1 = ContractModel.from_dict(positive_axis_v1(), document="old.json")
        v2 = ContractModel.from_dict(positive_axis_v2(), document="new.json")
        self.assertTrue(v1.audit.ok, [i.message for i in v1.audit.issues])
        r1 = v1.run(inputs)
        r2 = v2.run(inputs)
        self.assertEqual(r1.outputs["out"].shape, (2,))
        self.assertEqual(r2.outputs["out"].shape, (2,))
        self.assertEqual(r1.outputs["out"].data, r2.outputs["out"].data)
        self.assertEqual(r1.outputs["out"].data, (15, 21))

    def test_negative_axes_have_identical_semantics(self):
        inputs = {
            "x": Tensor.arange((2, 3)),
            "b": Tensor.from_nested([[10, 11], [20, 21], [30, 31]]),
        }
        r1 = ContractModel.from_dict(negative_axis_graph(1)).run(inputs)
        r2 = ContractModel.from_dict(negative_axis_graph(2)).run(inputs)
        self.assertEqual(r1.outputs["out"].shape, (3,))
        self.assertEqual(r2.outputs["out"].shape, (3,))
        self.assertEqual(r1.outputs["out"].data, r2.outputs["out"].data)
        self.assertEqual(r1.outputs["out"].data, (24, 46, 68))

    def test_negative_axis_resolves_against_operator_input_rank(self):
        # Model input x has rank 2; the reduce node consumes a rank-1 reshape
        # output.  An import-time rewrite against the model rank would turn
        # -1 into 1 and fail for the rank-1 reduce input.
        rank_trap = {
            "version": 1, "name": "rank-trap",
            "inputs": [["x", [2, 3]]],
            "nodes": [
                {"name": "flat", "op": "reshape", "inputs": ["x"], "output": "flat",
                 "attrs": {"shape": [6]}},
                {"name": "sum", "op": "reduce_sum", "inputs": ["flat"], "output": "out",
                 "attrs": {"axes": [-1]}},
            ],
            "outputs": [1],
        }
        model = ContractModel.from_dict(rank_trap, document="trap.json")
        result = model.run({"x": Tensor.arange((2, 3))})
        self.assertEqual(result.outputs["out"].shape, ())
        self.assertEqual(result.outputs["out"].data, (15,))
        # Migration must not have rewritten the signed axis.
        self.assertEqual(model.model.nodes[1].attrs["axes"], [-1])

        # And a rank-3 reduce input produced by matmul with rank-2 model inputs.
        matmul_trap = {
            "version": 1, "name": "matmul-rank-trap",
            "inputs": [["x", [2, 2, 3]], ["w", [1, 3, 2]]],
            "nodes": [
                {"name": "mm", "op": "matmul", "inputs": ["x", "w"], "output": "proj", "attrs": {}},
                {"name": "sum", "op": "reduce_sum", "inputs": ["proj"], "output": "out",
                 "attrs": {"axes": [-1]}},
            ],
            "outputs": [1],
        }
        result = ContractModel.from_dict(matmul_trap).run({
            "x": Tensor.arange((2, 2, 3)),
            "w": Tensor.from_nested([[[1, 0], [0, 1], [1, 1]]]),
        })
        self.assertEqual(result.outputs["out"].shape, (2, 2))
        self.assertEqual(result.outputs["out"].data, (5, 17, 29, 41))


class MigrationProvenanceTests(unittest.TestCase):
    def test_migration_preserves_signed_values_and_report_paths(self):
        result = migrate_v1(negative_axis_graph(1), document="legacy-axis.json")
        payload = result.payload
        self.assertEqual(payload["version"], 2)
        by_name = {node["name"]: node for node in payload["nodes"]}
        self.assertEqual(by_name["ta"]["attrs"]["perm"], [-1, -2])
        self.assertEqual(by_name["join"]["attrs"]["axis"], -1)
        self.assertEqual(by_name["sum"]["attrs"]["axes"], [-1])

        report = result.report
        self.assertEqual(
            [origin.source_path for origin in report.nodes],
            ["$.nodes[0]", "$.nodes[1]", "$.nodes[2]"],
        )
        self.assertEqual(report.nodes[2].field_paths["axes"], "$.nodes[2].attrs.axes")
        source = report.field_source(2, "axes")
        self.assertIsNotNone(source)
        self.assertEqual(source.document, "legacy-axis.json")
        self.assertEqual(source.path, "$.nodes[2].attrs.axes")
        self.assertIn("$.nodes[2].attrs.axes", source.render())

    def test_imported_nodes_keep_original_json_locations(self):
        model = import_model(positive_axis_v1(), document="old.json")
        self.assertEqual(model.version, 2)
        self.assertEqual(model.nodes[0].source.path, "$.nodes[0]")
        self.assertEqual(model.nodes[2].source.document, "old.json")
        self.assertEqual(model.inputs[0].source.path, "$.inputs[0]")
        self.assertEqual(model.metadata["upgraded_from"], 1)
        # No migration bookkeeping leaks into protocol attrs.
        for node in model.nodes:
            self.assertNotIn("legacy_path", node.attrs)

    def test_migration_result_accepts_mapping_access(self):
        result = migrate_v1(positive_axis_v1())
        self.assertEqual(result["version"], 2)
        self.assertEqual(result.get("name"), "axis-parity-v1")
        self.assertEqual(len(result["nodes"]), 3)
        self.assertEqual(dict(result)["outputs"], ["out"])

    def test_migration_failures_locate_the_old_field(self):
        mutations = [
            ("bad axes type", lambda p: p["nodes"][2]["attrs"].update({"axes": "last"}),
             "$.nodes[2].attrs.axes"),
            ("bad axes element", lambda p: p["nodes"][2]["attrs"]["axes"].__setitem__(0, "x"),
             "$.nodes[2].attrs.axes[0]"),
            ("bad concat axis", lambda p: p["nodes"][1]["attrs"].update({"axis": -1.5}),
             "$.nodes[1].attrs.axis"),
            ("bool perm element", lambda p: p["nodes"][0]["attrs"]["perm"].__setitem__(1, True),
             "$.nodes[0].attrs.perm[1]"),
            ("empty perm", lambda p: p["nodes"][0]["attrs"].update({"perm": []}),
             "$.nodes[0].attrs.perm"),
            ("missing reduce axes", lambda p: p["nodes"][2]["attrs"].pop("axes"),
             "$.nodes[2].attrs.axes"),
            ("bad input pair", lambda p: p["inputs"].__setitem__(0, ["x"]),
             "$.inputs[0]"),
            ("output index out of range", lambda p: p["outputs"].__setitem__(0, 9),
             "$.outputs[0]"),
        ]
        for label, mutate, expected_path in mutations:
            with self.subTest(label=label):
                payload = copy.deepcopy(positive_axis_v1())
                mutate(payload)
                with self.assertRaises(ContractError) as raised:
                    migrate_v1(payload, document="broken-old.json")
                error = raised.exception
                self.assertEqual(error.code, ErrorCode.MODEL_FORMAT)
                paths = [fact.source.path for fact in error.facts if fact.source is not None]
                self.assertIn(expected_path, paths)
                self.assertEqual(error.details["field_path"], expected_path)
                rendered = "\n".join(fact.source.render() for fact in error.facts if fact.source)
                self.assertIn(expected_path, rendered)


class ResaveProtocolTests(unittest.TestCase):
    def test_resave_emits_only_v2_and_round_trips(self):
        inputs = {
            "a": Tensor.from_nested([[1, 2], [3, 4]]),
            "b": Tensor.from_nested([[5, 6], [7, 8]]),
        }
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old_path = directory / "legacy-axis.json"
            dump_v1(positive_axis_v1(), old_path)
            raw_old = json.loads(old_path.read_text(encoding="utf-8"))
            self.assertEqual(raw_old["version"], 1)
            self.assertIsInstance(raw_old["inputs"][0], list)

            model = ContractModel.from_path(old_path)
            self.assertTrue(model.audit.ok, [i.message for i in model.audit.issues])
            original = model.run(inputs)

            new_path = directory / "resaved.json"
            write_model(model.model, new_path)
            text = new_path.read_text(encoding="utf-8")
            raw_new = json.loads(text)

            self.assertEqual(raw_new["version"], 2)
            self.assertNotIn("legacy_path", text)
            self.assertNotIn("legacy_", text)
            self.assertTrue(all(isinstance(item, dict) for item in raw_new["inputs"]))
            self.assertTrue(all(isinstance(item["shape"], list) for item in raw_new["inputs"]))
            self.assertTrue(all(isinstance(name, str) for name in raw_new["outputs"]))
            self.assertTrue(all(isinstance(node["outputs"], list) for node in raw_new["nodes"]))
            self.assertEqual(raw_new["nodes"][1]["attrs"]["axis"], 0)
            self.assertEqual(raw_new["nodes"][2]["attrs"]["axes"], [0])

            resaved = ContractModel.from_path(new_path)
            self.assertTrue(resaved.audit.ok)
            again = resaved.run(inputs)
            self.assertEqual(again.outputs["out"].shape, original.outputs["out"].shape)
            self.assertEqual(again.outputs["out"].data, original.outputs["out"].data)
            self.assertEqual(again.outputs["out"].data, (15, 21))

    def test_migrate_v1_file_writes_clean_v2(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "old.json"
            target = directory / "new.json"
            source.write_text(json.dumps(negative_axis_graph(1)), encoding="utf-8")
            result = migrate_v1_file(source, target)
            raw = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(raw["version"], 2)
            self.assertEqual(raw["nodes"][2]["attrs"]["axes"], [-1])
            self.assertNotIn("legacy_path", target.read_text(encoding="utf-8"))
            self.assertEqual(result.report.document, str(source))
            # The migrated file is directly executable.
            model = ContractModel.from_path(target)
            output = model.run({
                "x": Tensor.arange((2, 3)),
                "b": Tensor.from_nested([[10, 11], [20, 21], [30, 31]]),
            })
            self.assertEqual(output.outputs["out"].data, (24, 46, 68))

    def test_legacy_singular_reduce_axis_is_promoted_to_explicit_axes(self):
        payload = {
            "version": 1, "name": "singular",
            "inputs": [["x", [2, 3]]],
            "nodes": [
                {"name": "sum", "op": "reduce_sum", "inputs": ["x"], "output": "out",
                 "attrs": {"axis": -1}},
            ],
            "outputs": [0],
        }
        result = migrate_v1(payload, document="singular.json")
        self.assertEqual(result.payload["nodes"][0]["attrs"], {"axes": [-1]})
        self.assertEqual(result.report.nodes[0].field_paths["axes"], "$.nodes[0].attrs.axis")
        model = ContractModel.from_dict(payload)
        output = model.run({"x": Tensor.arange((2, 3))})
        self.assertEqual(output.outputs["out"].shape, (2,))
        self.assertEqual(output.outputs["out"].data, (3, 12))

    def test_bundled_v1_example_remains_readable(self):
        path = ROOT / "examples" / "model-v1.json"
        self.assertTrue(path.exists())
        model = ContractModel.from_path(path)
        self.assertTrue(model.audit.ok, [i.message for i in model.audit.issues])
        result = model.run({
            "x": Tensor.arange((2, 3)),
            "bias": Tensor.from_nested([10, 20, 30]),
        })
        self.assertEqual(result.outputs["y"].data, (10, 21, 32, 13, 24, 35))


if __name__ == "__main__":
    unittest.main()
