import unittest

from shapecontract import ContractError, ContractModel, ErrorCode, Tensor
from shapecontract.constraints import (
    ConstraintSystem,
    DimExpr,
    compile_relations,
    parse_dim,
    parse_relations,
    resolve_relation,
    verify_solution,
)
from shapecontract.diagnostics import Fact
from shapecontract.graph import canonical_json, import_model, model_digest
from shapecontract.graph.diff import diff_models
from shapecontract.graph.serializer import model_to_dict


def related_payload():
    return {
        "version": 2,
        "name": "image-mask",
        "inputs": [
            {"name": "image", "shape": ["H", "W", 3], "upper_bounds": {"H": 16, "W": 16}},
            {"name": "mask", "shape": ["M", "N"]},
            {"name": "patch", "shape": ["P", "Q"]},
        ],
        "relations": [
            {
                "id": "same-height",
                "kind": "equal",
                "left": {"input": "image", "axis": 0},
                "right": {"input": "mask", "axis": 0},
            },
            {
                "id": "patch-divides-image",
                "kind": "multiple",
                "left": {"input": "image", "axis": 0},
                "right": {"input": "patch", "axis": 0},
            },
            {
                "id": "patch-width-range",
                "kind": "range",
                "left": {"input": "patch", "axis": 1},
                "lower": 1,
                "upper": 8,
            },
        ],
        "nodes": [
            {"name": "copy", "op": "identity", "inputs": ["mask"], "outputs": ["mcopy"]}
        ],
        "outputs": ["mcopy"],
    }


class RelationImportTests(unittest.TestCase):
    def test_import_preserves_declared_relation_source(self):
        model = import_model(related_payload(), document="seg.json")
        self.assertEqual(len(model.relations), 3)
        for index, relation in enumerate(model.relations):
            self.assertEqual(relation.source.document, "seg.json")
            self.assertEqual(relation.source.path, f"$.relations[{index}]")
        # Axis selectors are retained, not collapsed into anonymous symbols.
        self.assertEqual(model.relations[0].left.to_dict(), {"input": "image", "axis": 0})

    def test_resolved_relations_keep_declaration_text(self):
        model = import_model(related_payload())
        resolved = [resolve_relation(item, _shapes(model)) for item in model.relations]
        self.assertEqual(resolved[0].declaration, "image[0] = mask[0]")
        self.assertEqual(resolved[1].declaration, "image[0] is a multiple of patch[0]")
        self.assertEqual(resolved[2].declaration, "1 <= patch[1] <= 8")

    def test_unknown_selector_input_is_rejected_at_import(self):
        payload = related_payload()
        payload["relations"][0]["right"]["input"] = "ghost"
        with self.assertRaises(ContractError) as raised:
            import_model(payload)
        self.assertEqual(raised.exception.code, ErrorCode.MODEL_FORMAT)
        self.assertIn("ghost", raised.exception.message)

    def test_out_of_range_selector_axis_is_graph_error(self):
        payload = related_payload()
        payload["relations"][0]["right"]["axis"] = 5
        with self.assertRaises(ContractError) as raised:
            ContractModel.from_dict(payload)
        self.assertEqual(raised.exception.code, ErrorCode.GRAPH_INVALID)
        self.assertTrue(raised.exception.facts)
        self.assertEqual(raised.exception.facts[0].source.path, "$.relations[0]")


class RelationBindingTests(unittest.TestCase):
    def test_valid_binding_solves_relations_and_output_shape(self):
        model = ContractModel.from_dict(related_payload())
        inputs = {
            "image": Tensor.arange((4, 4, 3)),
            "mask": Tensor.arange((4, 4)),
            "patch": Tensor.arange((2, 3)),
        }
        result = model.run(inputs)
        self.assertEqual(result.bindings, {"H": 4, "M": 4, "N": 4, "P": 2, "Q": 3, "W": 4})
        self.assertEqual(result.outputs["mcopy"].shape, (4, 4))
        self.assertTrue(model.verify(result, inputs).ok)

    def test_equal_relation_conflict_names_inputs_and_source(self):
        model = ContractModel.from_dict(related_payload())
        with self.assertRaises(ContractError) as raised:
            model.prepare(
                {
                    "image": Tensor.arange((4, 4, 3)),
                    "mask": Tensor.arange((3, 4)),
                    "patch": Tensor.arange((2, 3)),
                }
            )
        error = raised.exception
        self.assertEqual(error.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertIn("same-height", error.message)
        self.assertIn("image[0] = mask[0]", error.message)
        self.assertEqual(
            error.details["relations"][0]["source"], "<memory> ($.relations[0])"
        )
        self.assertEqual(
            error.details["input_extents"],
            {"image": [{"axis": 0, "extent": 4}], "mask": [{"axis": 0, "extent": 3}]},
        )
        self.assertEqual(model.plan_cache_size, 0)

    def test_multiple_relation_conflict_before_plan(self):
        model = ContractModel.from_dict(related_payload())
        with self.assertRaises(ContractError) as raised:
            model.prepare(
                {
                    "image": Tensor.arange((4, 4, 3)),
                    "mask": Tensor.arange((4, 4)),
                    "patch": Tensor.arange((3, 3)),
                }
            )
        error = raised.exception
        self.assertEqual(error.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertIn("patch-divides-image", error.message)
        self.assertEqual(
            error.details["input_extents"],
            {"image": [{"axis": 0, "extent": 4}], "patch": [{"axis": 0, "extent": 3}]},
        )
        self.assertEqual(model.plan_cache_size, 0)

    def test_range_relation_conflict_names_input(self):
        model = ContractModel.from_dict(related_payload())
        with self.assertRaises(ContractError) as raised:
            model.prepare(
                {
                    "image": Tensor.arange((4, 4, 3)),
                    "mask": Tensor.arange((4, 4)),
                    "patch": Tensor.arange((2, 12)),
                }
            )
        error = raised.exception
        self.assertEqual(error.code, ErrorCode.SHAPE_CONTRADICTION)
        self.assertIn("patch-width-range", error.message)
        self.assertEqual(error.details["input_extents"], {"patch": [{"axis": 1, "extent": 12}]})

    def test_mismatched_symbol_names_still_align_through_declaration(self):
        # image and mask would not share a symbol by name; the declared relation
        # is what forces their heights together.
        model = ContractModel.from_dict(related_payload())
        result = model.prepare(
            {
                "image": Tensor.arange((4, 4, 3)),
                "mask": Tensor.arange((4, 5)),
                "patch": Tensor.arange((2, 3)),
            }
        )
        self.assertEqual(result.bound.bindings["H"], 4)
        self.assertEqual(result.bound.bindings["M"], 4)


class RelationSerializationTests(unittest.TestCase):
    def test_digest_ignores_document_but_keeps_relations(self):
        first = import_model(related_payload(), document="one.json")
        second = import_model(related_payload(), document="two.json")
        self.assertEqual(model_digest(first), model_digest(second))
        self.assertIn('"relations"', canonical_json(first))

    def test_roundtrip_through_serializer_preserves_relations(self):
        model = import_model(related_payload())
        rebuilt = import_model(model_to_dict(model, include_sources=True))
        self.assertEqual(
            [(item.relation_id, item.kind) for item in rebuilt.relations],
            [(item.relation_id, item.kind) for item in model.relations],
        )
        self.assertEqual(rebuilt.relations[0].left.to_dict(), {"input": "image", "axis": 0})

    def test_diff_treats_relation_change_as_identity_change(self):
        changed = related_payload()
        changed["relations"] = changed["relations"][:2]
        difference = diff_models(import_model(related_payload()), import_model(changed))
        self.assertTrue(difference.invalidates_plans)
        owners = difference.by_owner()
        self.assertIn("relation:patch-width-range", owners)


class RelationSolverTests(unittest.TestCase):
    def test_compile_relations_reports_independent_solution(self):
        system = ConstraintSystem()
        relations = parse_relations(
            [
                {"id": "pair", "kind": "equal", "left": {"input": "a", "axis": 0}, "right": {"input": "b", "axis": 0}},
                {"id": "pair-multiple", "kind": "multiple", "left": {"input": "a", "axis": 0}, "right": 2},
            ]
        )
        shapes = {"a": (DimExpr.symbol("A"),), "b": (DimExpr.symbol("B"),)}
        resolved = compile_relations(system, relations, shapes=shapes)
        result = system.solve({"A": 4})
        self.assertEqual(result.bindings["B"], 4)
        self.assertEqual(verify_solution(system, result), ())
        self.assertEqual([item.relation_id for item in resolved], ["pair", "pair-multiple"])

    def test_multiple_of_zero_only_admits_zero(self):
        system = ConstraintSystem()
        system.add_multiple("A", 0, Fact("m", "A must be a multiple of zero"))
        self.assertEqual(system.solve({"A": 0}).bindings["A"], 0)
        with self.assertRaises(ContractError):
            system.solve({"A": 3})


def _shapes(model):
    return {
        spec.name: tuple(parse_dim(dimension) for dimension in spec.shape)
        for spec in model.inputs
    }


if __name__ == "__main__":
    unittest.main()
