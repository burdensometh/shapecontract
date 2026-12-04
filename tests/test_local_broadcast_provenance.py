"""Regression tests for provenance-bearing broadcast diagnostics.

These tests exercise the contract described by the SC-T10 task:
broadcast constraints carry node / axis / both-side tensor sources, the
provenance survives shape propagation and solver reduction, multiple
simultaneous failures yield a stable minimal explaining set, and legal
``1`` expansions / equal dimensions are never listed as causes.
"""

from __future__ import annotations

import json
import unittest

from shapecontract import ContractError, ContractModel, Tensor
from shapecontract.constraints import (
    BroadcastProvenance,
    BroadcastSide,
    ConstraintSystem,
    broadcast_conflict_core,
    broadcast_conflicts,
    select_facts,
)
from shapecontract.diagnostics import DiagnosticEnvelope, Fact, render_text


def symbolic_multi_model():
    return {
        "version": 2,
        "name": "broadcast-provenance",
        "inputs": [
            {"name": "x", "shape": ["B", "W"]},
            {"name": "a", "shape": [3]},
            {"name": "b", "shape": [4]},
            {"name": "keep", "shape": [2]},
        ],
        "nodes": [
            {"name": "n1", "op": "add", "inputs": ["x", "a"], "outputs": ["z1"]},
            {"name": "n2", "op": "add", "inputs": ["x", "b"], "outputs": ["z2"]},
            {"name": "n3", "op": "add", "inputs": ["keep", "keep"], "outputs": ["z3"]},
        ],
        "outputs": ["z1", "z2", "z3"],
    }


class BroadcastProvenanceTests(unittest.TestCase):
    def test_single_failure_carries_node_axis_and_both_sources(self):
        payload = {
            "version": 2,
            "name": "single",
            "inputs": [
                {"name": "x", "shape": ["B", "W"]},
                {"name": "y", "shape": [3]},
            ],
            "nodes": [
                {"name": "mix", "op": "add", "inputs": ["x", "y"], "outputs": ["z"]}
            ],
            "outputs": ["z"],
        }
        model = ContractModel.from_dict(payload)
        with self.assertRaises(ContractError) as raised:
            model.prepare({"x": Tensor.arange((5, 7)), "y": Tensor.arange((3,))})
        error = raised.exception

        # The product code and the pre-allocation bind stage are unchanged.
        self.assertEqual(error.code.value, "SC2001")
        self.assertEqual(error.stage, "bind")
        self.assertEqual(model.plan_cache_size, 0)

        # The human message names the operator, axis and both tensor sides
        # together with the concrete extents instead of bare integers.
        self.assertIn("mix", error.message)
        self.assertIn("axis 1", error.message)
        self.assertIn("x[axis 1]", error.message)
        self.assertIn("y[axis 0]", error.message)
        self.assertIn("7", error.message)
        self.assertIn("3", error.message)

        fact = next(f for f in error.facts if f.fact_id == "node:mix:broadcast:1")
        self.assertEqual(fact.owner, "mix")
        self.assertIsNotNone(fact.source)
        self.assertEqual(fact.source.path, "$.nodes[0]")
        self.assertIsNotNone(fact.provenance)

        # The compiled constraint itself carries the structured record.
        broadcast = next(
            item for item in model.inference.constraints.broadcasts
            if item.fact.fact_id == "node:mix:broadcast:1"
        )
        origin = broadcast.origin
        self.assertIsNotNone(origin)
        self.assertEqual(origin.node, "mix")
        self.assertEqual(origin.op, "add")
        self.assertEqual(origin.axis, 1)
        self.assertIs(broadcast.provenance, origin)
        self.assertEqual(origin.left.tensor, "x")
        self.assertEqual(origin.left.axis, 1)
        self.assertEqual(origin.left.expression, "W")
        self.assertEqual(origin.left.producer, "<input>")
        self.assertEqual(origin.right.tensor, "y")
        self.assertEqual(origin.right.axis, 0)
        self.assertEqual(origin.right.expression, "3")

        # Structured details and the envelope conflict section agree.
        self.assertEqual(error.details["conflict_kind"], "broadcast")
        conditions = error.details["broadcast_conflicts"]
        self.assertEqual(len(conditions), 1)
        condition = conditions[0]
        self.assertEqual(condition["fact_id"], "node:mix:broadcast:1")
        self.assertEqual(condition["node"], "mix")
        self.assertEqual(condition["axis"], 1)
        self.assertEqual(condition["left_tensor"], "x")
        self.assertEqual(condition["left_axis"], 1)
        self.assertEqual(condition["right_tensor"], "y")
        self.assertEqual(condition["right_axis"], 0)
        self.assertEqual((condition["left_value"], condition["right_value"]), (7, 3))
        self.assertEqual(error.conflict["kind"], "broadcast")
        self.assertEqual(error.conflict["count"], 1)

        envelope = DiagnosticEnvelope.from_error(error)
        payload_dict = envelope.to_dict()
        self.assertEqual(payload_dict["code"], "SC2001")
        self.assertEqual(payload_dict["stage"], "bind")
        self.assertIn("conflict", payload_dict)
        envelope_fact = next(f for f in envelope.facts if f.fact_id == "node:mix:broadcast:1")
        self.assertEqual(
            envelope_fact.extensions["provenance"]["node"], "mix"
        )
        rendered = render_text(envelope)
        self.assertIn("node 'mix' add axis 1", rendered)
        self.assertIn("x[axis 1] (W=7)", rendered)
        self.assertIn("y[axis 0] extent 3", rendered)

        # Envelope JSON round-trip preserves the provenance extensions.
        reparsed = DiagnosticEnvelope.parse(json.loads(envelope.to_json()))
        re_payload = reparsed.to_dict()
        re_fact = next(f for f in re_payload["facts"] if f["id"] == "node:mix:broadcast:1")
        self.assertEqual(re_fact["provenance"]["left"]["tensor"], "x")

        # The v1 view keeps the stable code/stage and classic fact shape.
        v1 = envelope.as_v1_view()
        self.assertEqual(v1["code"], "SC2001")
        self.assertEqual(v1["stage"], "bind")
        v1_fact = next(f for f in v1["facts"] if f["id"] == "node:mix:broadcast:1")
        self.assertEqual(set(v1_fact), {"id", "message", "owner", "source"})

    def test_multiple_failures_give_stable_minimal_set(self):
        model = ContractModel.from_dict(symbolic_multi_model())
        request = {
            "x": Tensor.arange((5, 7)),
            "a": Tensor.arange((3,)),
            "b": Tensor.arange((4,)),
            "keep": Tensor.arange((2,)),
        }
        with self.assertRaises(ContractError) as raised:
            model.prepare(request)
        error = raised.exception

        condition_ids = [c["fact_id"] for c in error.details["broadcast_conflicts"]]
        self.assertEqual(
            condition_ids,
            ["node:n1:broadcast:1", "node:n2:broadcast:1"],
        )
        # Exactly the two failed axis facts plus the shared request binding
        # that determines the symbolic W extent.
        self.assertEqual(
            sorted(fact.fact_id for fact in error.facts),
            [
                "node:n1:broadcast:1",
                "node:n2:broadcast:1",
                "request:x:axis:1",
            ],
        )
        self.assertEqual(
            error.details["minimal_fact_ids"],
            [
                "node:n1:broadcast:1",
                "node:n2:broadcast:1",
                "request:x:axis:1",
            ],
        )
        # Legal axes are not promoted to causes: B-vs-leading-1 at axis 0 and
        # the equal keep/keep dimension.
        fact_ids = {fact.fact_id for fact in error.facts}
        self.assertNotIn("node:n1:broadcast:0", fact_ids)
        self.assertNotIn("node:n2:broadcast:0", fact_ids)
        self.assertNotIn("node:n3:broadcast:0", fact_ids)
        self.assertNotIn("request:x:axis:0", fact_ids)

        # Repeated serialization is byte-stable.
        first = DiagnosticEnvelope.from_error(error).to_json()
        with self.assertRaises(ContractError) as second_raised:
            model.prepare(request)
        second = DiagnosticEnvelope.from_error(second_raised.exception).to_json()
        self.assertEqual(first, second)

        rendered = render_text(DiagnosticEnvelope.from_error(error))
        self.assertIn("broadcast conflicts (2)", rendered)
        self.assertIn("node:n1:broadcast:1", rendered)
        self.assertIn("node:n2:broadcast:1", rendered)

    def test_ordering_is_stable_when_node_declaration_order_changes(self):
        payload = symbolic_multi_model()
        payload["nodes"] = list(reversed(payload["nodes"]))
        model = ContractModel.from_dict(payload)
        with self.assertRaises(ContractError) as raised:
            model.prepare(
                {
                    "x": Tensor.arange((5, 7)),
                    "a": Tensor.arange((3,)),
                    "b": Tensor.arange((4,)),
                    "keep": Tensor.arange((2,)),
                }
            )
        ids = [c["fact_id"] for c in raised.exception.details["broadcast_conflicts"]]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(ids, ["node:n1:broadcast:1", "node:n2:broadcast:1"])

    def test_legal_unit_expansions_and_equal_dims_never_conflict(self):
        payload = {
            "version": 2,
            "name": "legal",
            "inputs": [
                {"name": "x", "shape": ["B", 4, 5]},
                {"name": "y", "shape": [1, 5]},
                {"name": "z", "shape": [4, 1]},
            ],
            "nodes": [
                {"name": "n1", "op": "add", "inputs": ["x", "y"], "outputs": ["a"]},
                {"name": "n2", "op": "mul", "inputs": ["a", "z"], "outputs": ["out"]},
            ],
            "outputs": ["out"],
        }
        model = ContractModel.from_dict(payload)
        result = model.run(
            {
                "x": Tensor.arange((2, 4, 5)),
                "y": Tensor.arange((1, 5)),
                "z": Tensor.arange((4, 1)),
            }
        )
        self.assertEqual(result.outputs["out"].shape, (2, 4, 5))
        report = broadcast_conflicts(model.inference.constraints, result.bindings)
        self.assertEqual(report.violations, ())

        # A single bad sibling axis is reported alone; the legal leading unit
        # axis of the same node is not part of the violation set.
        sibling = {
            "version": 2,
            "name": "sibling",
            "inputs": [
                {"name": "x", "shape": ["B", 4]},
                {"name": "y", "shape": [3]},
            ],
            "nodes": [
                {"name": "add", "op": "add", "inputs": ["x", "y"], "outputs": ["z"]}
            ],
            "outputs": ["z"],
        }
        sibling_model = ContractModel.from_dict(sibling)
        report = broadcast_conflicts(sibling_model.inference.constraints, {"B": 5})
        self.assertEqual([v.axis for v in report.violations], [1])
        self.assertEqual([v.fact_id for v in report.violations], ["node:add:broadcast:1"])

    def test_propagation_trace_survives_transpose(self):
        payload = {
            "version": 2,
            "name": "transpose-trace",
            "inputs": [{"name": "x", "shape": ["B", "W"]}, {"name": "y", "shape": [3]}],
            "nodes": [
                {
                    "name": "t",
                    "op": "transpose",
                    "inputs": ["x"],
                    "outputs": ["xt"],
                    "attrs": {"perm": [1, 0]},
                },
                {"name": "add", "op": "add", "inputs": ["xt", "y"], "outputs": ["z"]},
            ],
            "outputs": ["z"],
        }
        model = ContractModel.from_dict(payload)
        with self.assertRaises(ContractError) as raised:
            model.prepare({"x": Tensor.arange((5, 7)), "y": Tensor.arange((3,))})
        condition = raised.exception.details["broadcast_conflicts"][0]
        self.assertEqual(condition["left_tensor"], "xt")
        trace = condition["left"]["trace"]
        self.assertEqual(
            [(link["tensor"], link["axis"], link["rule"], link["node"]) for link in trace],
            [
                ("xt", 1, "broadcast", "add"),
                ("x", 0, "transpose-permutation", "t"),
            ],
        )
        message = raised.exception.message
        self.assertIn("xt[axis 1]", message)
        self.assertIn("x[axis 0]", message)
        self.assertIn("transpose-permutation", message)

    def test_propagation_trace_survives_reshape_fan_out(self):
        payload = {
            "version": 2,
            "name": "reshape-trace",
            "inputs": [{"name": "x", "shape": [12]}, {"name": "y", "shape": [5]}],
            "nodes": [
                {
                    "name": "flat",
                    "op": "reshape",
                    "inputs": ["x"],
                    "outputs": ["flat"],
                    "attrs": {"shape": [3, 4]},
                },
                {"name": "add", "op": "add", "inputs": ["flat", "y"], "outputs": ["z"]},
            ],
            "outputs": ["z"],
        }
        model = ContractModel.from_dict(payload)
        with self.assertRaises(ContractError) as raised:
            model.prepare({"x": Tensor.arange((12,)), "y": Tensor.arange((5,))})
        condition = raised.exception.details["broadcast_conflicts"][0]
        self.assertEqual(condition["fact_id"], "node:add:broadcast:1")
        trace = condition["left"]["trace"]
        self.assertIn(
            ("x", 0, "reshape-element-product", "flat"),
            [(link["tensor"], link["axis"], link["rule"], link["node"]) for link in trace],
        )

    def test_direct_constraint_api_and_reduction_preserve_provenance(self):
        left = BroadcastSide("x", 0, "A", "<input>")
        right = BroadcastSide("y", 0, "B", "<input>")
        origin = BroadcastProvenance("op", "add", 0, left, right)
        system = ConstraintSystem()
        system.add_broadcast(
            "A",
            "B",
            Fact("bc:1", "axes", owner="op", data={"provenance": origin.to_dict()}),
            origin,
        )
        report = broadcast_conflicts(system, {"A": 2, "B": 3})
        self.assertEqual(report.condition_ids, ("bc:1",))
        self.assertEqual(report.violations[0].provenance.node, "op")
        self.assertEqual(report.to_dict()["kind"], "broadcast")

        core = broadcast_conflict_core(system, {"A": 2, "B": 3})
        self.assertIsNotNone(core)
        self.assertEqual(core.condition_ids, ("bc:1",))

        cloned = system.clone()
        self.assertEqual(cloned.broadcasts[0].provenance.node, "op")
        selected = select_facts(system, ["bc:1"])
        self.assertEqual(selected.broadcasts[0].origin.node, "op")

        # The provenance keyword alias and the legacy bare-Fact call keep
        # working for the declarative relation protocol and direct users.
        aliased = ConstraintSystem()
        aliased.add_broadcast(
            "A", "B", Fact("bc:2", "axes"), provenance=BroadcastProvenance(
                "op2", "mul", 0, left, right
            )
        )
        self.assertEqual(aliased.broadcasts[0].provenance.node, "op2")

        bare = ConstraintSystem()
        bare.add_broadcast("A", "B", Fact("bc:3", "axes must broadcast"))
        with self.assertRaises(ContractError) as raised:
            bare.solve({"A": 2, "B": 3})
        self.assertEqual(raised.exception.code.value, "SC2001")
        self.assertIn("dimensions 2 and 3 cannot broadcast", raised.exception.message)

    def test_batch_outcome_carries_broadcast_report(self):
        from shapecontract.runtime import BatchRequest, BatchRunner, BatchState

        model = ContractModel.from_dict(symbolic_multi_model())
        outcome = BatchRunner(model, workers=1).run(
            [
                BatchRequest(
                    "bad",
                    {
                        "x": Tensor.arange((5, 7)),
                        "a": Tensor.arange((3,)),
                        "b": Tensor.arange((4,)),
                        "keep": Tensor.arange((2,)),
                    },
                )
            ]
        ).by_id()["bad"]
        self.assertEqual(outcome.state, BatchState.FAILED)
        assert outcome.error is not None
        self.assertEqual(outcome.error.details["conflict_kind"], "broadcast")
        self.assertEqual(len(outcome.error.details["broadcast_conflicts"]), 2)


if __name__ == "__main__":
    unittest.main()
