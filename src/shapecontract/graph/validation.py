"""Static graph audit independent of symbolic shape inference.

Import validation deliberately stops at structural problems.  This module adds
an explicit audit API for deployments that want to list every protocol and
operator-contract issue before compiling the graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Iterable, Mapping

from .model import Model, Node, SourceRef


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class GraphIssue:
    code: str
    severity: Severity
    message: str
    owner: str
    source: SourceRef | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "owner": self.owner,
            "source": None if self.source is None else self.source.render(),
        }


@dataclass(frozen=True, slots=True)
class AuditResult:
    issues: tuple[GraphIssue, ...]
    tensor_consumers: Mapping[str, tuple[str, ...]]
    unreachable_nodes: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not any(issue.severity == Severity.ERROR for issue in self.issues)

    def errors(self) -> tuple[GraphIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == Severity.ERROR)


@dataclass(frozen=True, slots=True)
class OperatorContract:
    minimum_inputs: int
    maximum_inputs: int | None
    required_attrs: frozenset[str] = frozenset()
    optional_attrs: frozenset[str] = frozenset()
    validator: Callable[[Node], Iterable[str]] | None = None

    def validate(self, node: Node) -> tuple[str, ...]:
        problems: list[str] = []
        count = len(node.inputs)
        if count < self.minimum_inputs:
            problems.append(f"requires at least {self.minimum_inputs} inputs, got {count}")
        if self.maximum_inputs is not None and count > self.maximum_inputs:
            problems.append(f"permits at most {self.maximum_inputs} inputs, got {count}")
        missing = self.required_attrs - node.attrs.keys()
        if missing:
            problems.append(f"missing attributes: {', '.join(sorted(missing))}")
        allowed = self.required_attrs | self.optional_attrs
        unknown = node.attrs.keys() - allowed
        if unknown:
            problems.append(f"unknown attributes: {', '.join(sorted(unknown))}")
        if self.validator is not None:
            problems.extend(self.validator(node))
        return tuple(problems)


def _reshape(node: Node) -> Iterable[str]:
    shape = node.attrs.get("shape")
    if not isinstance(shape, list) or not shape:
        yield "shape must be a non-empty list"
        return
    inferred = 0
    for value in shape:
        if value == -1:
            inferred += 1
        elif isinstance(value, int):
            if value < 0:
                yield f"invalid negative target dimension {value}"
        elif not isinstance(value, (str, dict)):
            yield f"invalid target dimension {value!r}"
    if inferred > 1:
        yield "at most one target dimension may be -1"


def _transpose(node: Node) -> Iterable[str]:
    permutation = node.attrs.get("perm")
    if permutation is not None:
        if not isinstance(permutation, list) or not all(isinstance(item, int) for item in permutation):
            yield "perm must be a list of integer axes"
        elif len(permutation) != len(set(permutation)):
            yield "perm contains a duplicate axis"


def _concat(node: Node) -> Iterable[str]:
    axis = node.attrs.get("axis", 0)
    if not isinstance(axis, int):
        yield "axis must be an integer"


def _reduce(node: Node) -> Iterable[str]:
    axes = node.attrs.get("axes")
    if not isinstance(axes, list) or not axes or not all(isinstance(axis, int) for axis in axes):
        yield "axes must be a non-empty integer list"
    elif len(axes) != len(set(axes)):
        yield "axes contains a duplicate axis"
    keepdims = node.attrs.get("keepdims", False)
    if not isinstance(keepdims, bool):
        yield "keepdims must be boolean"


def _slice(node: Node) -> Iterable[str]:
    values = {
        "axis": node.attrs.get("axis", 0),
        "start": node.attrs.get("start", 0),
        "stop": node.attrs.get("stop"),
        "step": node.attrs.get("step", 1),
    }
    if not all(isinstance(value, int) for value in values.values()):
        yield "axis, start, stop and step must be integers"
        return
    if values["step"] <= 0:
        yield "step must be positive"
    if values["start"] < 0 or values["stop"] < values["start"]:
        yield "slice requires 0 <= start <= stop"


DEFAULT_CONTRACTS: Mapping[str, OperatorContract] = {
    "identity": OperatorContract(1, 1),
    "add": OperatorContract(2, 2),
    "mul": OperatorContract(2, 2),
    "matmul": OperatorContract(2, 2),
    "reshape": OperatorContract(1, 1, frozenset({"shape"}), validator=_reshape),
    "transpose": OperatorContract(1, 1, optional_attrs=frozenset({"perm"}), validator=_transpose),
    "concat": OperatorContract(1, None, optional_attrs=frozenset({"axis"}), validator=_concat),
    "reduce_sum": OperatorContract(
        1,
        1,
        frozenset({"axes"}),
        frozenset({"keepdims"}),
        _reduce,
    ),
    "slice": OperatorContract(
        1,
        1,
        frozenset({"stop"}),
        frozenset({"axis", "start", "step"}),
        _slice,
    ),
}


class GraphAuditor:
    def __init__(self, contracts: Mapping[str, OperatorContract] | None = None) -> None:
        self.contracts = dict(contracts or DEFAULT_CONTRACTS)

    def audit(self, model: Model) -> AuditResult:
        issues: list[GraphIssue] = []
        known = {item.name for item in model.inputs}
        producers = {item.name: "<input>" for item in model.inputs}
        consumers: dict[str, list[str]] = {item.name: [] for item in model.inputs}
        node_names: set[str] = set()

        if not model.inputs:
            issues.append(GraphIssue("SCG001", Severity.WARNING, "model has no external inputs", model.name))
        if not model.outputs:
            issues.append(GraphIssue("SCG002", Severity.ERROR, "model has no outputs", model.name))

        for node in model.nodes:
            if node.name in node_names:
                issues.append(GraphIssue("SCG003", Severity.ERROR, "duplicate node name", node.name, node.source))
            node_names.add(node.name)
            contract = self.contracts.get(node.op)
            if contract is None:
                issues.append(
                    GraphIssue("SCG004", Severity.ERROR, f"unsupported operator {node.op!r}", node.name, node.source)
                )
            else:
                for message in contract.validate(node):
                    issues.append(GraphIssue("SCG005", Severity.ERROR, message, node.name, node.source))
            for input_name in node.inputs:
                consumers.setdefault(input_name, []).append(node.name)
                if input_name not in known:
                    issues.append(
                        GraphIssue(
                            "SCG006",
                            Severity.ERROR,
                            f"input tensor {input_name!r} is not defined before use",
                            node.name,
                            node.source,
                        )
                    )
            for output_name in node.outputs:
                if output_name in producers:
                    issues.append(
                        GraphIssue(
                            "SCG007",
                            Severity.ERROR,
                            f"tensor {output_name!r} already has producer {producers[output_name]!r}",
                            node.name,
                            node.source,
                        )
                    )
                producers[output_name] = node.name
                known.add(output_name)
                consumers.setdefault(output_name, [])

        for output_name in model.outputs:
            if output_name not in known:
                issues.append(
                    GraphIssue("SCG008", Severity.ERROR, f"output {output_name!r} has no producer", model.name)
                )

        reachable_tensors = set(model.outputs)
        reachable_nodes: set[str] = set()
        node_map = {node.name: node for node in model.nodes}
        producer_map = model.tensor_producers()
        frontier = list(model.outputs)
        while frontier:
            tensor_name = frontier.pop()
            producer = producer_map.get(tensor_name)
            if producer is None or producer == "<input>" or producer in reachable_nodes:
                continue
            reachable_nodes.add(producer)
            for input_name in node_map[producer].inputs:
                if input_name not in reachable_tensors:
                    reachable_tensors.add(input_name)
                    frontier.append(input_name)
        unreachable = tuple(sorted(node_names - reachable_nodes))
        for node_name in unreachable:
            node = node_map[node_name]
            issues.append(
                GraphIssue(
                    "SCG009",
                    Severity.WARNING,
                    "node does not contribute to a declared model output",
                    node_name,
                    node.source,
                )
            )

        stable_issues = tuple(sorted(issues, key=lambda item: (item.severity.value, item.code, item.owner, item.message)))
        stable_consumers = {name: tuple(sorted(items)) for name, items in sorted(consumers.items())}
        return AuditResult(stable_issues, stable_consumers, unreachable)

