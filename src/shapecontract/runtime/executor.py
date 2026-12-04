"""Execution of the finite ShapeContract operator set."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Model, Node
from .reshape import materialize_reshape_target
from .tensor import Tensor, normalize_axis


@dataclass
class FaultHooks:
    """Named, deterministic hooks for author-side failure interleavings."""

    callbacks: dict[str, Callable[[Mapping[str, Tensor]], None]] = field(default_factory=dict)

    def fire(self, name: str, tensors: Mapping[str, Tensor]) -> None:
        callback = self.callbacks.get(name)
        if callback is None:
            return
        try:
            callback(tensors)
        except ContractError:
            raise
        except Exception as exc:
            raise ContractError(
                ErrorCode.FAULT_INJECTED,
                f"fault hook {name!r} interrupted execution: {exc}",
                stage="execute",
                details={"hook": name},
            ) from exc


class Executor:
    def execute(
        self,
        model: Model,
        inputs: Mapping[str, Tensor],
        *,
        hooks: FaultHooks | None = None,
        shapes: Mapping[str, tuple[int, ...]] | None = None,
        bindings: Mapping[str, int] | None = None,
    ) -> dict[str, Tensor]:
        """Execute the graph for one request.

        ``shapes`` is the per-request concrete shape map produced by
        :class:`~shapecontract.runtime.bindings.RequestBinder`; when supplied,
        symbolic reshape targets are materialized from the current binding
        instead of being re-parsed from the raw template.  ``bindings`` is
        used as a fallback materialization context when ``shapes`` does not
        carry a reshape output.
        """

        hooks = hooks or FaultHooks()
        tensors = dict(inputs)
        hooks.fire("before_execute", tensors)
        for node in model.nodes:
            hooks.fire(f"before_node:{node.name}", tensors)
            try:
                outputs = self._execute_node(
                    node,
                    [tensors[name] for name in node.inputs],
                    shapes=shapes,
                    bindings=bindings,
                )
            except ContractError:
                raise
            except Exception as exc:
                raise ContractError(
                    ErrorCode.EXECUTION,
                    f"node {node.name!r} failed: {exc}",
                    stage="execute",
                    facts=(Fact(f"node:{node.name}:execute", str(exc), source=node.source, owner=node.name),),
                ) from exc
            if len(outputs) != len(node.outputs):
                raise ContractError(
                    ErrorCode.EXECUTION,
                    f"node {node.name!r} produced the wrong number of tensors",
                    stage="execute",
                )
            tensors.update(zip(node.outputs, outputs))
            hooks.fire(f"after_node:{node.name}", tensors)
        hooks.fire("after_execute", tensors)
        return {name: tensors[name] for name in model.outputs}

    def _execute_node(
        self,
        node: Node,
        inputs: list[Tensor],
        *,
        shapes: Mapping[str, tuple[int, ...]] | None = None,
        bindings: Mapping[str, int] | None = None,
    ) -> list[Tensor]:
        if node.op == "identity":
            return [inputs[0]]
        if node.op == "add":
            return [inputs[0].binary(inputs[1], lambda a, b: a + b)]
        if node.op == "mul":
            return [inputs[0].binary(inputs[1], lambda a, b: a * b)]
        if node.op == "matmul":
            return [inputs[0].matmul(inputs[1])]
        if node.op == "reshape":
            return [self._execute_reshape(node, inputs[0], shapes, bindings)]
        if node.op == "transpose":
            raw = node.attrs.get("perm")
            if raw is None:
                permutation = tuple(reversed(range(len(inputs[0].shape))))
            else:
                permutation = tuple(normalize_axis(int(axis), len(inputs[0].shape)) for axis in raw)
            return [inputs[0].transpose(permutation)]
        if node.op == "concat":
            return [Tensor.concat(inputs, int(node.attrs.get("axis", 0)))]
        if node.op == "reduce_sum":
            return [
                inputs[0].reduce_sum(
                    [int(axis) for axis in node.attrs["axes"]],
                    bool(node.attrs.get("keepdims", False)),
                )
            ]
        if node.op == "slice":
            return [
                inputs[0].slice(
                    int(node.attrs.get("axis", 0)),
                    int(node.attrs.get("start", 0)),
                    int(node.attrs["stop"]),
                    int(node.attrs.get("step", 1)),
                )
            ]
        raise ValueError(f"unsupported operator {node.op!r}")

    @staticmethod
    def _execute_reshape(
        node: Node,
        source: Tensor,
        shapes: Mapping[str, tuple[int, ...]] | None,
        bindings: Mapping[str, int] | None,
    ) -> Tensor:
        # Prefer the per-request concrete shape materialized by the binder
        # and planned/checked against the shape contract.  It is already the
        # authoritative result of the shared reshape materialization rule.
        if shapes is not None and node.outputs and node.outputs[0] in shapes:
            target = tuple(int(dim) for dim in shapes[node.outputs[0]])
        else:
            target = materialize_reshape_target(
                node,
                node.attrs.get("shape"),
                source.shape,
                bindings,
            )
        return source.reshape(target)

