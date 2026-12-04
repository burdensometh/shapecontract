"""Execution of the finite ShapeContract operator set."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Model, Node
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
        outputs: tuple[str, ...] | None = None,
        nodes: tuple[str, ...] | None = None,
    ) -> dict[str, Tensor]:
        hooks = hooks or FaultHooks()
        selected = tuple(model.outputs) if outputs is None else tuple(outputs)
        if nodes is not None:
            needed: set[str] | None = set(nodes)
        elif outputs is not None:
            needed = set(model.required_nodes(selected))
        else:
            needed = None
        tensors = dict(inputs)
        hooks.fire("before_execute", tensors)
        for node in model.nodes:
            if needed is not None and node.name not in needed:
                continue
            hooks.fire(f"before_node:{node.name}", tensors)
            try:
                outputs_of_node = self._execute_node(node, [tensors[name] for name in node.inputs])
            except ContractError:
                raise
            except Exception as exc:
                raise ContractError(
                    ErrorCode.EXECUTION,
                    f"node {node.name!r} failed: {exc}",
                    stage="execute",
                    facts=(Fact(f"node:{node.name}:execute", str(exc), source=node.source, owner=node.name),),
                ) from exc
            if len(outputs_of_node) != len(node.outputs):
                raise ContractError(
                    ErrorCode.EXECUTION,
                    f"node {node.name!r} produced the wrong number of tensors",
                    stage="execute",
                )
            tensors.update(zip(node.outputs, outputs_of_node))
            hooks.fire(f"after_node:{node.name}", tensors)
        hooks.fire("after_execute", tensors)
        return {name: tensors[name] for name in selected}

    def _execute_node(self, node: Node, inputs: list[Tensor]) -> list[Tensor]:
        if node.op == "identity":
            return [inputs[0]]
        if node.op == "add":
            return [inputs[0].binary(inputs[1], lambda a, b: a + b)]
        if node.op == "mul":
            return [inputs[0].binary(inputs[1], lambda a, b: a * b)]
        if node.op == "matmul":
            return [inputs[0].matmul(inputs[1])]
        if node.op == "reshape":
            target = list(node.attrs["shape"])
            infer_at = [index for index, dim in enumerate(target) if dim == -1]
            if infer_at:
                known = 1
                for dim in target:
                    if isinstance(dim, int) and dim != -1:
                        known *= dim
                    elif not isinstance(dim, int):
                        raise ValueError("runtime reshape target must be concrete")
                if known == 0 or len(inputs[0].data) % known:
                    raise ValueError("cannot infer reshape dimension")
                target[infer_at[0]] = len(inputs[0].data) // known
            if not all(isinstance(dim, int) for dim in target):
                raise ValueError("runtime reshape target must be concrete")
            return [inputs[0].reshape(target)]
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

