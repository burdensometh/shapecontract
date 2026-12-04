"""Liveness-aware CPU buffer planning for concrete request shapes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..diagnostics.errors import ContractError, ErrorCode, Fact
from ..graph.model import Model
from ..inference.engine import InferenceResult
from ..runtime.tensor import element_count


DTYPE_BYTES = {"float32": 4, "float64": 8, "int32": 4, "int64": 8}


@dataclass(frozen=True, slots=True)
class Allocation:
    tensor: str
    buffer_id: int
    nbytes: int
    born_at: int
    last_used_at: int
    alias_of: str | None = None


@dataclass(frozen=True, slots=True)
class PeakSnapshot:
    step: int
    nbytes: int
    tensors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    allocations: Mapping[str, Allocation]
    buffers: Mapping[int, int]
    peak: PeakSnapshot
    request_shapes: Mapping[str, tuple[int, ...]]

    def buffer_for(self, tensor: str) -> int | None:
        allocation = self.allocations.get(tensor)
        return None if allocation is None else allocation.buffer_id


@dataclass
class _FreeBuffer:
    buffer_id: int
    capacity: int


class MemoryPlanner:
    def plan(
        self,
        model: Model,
        inference: InferenceResult,
        shapes: Mapping[str, tuple[int, ...]],
        *,
        budget_bytes: int | None = None,
        outputs: tuple[str, ...] | None = None,
        nodes: tuple[str, ...] | None = None,
    ) -> MemoryPlan:
        selected = tuple(model.outputs) if outputs is None else tuple(outputs)
        if nodes is not None:
            wanted: set[str] | None = set(nodes)
        elif outputs is not None:
            wanted = set(model.required_nodes(selected))
        else:
            wanted = None
        ordered = [node for node in model.nodes if wanted is None or node.name in wanted]
        final_step = len(ordered)
        last_use: dict[str, int] = {name: -1 for name in inference.tensors}
        for index, node in enumerate(ordered):
            for name in node.inputs:
                last_use[name] = max(last_use[name], index)
        for name in selected:
            last_use[name] = final_step

        allocations: dict[str, Allocation] = {}
        buffers: dict[int, int] = {}
        active: dict[str, Allocation] = {}
        free: list[_FreeBuffer] = []
        next_buffer = 0
        peak = PeakSnapshot(-1, 0, ())

        for step, node in enumerate(ordered):
            for name, allocation in list(active.items()):
                if allocation.last_used_at < step:
                    free.append(_FreeBuffer(allocation.buffer_id, buffers[allocation.buffer_id]))
                    del active[name]

            for output in node.outputs:
                info = inference.tensors[output]
                nbytes = element_count(shapes[output]) * DTYPE_BYTES[info.dtype]
                alias_of = self._alias_source(node.op, node.inputs, shapes, output)
                if alias_of is not None and alias_of in allocations:
                    buffer_id = allocations[alias_of].buffer_id
                else:
                    candidate = self._take_best_fit(free, nbytes)
                    if candidate is None:
                        buffer_id = next_buffer
                        next_buffer += 1
                        buffers[buffer_id] = nbytes
                    else:
                        buffer_id = candidate.buffer_id
                allocation = Allocation(
                    tensor=output,
                    buffer_id=buffer_id,
                    nbytes=nbytes,
                    born_at=step,
                    last_used_at=last_use[output],
                    alias_of=alias_of,
                )
                allocations[output] = allocation
                active[output] = allocation

            live_buffers = {allocation.buffer_id for allocation in active.values()}
            live_bytes = sum(buffers[buffer_id] for buffer_id in live_buffers)
            if live_bytes > peak.nbytes:
                peak = PeakSnapshot(step, live_bytes, tuple(sorted(active)))

        if budget_bytes is not None and peak.nbytes > budget_bytes:
            facts = tuple(
                Fact(
                    f"memory:{name}",
                    f"tensor {name} keeps {allocations[name].nbytes} bytes live at peak step {peak.step}",
                    owner=name,
                )
                for name in peak.tensors
                if name in allocations
            )
            raise ContractError(
                ErrorCode.MEMORY_BUDGET,
                f"planned peak {peak.nbytes} bytes exceeds budget {budget_bytes} bytes"
                f" for outputs [{', '.join(selected)}]",
                stage="plan",
                facts=facts,
                details={
                    "peak_bytes": peak.nbytes,
                    "budget_bytes": budget_bytes,
                    "peak_step": peak.step,
                    "live_tensors": list(peak.tensors),
                    "outputs": list(selected),
                },
            )

        return MemoryPlan(allocations, buffers, peak, dict(shapes))

    @staticmethod
    def _take_best_fit(free: list[_FreeBuffer], needed: int) -> _FreeBuffer | None:
        candidates = [(item.capacity, index, item) for index, item in enumerate(free) if item.capacity >= needed]
        if not candidates:
            return None
        _, index, selected = min(candidates, key=lambda item: (item[0], item[2].buffer_id))
        free.pop(index)
        return selected

    @staticmethod
    def _alias_source(
        op: str,
        inputs: tuple[str, ...],
        shapes: Mapping[str, tuple[int, ...]],
        output: str,
    ) -> str | None:
        if op not in {"identity", "reshape"} or len(inputs) != 1:
            return None
        source = inputs[0]
        if element_count(shapes[source]) != element_count(shapes[output]):
            return None
        return source

