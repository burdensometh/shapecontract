"""Pre-request capacity envelopes built from symbolic intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..constraints.intervals import Interval, IntervalAnalyzer, shape_interval
from ..graph.model import Model
from ..inference.engine import InferenceResult
from .planner import DTYPE_BYTES


@dataclass(frozen=True, slots=True)
class TensorCapacity:
    tensor: str
    elements: Interval
    bytes: Interval
    producer: str
    last_use: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor": self.tensor,
            "elements": self.elements.to_dict(),
            "bytes": self.bytes.to_dict(),
            "producer": self.producer,
            "last_use": self.last_use,
        }


@dataclass(frozen=True, slots=True)
class CapacityStep:
    step: int
    tensors: tuple[str, ...]
    lower_bytes: int
    upper_bytes: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tensors": list(self.tensors),
            "lower_bytes": self.lower_bytes,
            "upper_bytes": self.upper_bytes,
        }


@dataclass(frozen=True, slots=True)
class CapacityEnvelope:
    symbols: Mapping[str, Interval]
    tensors: Mapping[str, TensorCapacity]
    steps: tuple[CapacityStep, ...]
    peak_lower_bytes: int
    peak_upper_bytes: int | None
    peak_step: int
    conservative: bool
    notes: tuple[str, ...]

    def exceeds(self, budget_bytes: int) -> bool | None:
        if self.peak_lower_bytes > budget_bytes:
            return True
        if self.peak_upper_bytes is not None and self.peak_upper_bytes <= budget_bytes:
            return False
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbols": {name: interval.to_dict() for name, interval in sorted(self.symbols.items())},
            "tensors": {name: item.to_dict() for name, item in sorted(self.tensors.items())},
            "steps": [step.to_dict() for step in self.steps],
            "peak": {
                "lower_bytes": self.peak_lower_bytes,
                "upper_bytes": self.peak_upper_bytes,
                "step": self.peak_step,
            },
            "conservative": self.conservative,
            "notes": list(self.notes),
        }


class CapacityAnalyzer:
    def analyze(
        self,
        model: Model,
        inference: InferenceResult,
        initial: Mapping[str, Interval | int] | None = None,
    ) -> CapacityEnvelope:
        intervals = IntervalAnalyzer().analyze(inference.constraints, initial)
        if not intervals.feasible:
            raise ValueError(intervals.conflict.message if intervals.conflict else "infeasible intervals")
        symbols = intervals.symbols
        node_step = {node.name: index for index, node in enumerate(model.nodes)}
        last_use = {name: -1 for name in inference.tensors}
        for step, node in enumerate(model.nodes):
            for name in node.inputs:
                last_use[name] = max(last_use[name], step)
        final_step = len(model.nodes)
        for name in model.outputs:
            last_use[name] = final_step

        tensor_capacities: dict[str, TensorCapacity] = {}
        notes: list[str] = []
        for name, info in inference.tensors.items():
            elements = shape_interval(info.shape, symbols)
            item_bytes = DTYPE_BYTES[info.dtype]
            byte_interval = elements.multiply(Interval.exact(item_bytes))
            tensor_capacities[name] = TensorCapacity(
                name,
                elements,
                byte_interval,
                info.producer,
                last_use[name],
            )
            if byte_interval.upper is None:
                notes.append(f"tensor {name} has no finite byte upper bound")

        steps: list[CapacityStep] = []
        peak_lower = 0
        peak_upper: int | None = 0
        peak_step = -1
        for step in range(final_step + 1):
            live = []
            for name, item in tensor_capacities.items():
                if item.producer == "<input>":
                    continue
                born = node_step[item.producer]
                if born <= step <= item.last_use:
                    live.append(name)
            lower = sum(tensor_capacities[name].bytes.lower for name in live)
            uppers = [tensor_capacities[name].bytes.upper for name in live]
            upper = None if any(value is None for value in uppers) else sum(int(value) for value in uppers)
            steps.append(CapacityStep(step, tuple(sorted(live)), lower, upper))
            candidate = float("inf") if upper is None else upper
            current = float("inf") if peak_upper is None else peak_upper
            if candidate > current or peak_step < 0:
                peak_lower, peak_upper, peak_step = lower, upper, step

        notes.append("upper peak sums live tensor maxima independently and is conservative")
        return CapacityEnvelope(
            dict(sorted(symbols.items())),
            tensor_capacities,
            tuple(steps),
            peak_lower,
            peak_upper,
            peak_step,
            True,
            tuple(sorted(set(notes))),
        )

