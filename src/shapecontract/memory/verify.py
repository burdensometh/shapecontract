"""Independent structural checks for concrete memory plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..graph.model import Model
from ..inference.engine import InferenceResult
from .planner import DTYPE_BYTES, MemoryPlan


@dataclass(frozen=True, slots=True)
class PlanIssue:
    code: str
    message: str
    tensors: tuple[str, ...] = ()


def verify_plan(
    model: Model,
    inference: InferenceResult,
    plan: MemoryPlan,
) -> tuple[PlanIssue, ...]:
    issues: list[PlanIssue] = []
    for name, allocation in plan.allocations.items():
        shape = plan.request_shapes.get(name)
        if shape is None:
            issues.append(PlanIssue("missing-shape", f"allocation {name} has no request shape", (name,)))
            continue
        expected = DTYPE_BYTES[inference.tensors[name].dtype]
        for dim in shape:
            expected *= dim
        if allocation.nbytes != expected:
            issues.append(
                PlanIssue(
                    "wrong-size",
                    f"allocation {name} has {allocation.nbytes} bytes, expected {expected}",
                    (name,),
                )
            )
        capacity = plan.buffers.get(allocation.buffer_id)
        if capacity is None or capacity < allocation.nbytes:
            issues.append(
                PlanIssue(
                    "small-buffer",
                    f"buffer {allocation.buffer_id} cannot hold {name}",
                    (name,),
                )
            )

    allocations = list(plan.allocations.values())
    for index, first in enumerate(allocations):
        for second in allocations[index + 1 :]:
            if first.buffer_id != second.buffer_id:
                continue
            if first.alias_of == second.tensor or second.alias_of == first.tensor:
                continue
            overlap = max(first.born_at, second.born_at) <= min(first.last_used_at, second.last_used_at)
            if overlap:
                issues.append(
                    PlanIssue(
                        "live-overlap",
                        f"live tensors {first.tensor} and {second.tensor} share buffer {first.buffer_id}",
                        tuple(sorted((first.tensor, second.tensor))),
                    )
                )

    simulated_peak = 0
    simulated_step = -1
    for step in range(len(model.nodes) + 1):
        live = [
            allocation
            for allocation in allocations
            if allocation.born_at <= step <= allocation.last_used_at
        ]
        buffers = {allocation.buffer_id for allocation in live}
        nbytes = sum(plan.buffers[buffer_id] for buffer_id in buffers)
        if nbytes > simulated_peak:
            simulated_peak, simulated_step = nbytes, step
    if simulated_peak != plan.peak.nbytes:
        issues.append(
            PlanIssue(
                "wrong-peak",
                f"reported peak {plan.peak.nbytes} differs from simulated {simulated_peak} at step {simulated_step}",
            )
        )
    return tuple(issues)

