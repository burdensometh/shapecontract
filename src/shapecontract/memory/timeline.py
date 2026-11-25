"""Deterministic memory timelines derived from a concrete plan."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping

from .planner import Allocation, MemoryPlan


class EventKind(str, Enum):
    BORN = "born"
    RELEASED = "released"
    PEAK = "peak"


@dataclass(frozen=True, slots=True)
class TimelineEvent:
    step: int
    kind: EventKind
    tensor: str | None
    buffer_id: int | None
    tensor_bytes: int
    live_bytes: int
    live_tensors: tuple[str, ...]
    alias_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind.value,
            "tensor": self.tensor,
            "buffer_id": self.buffer_id,
            "tensor_bytes": self.tensor_bytes,
            "live_bytes": self.live_bytes,
            "live_tensors": list(self.live_tensors),
            "alias_of": self.alias_of,
        }


@dataclass(frozen=True, slots=True)
class TimelineStep:
    step: int
    born: tuple[str, ...]
    released: tuple[str, ...]
    live_tensors: tuple[str, ...]
    live_buffers: tuple[int, ...]
    live_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "born": list(self.born),
            "released": list(self.released),
            "live_tensors": list(self.live_tensors),
            "live_buffers": list(self.live_buffers),
            "live_bytes": self.live_bytes,
        }


@dataclass(frozen=True, slots=True)
class MemoryTimeline:
    steps: tuple[TimelineStep, ...]
    events: tuple[TimelineEvent, ...]
    peak_step: int
    peak_bytes: int
    peak_tensors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak": {
                "step": self.peak_step,
                "bytes": self.peak_bytes,
                "tensors": list(self.peak_tensors),
            },
            "steps": [step.to_dict() for step in self.steps],
            "events": [event.to_dict() for event in self.events],
        }

    def related_peak_events(self) -> tuple[TimelineEvent, ...]:
        owners = set(self.peak_tensors)
        return tuple(
            event
            for event in self.events
            if event.step == self.peak_step or event.tensor in owners
        )


def build_timeline(plan: MemoryPlan) -> MemoryTimeline:
    allocations = tuple(sorted(plan.allocations.values(), key=lambda item: (item.born_at, item.tensor)))
    if not allocations:
        return MemoryTimeline((), (), -1, 0, ())
    final_step = max(item.last_used_at for item in allocations)
    steps: list[TimelineStep] = []
    events: list[TimelineEvent] = []
    previous_live: set[str] = set()
    peak_bytes = -1
    peak_step = -1
    peak_tensors: tuple[str, ...] = ()

    by_name = {item.tensor: item for item in allocations}
    for step_number in range(final_step + 1):
        live = {
            item.tensor
            for item in allocations
            if item.born_at <= step_number <= item.last_used_at
        }
        born = tuple(sorted(live - previous_live))
        released = tuple(sorted(previous_live - live))
        buffers = tuple(sorted({by_name[name].buffer_id for name in live}))
        live_bytes = sum(plan.buffers[buffer_id] for buffer_id in buffers)
        stable_live = tuple(sorted(live))
        step = TimelineStep(step_number, born, released, stable_live, buffers, live_bytes)
        steps.append(step)
        for name in born:
            allocation = by_name[name]
            events.append(
                TimelineEvent(
                    step_number,
                    EventKind.BORN,
                    name,
                    allocation.buffer_id,
                    allocation.nbytes,
                    live_bytes,
                    stable_live,
                    allocation.alias_of,
                )
            )
        for name in released:
            allocation = by_name[name]
            events.append(
                TimelineEvent(
                    step_number,
                    EventKind.RELEASED,
                    name,
                    allocation.buffer_id,
                    allocation.nbytes,
                    live_bytes,
                    stable_live,
                    allocation.alias_of,
                )
            )
        if live_bytes > peak_bytes:
            peak_bytes = live_bytes
            peak_step = step_number
            peak_tensors = stable_live
        previous_live = live

    events.append(
        TimelineEvent(
            peak_step,
            EventKind.PEAK,
            None,
            None,
            0,
            peak_bytes,
            peak_tensors,
        )
    )
    events.sort(key=lambda item: (item.step, item.kind.value, item.tensor or ""))
    return MemoryTimeline(tuple(steps), tuple(events), peak_step, peak_bytes, peak_tensors)


def compare_timeline(plan: MemoryPlan, timeline: MemoryTimeline) -> tuple[str, ...]:
    problems: list[str] = []
    if timeline.peak_bytes != plan.peak.nbytes:
        problems.append(
            f"timeline peak {timeline.peak_bytes} differs from plan peak {plan.peak.nbytes}"
        )
    if timeline.peak_step != plan.peak.step:
        problems.append(
            f"timeline peak step {timeline.peak_step} differs from plan step {plan.peak.step}"
        )
    for step in timeline.steps:
        expected_buffers = {
            allocation.buffer_id
            for allocation in plan.allocations.values()
            if allocation.born_at <= step.step <= allocation.last_used_at
        }
        expected_bytes = sum(plan.buffers[buffer_id] for buffer_id in expected_buffers)
        if expected_bytes != step.live_bytes:
            problems.append(
                f"step {step.step} reports {step.live_bytes} bytes, expected {expected_bytes}"
            )
    return tuple(problems)


def alias_groups(plan: MemoryPlan) -> Mapping[int, tuple[str, ...]]:
    groups: dict[int, list[str]] = {}
    for allocation in plan.allocations.values():
        groups.setdefault(allocation.buffer_id, []).append(allocation.tensor)
    return {
        buffer_id: tuple(sorted(tensors))
        for buffer_id, tensors in sorted(groups.items())
        if len(tensors) > 1
    }

