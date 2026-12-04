"""Independent structural checks for concrete memory plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

from ..graph.model import Model
from ..inference.engine import InferenceResult
from .planner import DTYPE_BYTES, MemoryPlan

if TYPE_CHECKING:
    from .capacity import BudgetVerdict, CapacityEnvelope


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


def verify_envelope_against_plan(
    envelope: "CapacityEnvelope",
    plan: MemoryPlan,
    bindings: Mapping[str, int],
) -> tuple[PlanIssue, ...]:
    """Cross-check the pre-request envelope against a concrete request plan.

    The two layers measure memory at different granularities:

    * the envelope counts live *tensors* and never aliases or reuses buffers,
      so its per-binding projection is the tensor-level requirement;
    * the planner reuses freed buffers and aliases ``identity``/``reshape``
      outputs onto their source buffer, so its peak can be smaller.

    The invariants that must therefore hold are:

    * the projection's peak bytes equal the tensor-level live total at the
      plan's peak step under the same binding;
    * every plan allocation matches the tensor size the envelope derives for
      that binding;
    * the plan peak never exceeds the envelope's conservative upper peak (and
      never its achievable joint peak, since reuse only shrinks usage);
    * the plan peak is never below the envelope's symbolic lower peak.
    """

    issues: list[PlanIssue] = []
    projection = envelope.project_binding(bindings)
    complete = projection.bindings

    # The plan's peak step, evaluated at tensor granularity, must match the
    # envelope projection's live total for that same step and binding.
    step_total = projection.step_totals.get(plan.peak.step)
    if step_total is None:
        issues.append(
            PlanIssue(
                "unknown-peak-step",
                f"plan peak step {plan.peak.step} is not covered by the envelope timeline",
            )
        )
    else:
        plan_tensor_total = sum(
            envelope.tensor_bytes_for_binding(name, complete) for name in plan.peak.tensors
        )
        if step_total != plan_tensor_total:
            issues.append(
                PlanIssue(
                    "peak-total-mismatch",
                    f"envelope projection totals {step_total} bytes at plan peak step "
                    f"{plan.peak.step} but the plan's live tensors total {plan_tensor_total}",
                )
            )

    # Every concrete allocation must equal the binding-derived tensor size.
    for name, allocation in plan.allocations.items():
        if allocation.alias_of is not None:
            continue  # aliased outputs share a buffer and carry no new size
        expected = envelope.tensor_bytes_for_binding(name, complete)
        if allocation.nbytes != expected:
            issues.append(
                PlanIssue(
                    "allocation-size-mismatch",
                    f"tensor {name} allocates {allocation.nbytes} bytes but the binding "
                    f"derives {expected} bytes",
                    (name,),
                )
            )

    # Buffer reuse can only reduce peak usage relative to tensor totals.
    if plan.peak.nbytes < envelope.peak_lower_bytes:
        issues.append(
            PlanIssue(
                "plan-under-lower-bound",
                f"plan peak {plan.peak.nbytes} is below the envelope lower peak {envelope.peak_lower_bytes}",
            )
        )
    upper = envelope.peak_upper_bytes
    if upper is not None and plan.peak.nbytes > upper:
        issues.append(
            PlanIssue(
                "plan-over-upper-bound",
                f"plan peak {plan.peak.nbytes} exceeds the conservative envelope peak {upper}",
            )
        )
    if envelope.peak_achievable_bytes is not None and plan.peak.nbytes > envelope.peak_achievable_bytes:
        issues.append(
            PlanIssue(
                "plan-over-achievable-peak",
                f"plan peak {plan.peak.nbytes} exceeds the achievable joint peak "
                f"{envelope.peak_achievable_bytes}",
            )
        )
    return tuple(issues)


def consistent_budget_verdicts(
    envelope: "CapacityEnvelope",
    plan: MemoryPlan,
    budget_bytes: int,
) -> "BudgetVerdict":
    """Return the shared budget verdict and raise if the layers contradict.

    The envelope decides before arrays arrive; the plan decides after.  A
    sound envelope can only widen the unknown region, never disagree with the
    concrete outcome:

    * envelope ``exceeded`` (lower bound already over budget) requires the
      concrete plan to also exceed;
    * envelope ``fits`` (conservative upper within budget) requires the
      concrete plan to fit;
    * envelope ``unknown`` defers to the plan, which is always decisive.
    """

    from .capacity import BudgetStatus, BudgetVerdict

    if budget_bytes < 0:
        raise ValueError("budget must be non-negative")
    envelope_verdict = envelope.budget_verdict(budget_bytes)
    plan_exceeds = plan.peak.nbytes > budget_bytes

    if envelope_verdict.status == BudgetStatus.EXCEEDED and not plan_exceeds:
        raise AssertionError(
            f"envelope rejects budget {budget_bytes} from its lower peak "
            f"{envelope.peak_lower_bytes} but the concrete plan peak {plan.peak.nbytes} fits"
        )
    if envelope_verdict.status == BudgetStatus.FITS and plan_exceeds:
        raise AssertionError(
            f"envelope accepts budget {budget_bytes} up to its upper peak "
            f"{envelope.peak_upper_bytes} but the concrete plan peak {plan.peak.nbytes} exceeds it"
        )

    if plan_exceeds:
        return BudgetVerdict(
            BudgetStatus.EXCEEDED,
            budget_bytes,
            plan.peak.nbytes,
            envelope.peak_upper_bytes,
            "concrete plan peak exceeds the budget",
        )
    return BudgetVerdict(
        BudgetStatus.FITS,
        budget_bytes,
        plan.peak.nbytes,
        envelope.peak_upper_bytes,
        "concrete plan peak fits the budget",
    )

