"""Pre-request capacity envelopes built from symbolic intervals.

The envelope is a *provisioning* document, not an allocation plan.  It keeps
three quantities deliberately separate:

* the **symbolic upper bound** is a sound over-approximation of every binding
  the contract admits.  Each live tensor is maximized independently, so tensors
  whose individual maxima belong to mutually exclusive bindings are counted as
  if they could peak together.  It is safe to reserve capacity against, but it
  is never used as an allocation size;
* the **achievable joint peak** is the largest peak a single feasible binding
  can actually produce.  It is only available when every request-facing symbol
  has a finite bound and the joint domain is small enough to enumerate;
* the **per-binding projection** answers for one concrete binding what the peak
  step and live tensors would be, without allocating anything.  The concrete
  :class:`~shapecontract.memory.planner.MemoryPlan` remains authoritative once a
  request arrives and is always built from the request's actual shapes.

``branch_peaks`` records step-level evidence whenever the conservative bound
counts tensors that cannot reach their maxima under one binding, so callers can
tell a real joint requirement from a sum of incompatible branch peaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Mapping

from ..constraints.intervals import Interval, IntervalAnalyzer, shape_interval
from ..diagnostics.errors import ContractError
from ..graph.model import Model
from ..inference.engine import InferenceResult
from .planner import DTYPE_BYTES

# Joint enumeration is an author/admission-time aid on small product graphs.
# Domains larger than this stay sound: the achievable peak is reported as
# unknown and the conservative symbolic bound keeps carrying the decision.
MAX_ENUMERATION_POINTS = 4096

CONSERVATIVE_NOTE = (
    "conservative upper peak maximizes each live tensor independently and may sum "
    "branch peaks that no single binding reaches together"
)
PROVISIONING_NOTE = (
    "envelope bytes are provisioning guidance only; request plans allocate from "
    "concrete request shapes and never treat symbolic upper bounds as sizes"
)


class BudgetStatus:
    """Shared vocabulary for envelope-level and plan-level budget verdicts."""

    FITS = "fits"
    EXCEEDED = "exceeded"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class BudgetVerdict:
    """The budget conclusion shared by the envelope and the concrete plan."""

    status: str
    budget_bytes: int
    observed_bytes: int
    bound_bytes: int | None
    basis: str

    @property
    def exceeds(self) -> bool | None:
        """Backwards-compatible tri-state: True, False, or ``None`` (unknown)."""

        if self.status == BudgetStatus.EXCEEDED:
            return True
        if self.status == BudgetStatus.FITS:
            return False
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "budget_bytes": self.budget_bytes,
            "observed_bytes": self.observed_bytes,
            "bound_bytes": self.bound_bytes,
            "basis": self.basis,
        }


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
    # Largest joint total a single feasible binding produces at this step, or
    # ``None`` when the joint domain cannot be enumerated.
    achievable_bytes: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tensors": list(self.tensors),
            "lower_bytes": self.lower_bytes,
            "upper_bytes": self.upper_bytes,
            "achievable_bytes": self.achievable_bytes,
        }


@dataclass(frozen=True, slots=True)
class PeakScenario:
    """A peak described by the binding that produces it."""

    step: int
    bytes: int
    tensors: tuple[str, ...]
    bindings: Mapping[str, int]
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "bytes": self.bytes,
            "tensors": list(self.tensors),
            "bindings": dict(sorted(self.bindings.items())),
            "kind": self.kind,
        }


@dataclass(frozen=True, slots=True)
class BranchPeak:
    """Evidence that the conservative peak sums incompatible branch maxima.

    ``tensors`` lists the live tensors whose independent maxima cannot all be
    reached under one feasible binding at ``step``.  ``conservative_bytes`` is
    the summed independent maximum; ``joint_bytes`` is the largest total a
    single binding reaches at that step.
    """

    step: int
    tensors: tuple[str, ...]
    conservative_bytes: int
    joint_bytes: int
    witness_bindings: Mapping[str, Mapping[str, int]]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tensors": list(self.tensors),
            "conservative_bytes": self.conservative_bytes,
            "joint_bytes": self.joint_bytes,
            "witness_bindings": {
                name: dict(sorted(bindings.items()))
                for name, bindings in sorted(self.witness_bindings.items())
            },
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class BindingProjection:
    """The peak one concrete binding produces, expressed in envelope terms."""

    bindings: Mapping[str, int]
    step: int
    bytes: int
    tensors: tuple[str, ...]
    step_totals: Mapping[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bindings": dict(sorted(self.bindings.items())),
            "peak": {"step": self.step, "bytes": self.bytes, "tensors": list(self.tensors)},
            "step_totals": {str(step): total for step, total in sorted(self.step_totals.items())},
        }


@dataclass(frozen=True, slots=True)
class CapacityEnvelope:
    symbols: Mapping[str, Interval]
    tensors: Mapping[str, TensorCapacity]
    steps: tuple[CapacityStep, ...]
    # Conservative, independently-maximized symbolic bounds.
    peak_lower_bytes: int
    peak_upper_bytes: int | None
    peak_step: int
    # Tightest peak reachable by one feasible binding, when enumerable.
    peak_achievable_bytes: int | None
    peak_achievable_step: int
    achievable_scenario: PeakScenario | None
    lower_scenario: PeakScenario | None
    branch_peaks: tuple[BranchPeak, ...]
    enumerable: bool
    enumeration_reason: str | None
    feasible_points: int
    conservative: bool
    notes: tuple[str, ...]
    # Opaque resolver used by project_binding; not part of the serialized form.
    _resolver: Any = field(repr=False, compare=False, default=None)

    @property
    def peak_tensors(self) -> tuple[str, ...]:
        for step in self.steps:
            if step.step == self.peak_step:
                return step.tensors
        return ()

    def exceeds(self, budget_bytes: int) -> bool | None:
        """Tri-state budget decision from the conservative symbolic bound."""

        return self.budget_verdict(budget_bytes).exceeds

    def budget_verdict(self, budget_bytes: int) -> BudgetVerdict:
        """Decide a budget using the same rule the concrete plan obeys.

        * ``exceeded`` when even the symbolic lower peak cannot fit — no
          admissible request can fit, so rejection is decided before arrays
          arrive;
        * ``fits`` when the conservative upper peak fits — every admissible
          binding is covered;
        * ``unknown`` in between (or without a finite upper bound): the
          decision is deferred until concrete shapes arrive.
        """

        if budget_bytes < 0:
            raise ValueError("budget must be non-negative")
        if self.peak_lower_bytes > budget_bytes:
            return BudgetVerdict(
                BudgetStatus.EXCEEDED,
                budget_bytes,
                self.peak_lower_bytes,
                self.peak_upper_bytes,
                "symbolic lower peak already exceeds the budget",
            )
        if self.peak_upper_bytes is not None and self.peak_upper_bytes <= budget_bytes:
            return BudgetVerdict(
                BudgetStatus.FITS,
                budget_bytes,
                self.peak_upper_bytes,
                self.peak_upper_bytes,
                "conservative upper peak fits the budget for every binding",
            )
        return BudgetVerdict(
            BudgetStatus.UNKNOWN,
            budget_bytes,
            self.peak_lower_bytes,
            self.peak_upper_bytes,
            "the budget lies between the lower peak and the conservative upper peak",
        )

    def project_binding(self, bindings: Mapping[str, int]) -> BindingProjection:
        """Project one concrete binding onto the envelope's liveness timeline.

        This never allocates.  It reuses the exact liveness intervals of the
        envelope and evaluates every tensor under the supplied binding, so the
        reported peak step and live tensors can be compared directly with the
        concrete plan produced for the same request.
        """

        if self._resolver is None:  # pragma: no cover - always injected
            raise RuntimeError("envelope has no binding resolver")
        return self._resolver.project(bindings, self.steps)

    def tensor_bytes_for_binding(self, tensor: str, bindings: Mapping[str, int]) -> int:
        """Return the byte size one tensor has under a concrete binding.

        Completes the binding through the graph's constraints first, so the
        value matches what the concrete planner allocates for the same
        request, without performing any allocation itself.
        """

        if self._resolver is None:  # pragma: no cover - always injected
            raise RuntimeError("envelope has no binding resolver")
        complete = self._resolver.complete(bindings)
        return self._resolver.tensor_bytes(tensor, complete)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbols": {name: interval.to_dict() for name, interval in sorted(self.symbols.items())},
            "tensors": {name: item.to_dict() for name, item in sorted(self.tensors.items())},
            "steps": [step.to_dict() for step in self.steps],
            "peak": {
                "lower_bytes": self.peak_lower_bytes,
                "upper_bytes": self.peak_upper_bytes,
                "achievable_bytes": self.peak_achievable_bytes,
                "step": self.peak_step,
                "achievable_step": self.peak_achievable_step,
                "conservative_tensors": list(self.peak_tensors),
            },
            "achievable_scenario": None if self.achievable_scenario is None else self.achievable_scenario.to_dict(),
            "lower_scenario": None if self.lower_scenario is None else self.lower_scenario.to_dict(),
            "branch_peaks": [item.to_dict() for item in self.branch_peaks],
            "enumerable": self.enumerable,
            "enumeration_reason": self.enumeration_reason,
            "feasible_points": self.feasible_points,
            "conservative": self.conservative,
            "notes": list(self.notes),
        }


class _BindingResolver:
    """Evaluates concrete bindings against the graph that spawned an envelope."""

    def __init__(self, inference: InferenceResult) -> None:
        self._inference = inference
        # Symbols that only appear in shapes without an upper-bounds range are
        # absent from the constraint system until a request binds them.
        self._symbols: frozenset[str] = frozenset(
            symbol
            for info in inference.tensors.values()
            for dimension in info.shape
            for symbol in dimension.symbols()
        )

    def complete(self, bindings: Mapping[str, int]) -> Mapping[str, int]:
        unknown = sorted(set(bindings) - self._symbols)
        if unknown:
            raise ValueError(f"unknown symbol(s) in binding: {', '.join(unknown)}")
        try:
            solved = self._inference.constraints.solve(dict(bindings))
        except ContractError as exc:
            raise ValueError(f"binding is not feasible: {exc.message}") from exc
        missing = sorted(self._symbols - solved.bindings.keys())
        if missing or solved.unresolved:
            names = ", ".join(sorted(set(missing) | set(solved.unresolved)))
            raise ValueError(f"binding leaves symbol(s) unresolved: {names}")
        return solved.bindings

    def tensor_bytes(self, name: str, bindings: Mapping[str, int]) -> int:
        info = self._inference.tensors[name]
        elements = 1
        for dimension in info.shape:
            value = dimension.evaluate(bindings)
            if value is None:
                raise ValueError(f"tensor {name!r} is not concrete under the supplied binding")
            elements *= value
        return elements * DTYPE_BYTES[info.dtype]

    def project(
        self,
        bindings: Mapping[str, int],
        steps: tuple[CapacityStep, ...],
    ) -> BindingProjection:
        complete = self.complete(bindings)
        step_totals: dict[int, int] = {}
        peak_step = -1
        peak_bytes = -1
        peak_tensors: tuple[str, ...] = ()
        for step in steps:
            total = sum(self.tensor_bytes(name, complete) for name in step.tensors)
            step_totals[step.step] = total
            if total > peak_bytes:
                peak_step, peak_bytes, peak_tensors = step.step, total, step.tensors
        return BindingProjection(
            dict(sorted(complete.items())),
            peak_step,
            peak_bytes,
            peak_tensors,
            step_totals,
        )


class CapacityAnalyzer:
    def analyze(
        self,
        model: Model,
        inference: InferenceResult,
        initial: Mapping[str, Interval | int] | None = None,
    ) -> CapacityEnvelope:
        interval_result = IntervalAnalyzer().analyze(inference.constraints, initial)
        if not interval_result.feasible:
            raise ValueError(
                interval_result.conflict.message if interval_result.conflict else "infeasible intervals"
            )
        symbols = interval_result.symbols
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

        live_by_step: dict[int, tuple[str, ...]] = {}
        raw_steps: list[CapacityStep] = []
        peak_lower = 0
        peak_upper: int | None = 0
        peak_step = -1
        for step in range(final_step + 1):
            live = sorted(
                name
                for name, item in tensor_capacities.items()
                if item.producer != "<input>"
                and node_step[item.producer] <= step <= item.last_use
            )
            live_by_step[step] = tuple(live)
            lower = sum(tensor_capacities[name].bytes.lower for name in live)
            uppers = [tensor_capacities[name].bytes.upper for name in live]
            upper = None if any(value is None for value in uppers) else sum(int(value) for value in uppers)
            raw_steps.append(CapacityStep(step, tuple(live), lower, upper, None))
            candidate = float("inf") if upper is None else upper
            current = float("inf") if peak_upper is None else peak_upper
            if candidate > current or peak_step < 0:
                peak_lower, peak_upper, peak_step = lower, upper, step

        enumeration = self._enumerate(model, inference, symbols, live_by_step)

        steps = tuple(
            CapacityStep(
                step.step,
                step.tensors,
                step.lower_bytes,
                step.upper_bytes,
                enumeration.joint_by_step.get(step.step),
            )
            for step in raw_steps
        )

        branch_peaks = self._branch_peaks(steps, enumeration)

        notes.append(CONSERVATIVE_NOTE)
        notes.append(PROVISIONING_NOTE)
        if enumeration.reason is not None:
            notes.append(enumeration.reason)

        return CapacityEnvelope(
            dict(sorted(symbols.items())),
            tensor_capacities,
            steps,
            peak_lower,
            peak_upper,
            peak_step,
            enumeration.peak_bytes,
            enumeration.peak_step,
            enumeration.peak_scenario,
            enumeration.lower_scenario,
            tuple(branch_peaks),
            enumeration.enumerable,
            enumeration.reason,
            enumeration.feasible_points,
            True,
            tuple(sorted(set(notes))),
            _BindingResolver(inference),
        )

    # ------------------------------------------------------------------
    # Joint enumeration over request-facing symbols
    # ------------------------------------------------------------------

    def _enumerate(
        self,
        model: Model,
        inference: InferenceResult,
        symbols: Mapping[str, Interval],
        live_by_step: Mapping[int, tuple[str, ...]],
    ) -> "_Enumeration":
        roots = self._root_symbols(model, inference)
        unbounded = sorted(
            name for name in roots if symbols.get(name, Interval(0, None)).upper is None
        )
        if unbounded:
            return _Enumeration.unenumerable(
                f"request-facing symbol(s) {', '.join(unbounded)} have no finite upper bound; "
                "the achievable joint peak is unknown and the conservative bound carries the decision"
            )

        domains: dict[str, range] = {}
        points = 1
        for name in sorted(roots):
            # Every root passed the unbounded check, so the interval is finite.
            interval = symbols[name]
            points *= interval.upper - interval.lower + 1
            domains[name] = range(interval.lower, interval.upper + 1)
        if points > MAX_ENUMERATION_POINTS:
            return _Enumeration.unenumerable(
                f"joint symbol domain has {points} points (> {MAX_ENUMERATION_POINTS}); "
                "enumeration skipped, the conservative upper bound remains the safe provisioning value"
            )

        names = tuple(sorted(domains))
        joint_by_step: dict[int, int] = {}
        joint_bindings_by_step: dict[int, Mapping[str, int]] = {}
        lower_seen: dict[int, int] = {}
        lower_bindings: dict[int, Mapping[str, int]] = {}
        # Largest feasible binding per tensor — the branch-peak witnesses.
        tensor_max: dict[str, int] = {}
        tensor_witness: dict[str, Mapping[str, int]] = {}
        feasible_points = 0

        for values in product(*(domains[name] for name in names)):
            raw = dict(zip(names, values))
            try:
                solved = inference.constraints.solve(raw)
            except ContractError:
                continue
            if solved.unresolved:
                # A binding that does not pin every derived dimension cannot
                # produce concrete tensors; skip it rather than guess.
                continue
            bindings = solved.bindings
            feasible_points += 1
            all_live = set()
            for live in live_by_step.values():
                all_live.update(live)
            tensor_bytes_here: dict[str, int] = {}
            for name in all_live:
                size = _tensor_bytes(name, bindings, inference)
                tensor_bytes_here[name] = size
                if size > tensor_max.get(name, -1):
                    tensor_max[name] = size
                    tensor_witness[name] = dict(bindings)
            for step, live in live_by_step.items():
                total = sum(tensor_bytes_here[name] for name in live)
                previous = joint_by_step.get(step)
                if previous is None or total > previous:
                    joint_by_step[step] = total
                    joint_bindings_by_step[step] = dict(bindings)
                lowest = lower_seen.get(step)
                if lowest is None or total < lowest:
                    lower_seen[step] = total
                    lower_bindings[step] = dict(bindings)

        if feasible_points == 0:
            return _Enumeration.unenumerable(
                "the declared symbol ranges contain no constraint-feasible binding"
            )

        max_total = max(joint_by_step.values())
        # Earliest step reaching the joint maximum, matching the planner's
        # first-peak tie-break.
        peak_step = min(step for step, total in joint_by_step.items() if total == max_total)
        peak_scenario = PeakScenario(
            peak_step,
            max_total,
            live_by_step[peak_step],
            joint_bindings_by_step[peak_step],
            "achievable-joint-maximum",
        )
        min_total = min(lower_seen.values())
        lower_step = min(step for step, total in lower_seen.items() if total == min_total)
        lower_scenario = PeakScenario(
            lower_step,
            min_total,
            live_by_step[lower_step],
            lower_bindings[lower_step],
            "achievable-joint-minimum",
        )
        return _Enumeration(
            enumerable=True,
            reason=None,
            joint_by_step=joint_by_step,
            peak_bytes=max_total,
            peak_step=peak_step,
            peak_scenario=peak_scenario,
            lower_scenario=lower_scenario,
            feasible_points=feasible_points,
            tensor_witness=tensor_witness,
            bindings_inference=inference,
        )

    @staticmethod
    def _root_symbols(model: Model, inference: InferenceResult) -> frozenset[str]:
        """Symbols a request can actually bind: those appearing on inputs.

        Internally generated symbols (e.g. the inferred dimension of a
        ``reshape``) are derived through equalities and must not extend the
        enumeration domain.
        """

        roots: set[str] = set()
        for spec in model.inputs:
            for dimension in inference.tensors[spec.name].shape:
                roots.update(dimension.symbols())
        return frozenset(roots)

    # ------------------------------------------------------------------
    # Branch-peak evidence
    # ------------------------------------------------------------------

    def _branch_peaks(
        self,
        steps: tuple[CapacityStep, ...],
        enumeration: "_Enumeration",
    ) -> list[BranchPeak]:
        if not enumeration.enumerable or enumeration.bindings_inference is None:
            return []
        inference = enumeration.bindings_inference
        peaks: list[BranchPeak] = []
        for step in steps:
            if step.upper_bytes is None or step.achievable_bytes is None:
                continue
            if step.upper_bytes <= step.achievable_bytes:
                continue
            witnesses: dict[str, Mapping[str, int]] = {}
            incompatible: set[str] = set()
            for name in step.tensors:
                witness = enumeration.tensor_witness.get(name)
                if witness is None:
                    continue
                witnesses[name] = witness
                # Re-project this tensor's own maximizing binding over the
                # whole live set.  When the other live tensors cannot sit at
                # their own maxima under that binding, the independent maxima
                # are mutually exclusive and the summed upper bound is a
                # branch peak no single request can reach.
                projected = sum(_tensor_bytes(other, witness, inference) for other in step.tensors)
                if projected < step.upper_bytes:
                    incompatible.add(name)
            # A single live tensor cannot have a cross-tensor branch peak:
            # any remaining gap is the interval analysis abstracting a
            # relational constraint, which the achievable joint peak already
            # reports directly rather than as incompatible branches.
            if len(step.tensors) < 2 or not incompatible:
                continue
            peaks.append(
                BranchPeak(
                    step.step,
                    tuple(sorted(incompatible)),
                    step.upper_bytes,
                    step.achievable_bytes,
                    {name: witnesses[name] for name in sorted(witnesses)},
                    "independent tensor maxima require mutually exclusive bindings; "
                    "the conservative sum overstates any single request",
                )
            )
        return peaks


def _tensor_bytes(name: str, bindings: Mapping[str, int], inference: InferenceResult) -> int:
    info = inference.tensors[name]
    elements = 1
    for dimension in info.shape:
        value = dimension.evaluate(bindings)
        if value is None:
            raise ValueError(f"tensor {name!r} is not concrete under the supplied binding")
        elements *= value
    return elements * DTYPE_BYTES[info.dtype]


@dataclass(frozen=True, slots=True)
class _Enumeration:
    enumerable: bool
    reason: str | None
    joint_by_step: Mapping[int, int]
    peak_bytes: int | None
    peak_step: int
    peak_scenario: PeakScenario | None
    lower_scenario: PeakScenario | None
    feasible_points: int
    tensor_witness: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    # Inference handle retained for witness re-projection; not serialized.
    bindings_inference: InferenceResult | None = field(repr=False, compare=False, default=None)

    @classmethod
    def unenumerable(cls, reason: str) -> "_Enumeration":
        return cls(False, reason, {}, None, -1, None, None, 0, {}, None)
