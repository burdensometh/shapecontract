"""Product facade joining import, proof, planning and execution."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

from .diagnostics.errors import ContractError, ErrorCode, Fact
from .graph.importer import import_model, load_model
from .graph.model import Model
from .graph.validation import AuditResult, GraphAuditor
from .inference.engine import InferenceEngine, InferenceResult
from .inference.explain import InferenceExplainer, ShapeTrace
from .memory.capacity import CapacityAnalyzer, CapacityEnvelope
from .memory.planner import MemoryPlan, MemoryPlanner
from .memory.timeline import MemoryTimeline, build_timeline
from .runtime.bindings import BoundRequest, RequestBinder
from .runtime.buffers import (
    AliasPolicy,
    BufferAdmission,
    OutputBuffer,
    admit_output_buffers,
    commit_buffer_outputs,
)
from .runtime.executor import Executor, FaultHooks
from .runtime.tensor import Tensor
from .verification.checker import DifferentialChecker, VerificationResult


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    bound: BoundRequest
    plan: MemoryPlan
    cache_hit: bool
    cache_key: str
    buffer_admission: BufferAdmission | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    outputs: Mapping[str, Tensor]
    bindings: Mapping[str, int]
    plan: MemoryPlan
    cache_hit: bool
    buffers: Mapping[str, OutputBuffer] | None = None
    buffer_admission: BufferAdmission | None = None


class _PlanCache:
    def __init__(self) -> None:
        self._lock = RLock()
        self._plans: dict[str, MemoryPlan] = {}

    def get(self, key: str) -> MemoryPlan | None:
        with self._lock:
            return self._plans.get(key)

    def commit(self, key: str, plan: MemoryPlan) -> MemoryPlan:
        with self._lock:
            return self._plans.setdefault(key, plan)

    def size(self) -> int:
        with self._lock:
            return len(self._plans)


def _first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _resolve_buffer_policy(
    alias_policy: AliasPolicy | str | bool | None,
    allow_input_overwrite: bool | None,
    allow_overwrite: bool | None,
    preserve_inputs: bool | None,
) -> tuple[AliasPolicy | str | bool | None, bool | None]:
    """Normalize the several policy spellings accepted by the facade."""

    if preserve_inputs is not None:
        return (
            AliasPolicy.PRESERVE_INPUTS if preserve_inputs else AliasPolicy.ACCEPT_OVERWRITE,
            None,
        )
    if allow_overwrite is not None:
        return alias_policy, bool(allow_overwrite)
    return alias_policy, allow_input_overwrite


class ContractModel:
    def __init__(self, model: Model) -> None:
        self.model = model
        self.inference: InferenceResult = InferenceEngine().infer(model)
        self._binder = RequestBinder()
        self._planner = MemoryPlanner()
        self._executor = Executor()
        self._checker = DifferentialChecker()
        self._cache = _PlanCache()
        self._identity = _model_identity(model)
        self._audit = GraphAuditor().audit(model)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, document: str = "<memory>") -> "ContractModel":
        return cls(import_model(payload, document=document))

    @classmethod
    def from_path(cls, path: str | Path) -> "ContractModel":
        return cls(load_model(path))

    @property
    def plan_cache_size(self) -> int:
        return self._cache.size()

    @property
    def audit(self) -> AuditResult:
        """Return the stable structural audit captured at model construction."""

        return self._audit

    def explain_shape(self, tensor: str) -> ShapeTrace:
        """Explain how one symbolic tensor shape depends on graph inputs."""

        return InferenceExplainer(self.model, self.inference).trace(tensor)

    def capacity(
        self,
        initial: Mapping[str, object] | None = None,
    ) -> CapacityEnvelope:
        """Build a conservative pre-request memory envelope.

        Values in ``initial`` may be concrete integers or Interval instances;
        the analyzer never substitutes this envelope for an actual request
        plan.
        """

        return CapacityAnalyzer().analyze(self.model, self.inference, initial)

    @staticmethod
    def timeline(prepared: PreparedRequest) -> MemoryTimeline:
        """Derive a deterministic explanation from an already chosen plan."""

        return build_timeline(prepared.plan)

    def describe_contract(self) -> Mapping[str, object]:
        """Return a value-free summary safe to expose before receiving inputs.

        Tensor data, request bindings and cache contents are intentionally
        excluded.  The summary is useful for admission services and error UIs
        that need the public contract without retaining a user request.
        """

        return {
            "name": self.model.name,
            "identity": self._identity,
            "inputs": [
                {
                    "name": item.name,
                    "shape": [str(dimension) for dimension in item.shape],
                    "dtype": item.dtype,
                    "layout": item.layout.value,
                    "upper_bounds": dict(sorted(item.upper_bounds.items())),
                }
                for item in self.model.inputs
            ],
            "outputs": [
                {
                    "name": name,
                    "shape": [str(dimension) for dimension in self.inference.tensors[name].shape],
                    "dtype": self.inference.tensors[name].dtype,
                    "layout": self.inference.tensors[name].layout.value,
                }
                for name in self.model.outputs
            ],
            "nodes": len(self.model.nodes),
            "symbols": sorted(self.inference.constraints.all_symbols()),
            "audit": {
                "ok": self._audit.ok,
                "errors": len(self._audit.errors()),
                "warnings": len(self._audit.issues) - len(self._audit.errors()),
            },
        }

    def prepare(
        self,
        inputs: Mapping[str, Tensor],
        *,
        budget_bytes: int | None = None,
        hooks: FaultHooks | None = None,
        output_buffers: Any = None,
        buffers: Any = None,
        outputs: Any = None,
        input_buffers: Any = None,
        alias_policy: AliasPolicy | str | bool | None = None,
        allow_input_overwrite: bool | None = None,
        allow_overwrite: bool | None = None,
        preserve_inputs: bool | None = None,
    ) -> PreparedRequest:
        """Validate and plan without allocating or executing numeric buffers.

        When ``output_buffers`` (or the ``buffers``/``outputs`` aliases) is
        supplied, the caller-owned output buffers are admitted -- capacity,
        dtype, layout, pairwise overlap and input-storage aliasing -- before
        any plan is committed or any buffer byte is written.  The admission
        is attached to the returned :class:`PreparedRequest` and reused by
        :meth:`run_prepared`.
        """

        hooks = hooks or FaultHooks()
        bound = self._binder.bind(self.model, self.inference, inputs)
        hooks.fire("after_bind", bound.inputs)
        buffer_admission = None
        targets = _first_not_none(output_buffers, buffers, outputs)
        if targets is not None:
            policy, overwrite = _resolve_buffer_policy(
                alias_policy, allow_input_overwrite, allow_overwrite, preserve_inputs
            )
            buffer_admission = admit_output_buffers(
                self.model,
                self.inference,
                bound.shapes,
                targets,
                tensors=bound.inputs,
                input_buffers=input_buffers,
                alias_policy=policy,
                allow_input_overwrite=overwrite,
            )
        key = self._cache_key(bound, budget_bytes)
        cached = self._cache.get(key)
        if cached is not None:
            return PreparedRequest(bound, cached, True, key, buffer_admission)
        plan = self._planner.plan(
            self.model,
            self.inference,
            bound.shapes,
            budget_bytes=budget_bytes,
        )
        hooks.fire("after_plan_before_commit", bound.inputs)
        committed = self._cache.commit(key, plan)
        return PreparedRequest(bound, committed, committed is not plan, key, buffer_admission)

    def run_prepared(
        self,
        prepared: PreparedRequest,
        *,
        hooks: FaultHooks | None = None,
        output_buffers: Any = None,
        buffers: Any = None,
        outputs: Any = None,
        input_buffers: Any = None,
        alias_policy: AliasPolicy | str | bool | None = None,
        allow_input_overwrite: bool | None = None,
        allow_overwrite: bool | None = None,
        preserve_inputs: bool | None = None,
    ) -> RunResult:
        # Buffer admission is a pre-execution gate: every capacity/layout/
        # overlap/alias violation raises here, before the executor touches any
        # operator or any caller buffer.
        targets = _first_not_none(output_buffers, buffers, outputs)
        if targets is not None:
            policy, overwrite = _resolve_buffer_policy(
                alias_policy, allow_input_overwrite, allow_overwrite, preserve_inputs
            )
            admission = admit_output_buffers(
                self.model,
                self.inference,
                prepared.bound.shapes,
                targets,
                tensors=prepared.bound.inputs,
                input_buffers=input_buffers,
                alias_policy=policy,
                allow_input_overwrite=overwrite,
            )
        else:
            admission = prepared.buffer_admission

        outputs = self._executor.execute(self.model, prepared.bound.inputs, hooks=hooks)
        for name, tensor in outputs.items():
            expected = prepared.bound.shapes[name]
            if tensor.shape != expected:
                raise ContractError(
                    ErrorCode.EXECUTION,
                    f"executor produced shape {tensor.shape} for {name!r}, inferred {expected}",
                    stage="execute",
                    facts=(Fact(f"output:{name}:shape", "executor and shape contract disagree", owner=name),),
                )
        if admission is not None:
            # All nodes succeeded; only now are caller buffers written.  The
            # commit itself is transactional and rolls back on failure.
            commit_buffer_outputs(admission, outputs)
            return RunResult(
                outputs,
                prepared.bound.bindings,
                prepared.plan,
                prepared.cache_hit,
                buffers=admission.targets,
                buffer_admission=admission,
            )
        return RunResult(outputs, prepared.bound.bindings, prepared.plan, prepared.cache_hit)

    def run(
        self,
        inputs: Mapping[str, Tensor],
        *,
        budget_bytes: int | None = None,
        hooks: FaultHooks | None = None,
        output_buffers: Any = None,
        buffers: Any = None,
        outputs: Any = None,
        input_buffers: Any = None,
        alias_policy: AliasPolicy | str | bool | None = None,
        allow_input_overwrite: bool | None = None,
        allow_overwrite: bool | None = None,
        preserve_inputs: bool | None = None,
    ) -> RunResult:
        targets = _first_not_none(output_buffers, buffers, outputs)
        prepared = self.prepare(
            inputs,
            budget_bytes=budget_bytes,
            hooks=hooks,
            output_buffers=targets,
            input_buffers=input_buffers,
            alias_policy=alias_policy,
            allow_input_overwrite=allow_input_overwrite,
            allow_overwrite=allow_overwrite,
            preserve_inputs=preserve_inputs,
        )
        return self.run_prepared(prepared, hooks=hooks)

    def run_into(
        self,
        inputs: Mapping[str, Tensor],
        output_buffers: Any,
        *,
        budget_bytes: int | None = None,
        hooks: FaultHooks | None = None,
        input_buffers: Any = None,
        alias_policy: AliasPolicy | str | bool | None = None,
        allow_input_overwrite: bool | None = None,
        allow_overwrite: bool | None = None,
        preserve_inputs: bool | None = None,
    ) -> RunResult:
        """Run one request and commit every output into caller-provided buffers."""

        return self.run(
            inputs,
            budget_bytes=budget_bytes,
            hooks=hooks,
            output_buffers=output_buffers,
            input_buffers=input_buffers,
            alias_policy=alias_policy,
            allow_input_overwrite=allow_input_overwrite,
            allow_overwrite=allow_overwrite,
            preserve_inputs=preserve_inputs,
        )

    # Descriptive alias for callers that prefer the buffer-centric name.
    run_with_output_buffers = run_into

    def run_with_buffers(
        self,
        inputs: Mapping[str, Tensor],
        *,
        output_buffers: Any = None,
        buffers: Any = None,
        outputs: Any = None,
        **options: Any,
    ) -> RunResult:
        """Run with caller-provided buffers under the ``buffers=`` spelling."""

        targets = _first_not_none(output_buffers, buffers, outputs)
        return self.run(inputs, output_buffers=targets, **options)

    def verify(self, result: RunResult, inputs: Mapping[str, Tensor]) -> VerificationResult:
        """Compare a completed run with the independent small-array executor."""

        return self._checker.compare(self.model, inputs, result.outputs)

    def _cache_key(self, bound: BoundRequest, budget_bytes: int | None) -> str:
        payload = {
            "model": self._identity,
            "shapes": sorted((name, list(shape)) for name, shape in bound.shapes.items()),
            "budget": budget_bytes,
        }
        return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _model_identity(model: Model) -> str:
    payload = {
        "name": model.name,
        "version": model.version,
        "inputs": [
            {
                "name": item.name,
                "shape": [str(dim) for dim in item.shape],
                "dtype": item.dtype,
                "layout": item.layout.value,
                "bounds": dict(sorted(item.upper_bounds.items())),
            }
            for item in model.inputs
        ],
        "nodes": [
            {
                "name": node.name,
                "op": node.op,
                "inputs": list(node.inputs),
                "outputs": list(node.outputs),
                "attrs": node.attrs,
            }
            for node in model.nodes
        ],
        "outputs": list(model.outputs),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

