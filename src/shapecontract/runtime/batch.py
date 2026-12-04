"""Isolated batch preparation and execution over one immutable model."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from threading import Event, Lock
from time import monotonic
from typing import Callable, Iterable, Mapping, Sequence

from ..diagnostics.errors import ContractError
from .tensor import Tensor


class BatchState(str, Enum):
    PENDING = "pending"
    PREPARING = "preparing"
    PREPARED = "prepared"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATES = frozenset({BatchState.SUCCEEDED, BatchState.FAILED, BatchState.CANCELLED})


@dataclass(frozen=True, slots=True)
class BatchRequest:
    request_id: str
    inputs: Mapping[str, Tensor]
    budget_bytes: int | None = None
    outputs: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("batch request id must not be empty")


@dataclass(frozen=True, slots=True)
class Transition:
    request_id: str
    previous: BatchState
    current: BatchState
    sequence: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class BatchOutcome:
    request_id: str
    state: BatchState
    result: object | None = None
    error: ContractError | None = None


@dataclass(frozen=True, slots=True)
class BatchResult:
    outcomes: tuple[BatchOutcome, ...]
    transitions: tuple[Transition, ...]

    @property
    def succeeded(self) -> tuple[BatchOutcome, ...]:
        return tuple(item for item in self.outcomes if item.state == BatchState.SUCCEEDED)

    @property
    def failed(self) -> tuple[BatchOutcome, ...]:
        return tuple(item for item in self.outcomes if item.state == BatchState.FAILED)

    def by_id(self) -> Mapping[str, BatchOutcome]:
        return {item.request_id: item for item in self.outcomes}


class BatchCancellation:
    def __init__(self) -> None:
        self._global = Event()
        self._lock = Lock()
        self._requests: set[str] = set()

    def cancel_all(self) -> None:
        self._global.set()

    def cancel(self, request_id: str) -> None:
        with self._lock:
            self._requests.add(request_id)

    def is_cancelled(self, request_id: str) -> bool:
        if self._global.is_set():
            return True
        with self._lock:
            return request_id in self._requests


class _Journal:
    def __init__(self, request_ids: Iterable[str]) -> None:
        self._lock = Lock()
        self._start = monotonic()
        self._sequence = 0
        self._states = {request_id: BatchState.PENDING for request_id in request_ids}
        self._transitions: list[Transition] = []

    def state(self, request_id: str) -> BatchState:
        with self._lock:
            return self._states[request_id]

    def move(self, request_id: str, current: BatchState) -> None:
        with self._lock:
            previous = self._states[request_id]
            if previous in TERMINAL_STATES:
                raise RuntimeError(f"request {request_id} is already terminal: {previous.value}")
            if current not in _allowed(previous):
                raise RuntimeError(f"illegal batch transition {previous.value} -> {current.value}")
            self._sequence += 1
            self._states[request_id] = current
            self._transitions.append(
                Transition(
                    request_id,
                    previous,
                    current,
                    self._sequence,
                    monotonic() - self._start,
                )
            )

    def snapshot(self) -> tuple[Transition, ...]:
        with self._lock:
            return tuple(self._transitions)


def _allowed(state: BatchState) -> frozenset[BatchState]:
    return {
        BatchState.PENDING: frozenset({BatchState.PREPARING, BatchState.CANCELLED}),
        BatchState.PREPARING: frozenset({BatchState.PREPARED, BatchState.FAILED, BatchState.CANCELLED}),
        BatchState.PREPARED: frozenset({BatchState.RUNNING, BatchState.CANCELLED}),
        BatchState.RUNNING: frozenset({BatchState.SUCCEEDED, BatchState.FAILED, BatchState.CANCELLED}),
    }.get(state, frozenset())


class BatchRunner:
    """Run requests concurrently without sharing bindings or partial results.

    The supplied model exposes ``prepare`` and ``run_prepared``.  Plan cache
    sharing is allowed because its public commit is atomic; request inputs,
    bindings, errors and outputs remain owned by one worker.
    """

    def __init__(self, model, *, workers: int = 4) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.model = model
        self.workers = workers

    def run(
        self,
        requests: Sequence[BatchRequest],
        *,
        cancellation: BatchCancellation | None = None,
        transition_hook: Callable[[Transition], None] | None = None,
    ) -> BatchResult:
        cancellation = cancellation or BatchCancellation()
        request_ids = [item.request_id for item in requests]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("batch request ids must be unique")
        journal = _Journal(request_ids)
        outcomes: dict[str, BatchOutcome] = {}

        def move(request_id: str, state: BatchState) -> None:
            before = len(journal.snapshot())
            journal.move(request_id, state)
            if transition_hook is not None:
                transition_hook(journal.snapshot()[before])

        def worker(request: BatchRequest) -> BatchOutcome:
            if cancellation.is_cancelled(request.request_id):
                move(request.request_id, BatchState.CANCELLED)
                return BatchOutcome(request.request_id, BatchState.CANCELLED)
            move(request.request_id, BatchState.PREPARING)
            try:
                prepared = self.model.prepare(
                    request.inputs,
                    outputs=request.outputs,
                    budget_bytes=request.budget_bytes,
                )
            except ContractError as error:
                move(request.request_id, BatchState.FAILED)
                return BatchOutcome(request.request_id, BatchState.FAILED, error=error)
            if cancellation.is_cancelled(request.request_id):
                move(request.request_id, BatchState.CANCELLED)
                return BatchOutcome(request.request_id, BatchState.CANCELLED)
            move(request.request_id, BatchState.PREPARED)
            move(request.request_id, BatchState.RUNNING)
            try:
                result = self.model.run_prepared(prepared)
            except ContractError as error:
                move(request.request_id, BatchState.FAILED)
                return BatchOutcome(request.request_id, BatchState.FAILED, error=error)
            if cancellation.is_cancelled(request.request_id):
                move(request.request_id, BatchState.CANCELLED)
                return BatchOutcome(request.request_id, BatchState.CANCELLED)
            move(request.request_id, BatchState.SUCCEEDED)
            return BatchOutcome(request.request_id, BatchState.SUCCEEDED, result=result)

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="shapecontract") as executor:
            futures: dict[Future[BatchOutcome], str] = {
                executor.submit(worker, request): request.request_id for request in requests
            }
            for future in as_completed(futures):
                request_id = futures[future]
                try:
                    outcomes[request_id] = future.result()
                except Exception:
                    # Programmer errors are not product ContractErrors.  Ensure
                    # journal state is terminal before re-raising to the caller.
                    state = journal.state(request_id)
                    if state not in TERMINAL_STATES:
                        move(request_id, BatchState.FAILED)
                    raise
        stable_outcomes = tuple(outcomes[request_id] for request_id in request_ids)
        return BatchResult(stable_outcomes, journal.snapshot())

