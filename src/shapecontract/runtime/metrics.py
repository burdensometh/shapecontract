"""Thread-safe request metrics without retaining tensor values."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any, Mapping

from ..diagnostics.errors import ContractError


@dataclass(frozen=True, slots=True)
class RequestMeasurement:
    request_id: str
    stage: str
    elapsed_seconds: float
    peak_bytes: int | None
    cache_hit: bool | None
    error_code: str | None


@dataclass(frozen=True, slots=True)
class MetricsSnapshot:
    requests: int
    successes: int
    failures: int
    cache_hits: int
    cache_misses: int
    peak_bytes_max: int
    stage_seconds: Mapping[str, float]
    errors: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "successes": self.successes,
            "failures": self.failures,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "peak_bytes_max": self.peak_bytes_max,
            "stage_seconds": dict(sorted(self.stage_seconds.items())),
            "errors": dict(sorted(self.errors.items())),
        }


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = Lock()
        self._requests = 0
        self._successes = 0
        self._failures = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._peak_bytes = 0
        self._stage_seconds: Counter[str] = Counter()
        self._errors: Counter[str] = Counter()

    def record(self, measurement: RequestMeasurement) -> None:
        if measurement.elapsed_seconds < 0:
            raise ValueError("elapsed time must not be negative")
        with self._lock:
            self._requests += 1
            self._stage_seconds[measurement.stage] += measurement.elapsed_seconds
            if measurement.error_code is None:
                self._successes += 1
            else:
                self._failures += 1
                self._errors[measurement.error_code] += 1
            if measurement.cache_hit is True:
                self._cache_hits += 1
            elif measurement.cache_hit is False:
                self._cache_misses += 1
            if measurement.peak_bytes is not None:
                self._peak_bytes = max(self._peak_bytes, measurement.peak_bytes)

    def snapshot(self) -> MetricsSnapshot:
        with self._lock:
            return MetricsSnapshot(
                self._requests,
                self._successes,
                self._failures,
                self._cache_hits,
                self._cache_misses,
                self._peak_bytes,
                dict(self._stage_seconds),
                dict(self._errors),
            )


class TimedRun:
    def __init__(self, registry: MetricsRegistry, request_id: str) -> None:
        self.registry = registry
        self.request_id = request_id
        self.started = 0.0

    def __enter__(self) -> "TimedRun":
        self.started = monotonic()
        return self

    def success(self, result) -> None:
        self.registry.record(
            RequestMeasurement(
                self.request_id,
                "complete",
                monotonic() - self.started,
                result.plan.peak.nbytes,
                result.cache_hit,
                None,
            )
        )

    def failure(self, error: ContractError) -> None:
        self.registry.record(
            RequestMeasurement(
                self.request_id,
                error.stage,
                monotonic() - self.started,
                None,
                None,
                error.code.value,
            )
        )

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if isinstance(exc, ContractError):
            self.failure(exc)
        return False

