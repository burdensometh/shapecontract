"""Memory admission decisions shared by symbolic and concrete requests."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import Lock
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from ..memory.capacity import CapacityEnvelope
    from ..memory.planner import MemoryPlan


class AdmissionStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DEFERRED = "deferred"


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    status: AdmissionStatus
    requested_bytes: int | None
    available_bytes: int
    reserved_bytes: int
    reason: str
    token: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "requested_bytes": self.requested_bytes,
            "available_bytes": self.available_bytes,
            "reserved_bytes": self.reserved_bytes,
            "reason": self.reason,
            "token": self.token,
        }


@dataclass(frozen=True, slots=True)
class Reservation:
    token: str
    request_id: str
    bytes: int


class AdmissionController:
    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity_bytes = capacity_bytes
        self._lock = Lock()
        self._sequence = 0
        self._reservations: dict[str, Reservation] = {}

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return sum(item.bytes for item in self._reservations.values())

    def symbolic(self, envelope: CapacityEnvelope) -> AdmissionDecision:
        with self._lock:
            reserved = sum(item.bytes for item in self._reservations.values())
            available = self.capacity_bytes - reserved
        if envelope.peak_lower_bytes > available:
            return AdmissionDecision(
                AdmissionStatus.REJECTED,
                envelope.peak_lower_bytes,
                available,
                reserved,
                "even the symbolic lower bound exceeds available memory",
            )
        if envelope.peak_upper_bytes is None:
            return AdmissionDecision(
                AdmissionStatus.DEFERRED,
                None,
                available,
                reserved,
                "symbolic peak has no finite upper bound; wait for concrete shapes",
            )
        if envelope.peak_upper_bytes > available:
            return AdmissionDecision(
                AdmissionStatus.DEFERRED,
                envelope.peak_upper_bytes,
                available,
                reserved,
                "conservative upper bound exceeds memory but some concrete bindings may fit",
            )
        return AdmissionDecision(
            AdmissionStatus.ACCEPTED,
            envelope.peak_upper_bytes,
            available,
            reserved,
            "every binding covered by the envelope fits available memory",
        )

    def reserve(self, request_id: str, plan: MemoryPlan) -> AdmissionDecision:
        if not request_id:
            raise ValueError("request id must not be empty")
        requested = plan.peak.nbytes
        with self._lock:
            if any(item.request_id == request_id for item in self._reservations.values()):
                raise ValueError(f"request {request_id!r} already has a reservation")
            reserved = sum(item.bytes for item in self._reservations.values())
            available = self.capacity_bytes - reserved
            if requested > available:
                return AdmissionDecision(
                    AdmissionStatus.REJECTED,
                    requested,
                    available,
                    reserved,
                    "concrete plan exceeds currently available memory",
                )
            self._sequence += 1
            token = f"reservation-{self._sequence:016x}"
            self._reservations[token] = Reservation(token, request_id, requested)
            return AdmissionDecision(
                AdmissionStatus.ACCEPTED,
                requested,
                available,
                reserved + requested,
                "concrete plan reserved",
                token,
            )

    def release(self, token: str) -> Reservation:
        with self._lock:
            try:
                return self._reservations.pop(token)
            except KeyError as exc:
                raise KeyError(f"unknown reservation token {token!r}") from exc

    def reservations(self) -> Mapping[str, Reservation]:
        with self._lock:
            return dict(sorted(self._reservations.items()))

