"""Stable product errors and source-aware facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    from ..graph.model import SourceRef


class ErrorCode(str, Enum):
    MODEL_FORMAT = "SC1001"
    GRAPH_INVALID = "SC1002"
    OP_UNSUPPORTED = "SC1003"
    SHAPE_CONTRADICTION = "SC2001"
    SHAPE_UNRESOLVED = "SC2002"
    INPUT_MISSING = "SC3001"
    INPUT_EXTRA = "SC3002"
    INPUT_DTYPE = "SC3003"
    INPUT_LAYOUT = "SC3004"
    MEMORY_BUDGET = "SC4001"
    EXECUTION = "SC5001"
    FAULT_INJECTED = "SC9001"


@dataclass(frozen=True, slots=True)
class Fact:
    fact_id: str
    message: str
    source: SourceRef | None = None
    owner: str | None = None
    # Structured, machine-readable evidence (for example a broadcast
    # provenance record).  It is carried through envelopes as fact extensions
    # and never replaces the stable id/message/source fields.
    data: Mapping[str, Any] = field(default_factory=dict)

    @property
    def provenance(self) -> Mapping[str, Any] | None:
        """Return structured provenance attached to this fact, if any."""

        value = self.data.get("provenance") or self.data.get("broadcast")
        return value if isinstance(value, Mapping) else None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "id": self.fact_id,
            "message": self.message,
            "owner": self.owner,
            "source": None if self.source is None else self.source.render(),
        }
        if self.data:
            result["data"] = dict(self.data)
        return result


class ContractError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        stage: str,
        facts: Iterable[Fact] = (),
        details: Mapping[str, Any] | None = None,
        conflict: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.stage = stage
        self.facts = tuple(facts)
        self.details = dict(details or {})
        self.conflict = dict(conflict) if conflict is not None else None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "code": self.code.value,
            "message": self.message,
            "stage": self.stage,
            "facts": [fact.to_dict() for fact in self.facts],
            "details": self.details,
        }
        if self.conflict is not None:
            payload["conflict"] = self.conflict
        return payload

    def __str__(self) -> str:
        return f"{self.code.value} [{self.stage}] {self.message}"

