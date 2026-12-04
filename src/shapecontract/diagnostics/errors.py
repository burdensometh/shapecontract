"""Stable product errors and source-aware facts."""

from __future__ import annotations

from dataclasses import dataclass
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
    BUFFER_CAPACITY = "SC3005"
    BUFFER_LAYOUT = "SC3006"
    BUFFER_OVERLAP = "SC3007"
    BUFFER_ALIAS = "SC3008"
    BUFFER_INVALID = "SC3009"
    MEMORY_BUDGET = "SC4001"
    EXECUTION = "SC5001"
    BUFFER_COMMIT = "SC5002"
    FAULT_INJECTED = "SC9001"

    # Stable alternative names for the external output-buffer contract.  They
    # are enum aliases of the canonical codes above so callers can refer to
    # the failure by the vocabulary their contract uses.
    OUTPUT_BUFFER_CAPACITY = "SC3005"
    BUFFER_TOO_SMALL = "SC3005"
    OUTPUT_BUFFER_TOO_SMALL = "SC3005"
    INSUFFICIENT_BUFFER = "SC3005"
    INSUFFICIENT_CAPACITY = "SC3005"
    BUFFER_CAPACITY_EXCEEDED = "SC3005"
    BUFFER_LAYOUT_MISMATCH = "SC3006"
    BUFFER_DTYPE = "SC3006"
    BUFFER_DTYPE_MISMATCH = "SC3006"
    OUTPUT_BUFFER_LAYOUT = "SC3006"
    LAYOUT_MISMATCH = "SC3006"
    OUTPUT_OVERLAP = "SC3007"
    OUTPUT_BUFFER_OVERLAP = "SC3007"
    BUFFER_RANGE_OVERLAP = "SC3007"
    OVERLAPPING_OUTPUT_BUFFERS = "SC3007"
    OVERLAPPING_BUFFERS = "SC3007"
    BUFFER_OVERLAP_DETECTED = "SC3007"
    OUTPUT_BUFFERS_OVERLAP = "SC3007"
    INPUT_OUTPUT_ALIAS = "SC3008"
    BUFFER_ALIAS_CONFLICT = "SC3008"
    OVERWRITE_NOT_ACCEPTED = "SC3008"
    INPUT_BUFFER_ALIAS = "SC3008"
    BUFFER_ALIAS_NOT_ALLOWED = "SC3008"
    ALIAS_NOT_ACCEPTED = "SC3008"
    INPUT_OUTPUT_STORAGE_ALIAS = "SC3008"
    INVALID_OUTPUT_BUFFER = "SC3009"
    BUFFER_NOT_WRITABLE = "SC3009"
    BUFFER_PROTOCOL_INVALID = "SC3009"
    BUFFER_BACKING_INVALID = "SC3009"
    BUFFER_WRITE_FAILED = "SC5002"
    OUTPUT_BUFFER_COMMIT_FAILED = "SC5002"


@dataclass(frozen=True, slots=True)
class Fact:
    fact_id: str
    message: str
    source: SourceRef | None = None
    owner: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.fact_id,
            "message": self.message,
            "owner": self.owner,
            "source": None if self.source is None else self.source.render(),
        }


class ContractError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        stage: str,
        facts: Iterable[Fact] = (),
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.stage = stage
        self.facts = tuple(facts)
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "stage": self.stage,
            "facts": [fact.to_dict() for fact in self.facts],
            "details": self.details,
        }

    def __str__(self) -> str:
        return f"{self.code.value} [{self.stage}] {self.message}"

