"""Versioned diagnostic envelopes with unknown-field preservation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .errors import ContractError, ErrorCode, Fact


CORE_FIELDS = frozenset({"version", "code", "message", "stage", "facts", "details", "conflict", "memory"})


@dataclass(frozen=True, slots=True)
class EnvelopeFact:
    fact_id: str
    message: str
    owner: str | None = None
    source: str | None = None
    origin: str = "unknown"
    extensions: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, payload: Mapping[str, Any]) -> "EnvelopeFact":
        known = {"id", "message", "owner", "source", "origin"}
        return cls(
            fact_id=str(payload.get("id", "unknown")),
            message=str(payload.get("message", "")),
            owner=None if payload.get("owner") is None else str(payload["owner"]),
            source=None if payload.get("source") is None else str(payload["source"]),
            origin=str(payload.get("origin", "unknown")),
            extensions={key: value for key, value in payload.items() if key not in known},
        )

    def to_dict(self, *, version: int = 2) -> dict[str, Any]:
        result = {
            "id": self.fact_id,
            "message": self.message,
            "owner": self.owner,
            "source": self.source,
        }
        if version >= 2:
            result["origin"] = self.origin
            result.update(self.extensions)
        return result


@dataclass(frozen=True, slots=True)
class DiagnosticEnvelope:
    version: int
    code: str
    message: str
    stage: str
    facts: tuple[EnvelopeFact, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)
    conflict: Mapping[str, Any] | None = None
    memory: Mapping[str, Any] | None = None
    extensions: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_error(
        cls,
        error: ContractError,
        *,
        version: int = 2,
        conflict: Mapping[str, Any] | None = None,
        memory: Mapping[str, Any] | None = None,
    ) -> "DiagnosticEnvelope":
        facts = tuple(
            EnvelopeFact(
                fact.fact_id,
                fact.message,
                fact.owner,
                None if fact.source is None else fact.source.render(),
                _origin_for(fact),
                extensions=dict(fact.data),
            )
            for fact in error.facts
        )
        conflict_payload = conflict if conflict is not None else getattr(error, "conflict", None)
        return cls(
            version,
            error.code.value,
            error.message,
            error.stage,
            facts,
            dict(error.details),
            None if conflict_payload is None else dict(conflict_payload),
            None if memory is None else dict(memory),
        )

    @classmethod
    def parse(cls, payload: Mapping[str, Any]) -> "DiagnosticEnvelope":
        if not isinstance(payload, Mapping):
            raise TypeError("diagnostic envelope must be an object")
        version = int(payload.get("version", 1))
        if version < 1:
            raise ValueError("diagnostic version must be positive")
        raw_facts = payload.get("facts", [])
        if not isinstance(raw_facts, list):
            raise ValueError("facts must be a list")
        facts = tuple(
            EnvelopeFact.parse(item)
            for item in raw_facts
            if isinstance(item, Mapping)
        )
        details = payload.get("details") or {}
        if not isinstance(details, Mapping):
            raise ValueError("details must be an object")
        conflict = payload.get("conflict")
        memory = payload.get("memory")
        return cls(
            version=version,
            code=str(payload.get("code", "SC0000")),
            message=str(payload.get("message", "")),
            stage=str(payload.get("stage", "unknown")),
            facts=facts,
            details=dict(details),
            conflict=dict(conflict) if isinstance(conflict, Mapping) else None,
            memory=dict(memory) if isinstance(memory, Mapping) else None,
            extensions={key: value for key, value in payload.items() if key not in CORE_FIELDS},
        )

    def to_dict(self, *, target_version: int | None = None) -> dict[str, Any]:
        version = self.version if target_version is None else target_version
        if version not in {1, 2}:
            raise ValueError(f"unsupported diagnostic target version {version}")
        result: dict[str, Any] = {
            "version": version,
            "code": self.code,
            "message": self.message,
            "stage": self.stage,
            "facts": [fact.to_dict(version=version) for fact in sorted(self.facts, key=lambda item: item.fact_id)],
            "details": _stable(self.details),
        }
        if version >= 2:
            if self.conflict is not None:
                result["conflict"] = _stable(self.conflict)
            if self.memory is not None:
                result["memory"] = _stable(self.memory)
            for key, value in sorted(self.extensions.items()):
                if key not in result:
                    result[key] = _stable(value)
        return result

    def to_json(self, *, target_version: int | None = None, pretty: bool = False) -> str:
        separators = None if pretty else (",", ":")
        indent = 2 if pretty else None
        return json.dumps(
            self.to_dict(target_version=target_version),
            ensure_ascii=False,
            sort_keys=True,
            separators=separators,
            indent=indent,
        )

    def as_v1_view(self) -> Mapping[str, Any]:
        """Return exactly the fields old readers consumed."""

        payload = self.to_dict(target_version=1)
        return {
            "code": payload["code"],
            "message": payload["message"],
            "stage": payload["stage"],
            "facts": payload["facts"],
            "details": payload["details"],
        }


def round_trip(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    return DiagnosticEnvelope.parse(payload).to_dict()


def _origin_for(fact: Fact) -> str:
    if fact.fact_id.startswith("request:"):
        return "request"
    if fact.source is not None:
        return "model"
    return "derived"


def _stable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _stable(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_stable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)

