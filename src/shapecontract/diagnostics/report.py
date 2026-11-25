from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import ContractError


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    error: ContractError

    def to_dict(self) -> dict[str, Any]:
        payload = self.error.to_dict()
        payload["summary"] = self.summary()
        return payload

    def summary(self) -> str:
        facts = sorted(self.error.facts, key=lambda item: item.fact_id)
        if not facts:
            return str(self.error)
        rendered = "; ".join(f"{fact.fact_id}: {fact.message}" for fact in facts)
        return f"{self.error.code.value} {self.error.message}: {rendered}"

