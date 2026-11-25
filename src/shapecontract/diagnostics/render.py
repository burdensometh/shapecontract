"""Plain-text diagnostic rendering with deterministic source grouping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .envelope import DiagnosticEnvelope, EnvelopeFact


@dataclass(frozen=True, slots=True)
class RenderOptions:
    include_details: bool = True
    include_sources: bool = True
    include_extensions: bool = False
    indent: str = "  "


def render_text(envelope: DiagnosticEnvelope, options: RenderOptions | None = None) -> str:
    options = options or RenderOptions()
    lines = [f"{envelope.code} [{envelope.stage}] {envelope.message}"]
    grouped = group_facts(envelope.facts)
    for origin in ("request", "model", "derived", "unknown"):
        facts = grouped.get(origin, ())
        if not facts:
            continue
        lines.append(f"{origin} facts:")
        for fact in facts:
            source = f" @ {fact.source}" if options.include_sources and fact.source else ""
            owner = f" ({fact.owner})" if fact.owner else ""
            lines.append(f"{options.indent}{fact.fact_id}{owner}: {fact.message}{source}")
    if options.include_details and envelope.details:
        lines.append("details:")
        for key, value in sorted(envelope.details.items()):
            lines.append(f"{options.indent}{key}: {_compact(value)}")
    if envelope.conflict:
        lines.append(f"conflict: {_compact(envelope.conflict)}")
    if envelope.memory:
        lines.append(f"memory: {_compact(envelope.memory)}")
    if options.include_extensions and envelope.extensions:
        lines.append("extensions:")
        for key, value in sorted(envelope.extensions.items()):
            lines.append(f"{options.indent}{key}: {_compact(value)}")
    return "\n".join(lines)


def group_facts(facts: Iterable[EnvelopeFact]) -> Mapping[str, tuple[EnvelopeFact, ...]]:
    grouped: dict[str, list[EnvelopeFact]] = {}
    for fact in facts:
        grouped.setdefault(fact.origin, []).append(fact)
    return {
        origin: tuple(sorted(items, key=lambda item: (item.owner or "", item.fact_id)))
        for origin, items in sorted(grouped.items())
    }


def _compact(value) -> str:
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key}={_compact(item)}" for key, item in sorted(value.items())) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_compact(item) for item in value) + "]"
    return repr(value)

