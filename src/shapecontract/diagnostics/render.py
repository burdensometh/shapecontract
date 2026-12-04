"""Plain-text diagnostic rendering with deterministic source grouping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .envelope import DiagnosticEnvelope, EnvelopeFact


@dataclass(frozen=True, slots=True)
class RenderOptions:
    include_details: bool = True
    include_sources: bool = True
    include_extensions: bool = False
    indent: str = "  "


# Structured broadcast payload keys are rendered by the dedicated broadcast
# section below; keeping them out of the generic details dump avoids flooding
# the text view with nested provenance objects.
_BROADCAST_DETAIL_KEYS = frozenset(
    {"broadcast_conflicts", "conflicts", "conflict_count", "conflict_kind", "minimal_fact_ids"}
)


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
    broadcast_conflict = (
        envelope.conflict
        if isinstance(envelope.conflict, Mapping) and envelope.conflict.get("kind") == "broadcast"
        else None
    )
    if options.include_details and envelope.details:
        detail_items = [
            (key, value)
            for key, value in sorted(envelope.details.items())
            if broadcast_conflict is None or key not in _BROADCAST_DETAIL_KEYS
        ]
        if detail_items:
            lines.append("details:")
            for key, value in detail_items:
                lines.append(f"{options.indent}{key}: {_compact(value)}")
    if broadcast_conflict is not None:
        lines.extend(_render_broadcast_conflict(broadcast_conflict, options.indent))
    elif envelope.conflict:
        lines.append(f"conflict: {_compact(envelope.conflict)}")
    if envelope.memory:
        lines.append(f"memory: {_compact(envelope.memory)}")
    if options.include_extensions and envelope.extensions:
        lines.append("extensions:")
        for key, value in sorted(envelope.extensions.items()):
            lines.append(f"{options.indent}{key}: {_compact(value)}")
    return "\n".join(lines)


def _render_broadcast_conflict(conflict: Mapping[str, Any], indent: str) -> list[str]:
    conditions = conflict.get("conditions") or ()
    lines = [f"broadcast conflicts ({len(conditions)}):"]
    for condition in conditions:
        if not isinstance(condition, Mapping):
            continue
        provenance = condition.get("provenance")
        provenance = provenance if isinstance(provenance, Mapping) else {}
        node = condition.get("node") or provenance.get("node") or "?"
        op = provenance.get("op")
        axis = condition.get("axis", provenance.get("axis", "?"))
        left = condition.get("left") if isinstance(condition.get("left"), Mapping) else {}
        right = condition.get("right") if isinstance(condition.get("right"), Mapping) else {}
        left_loc = _side_location(left)
        right_loc = _side_location(right)
        op_text = f" {op}" if op else ""
        lines.append(
            f"{indent}- {condition.get('fact_id', '?')}: node {node!r}{op_text} "
            f"axis {axis}: {left_loc} vs {right_loc}"
        )
        source = provenance.get("source")
        if source:
            lines.append(f"{indent}  source: {source}")
        for side in (left, right):
            trace = side.get("trace") if isinstance(side, Mapping) else None
            if isinstance(trace, list):
                hops = [
                    link
                    for link in trace
                    if isinstance(link, Mapping) and link.get("rule") != "broadcast"
                ]
                if hops:
                    chain = " <- ".join(
                        f"{link.get('tensor')}[axis {link.get('axis')}]"
                        f" via {link.get('node')}.{link.get('rule')}"
                        if link.get("node")
                        else f"{link.get('tensor')}[axis {link.get('axis')}] via {link.get('rule')}"
                        for link in hops
                    )
                    lines.append(f"{indent}  propagation: {chain}")
    fact_ids = conflict.get("fact_ids")
    if fact_ids:
        lines.append(f"{indent}minimal facts: {', '.join(str(item) for item in fact_ids)}")
    return lines


def _side_location(side: Mapping[str, Any]) -> str:
    tensor = side.get("tensor", "?")
    axis = side.get("tensor_axis", side.get("axis", "?"))
    expression = side.get("expression")
    value = side.get("value")
    text = f"{tensor}[axis {axis}]"
    if expression is not None and value is not None and str(expression) != str(value):
        text += f" ({expression}={value})"
    elif value is not None:
        text += f" extent {value}"
    return text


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

