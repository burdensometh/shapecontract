"""Stable tensor aliases for positional-to-named protocol migrations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .model import Model


@dataclass(frozen=True, slots=True)
class AliasEntry:
    stable_id: str
    canonical_name: str
    aliases: tuple[str, ...] = ()
    legacy_position: int | None = None

    def accepts(self, name: str) -> bool:
        return name == self.canonical_name or name in self.aliases

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.stable_id,
            "name": self.canonical_name,
            "aliases": list(self.aliases),
        }
        if self.legacy_position is not None:
            result["position"] = self.legacy_position
        return result


@dataclass(frozen=True, slots=True)
class AliasConflict:
    alias: str
    owners: tuple[str, ...]
    message: str


@dataclass(frozen=True, slots=True)
class AliasTable:
    entries: tuple[AliasEntry, ...]
    version: int = 1
    extensions: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def for_model(
        cls,
        model: Model,
        aliases: Mapping[str, Iterable[str]] | None = None,
    ) -> "AliasTable":
        aliases = aliases or {}
        entries = []
        for position, spec in enumerate(model.inputs):
            names = tuple(sorted(set(str(name) for name in aliases.get(spec.name, ()) if name != spec.name)))
            entries.append(
                AliasEntry(
                    _stable_id(model.name, "input", position, spec.name),
                    spec.name,
                    names,
                    position,
                )
            )
        for position, name in enumerate(model.outputs):
            names = tuple(sorted(set(str(alias) for alias in aliases.get(name, ()) if alias != name)))
            entries.append(
                AliasEntry(
                    _stable_id(model.name, "output", position, name),
                    name,
                    names,
                    position,
                )
            )
        table = cls(tuple(entries))
        conflicts = table.conflicts()
        if conflicts:
            descriptions = "; ".join(item.message for item in conflicts)
            raise ValueError(f"alias table has collisions: {descriptions}")
        return table

    @classmethod
    def parse(cls, payload: Mapping[str, Any]) -> "AliasTable":
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("alias entries must be a list")
        entries = []
        for index, raw in enumerate(raw_entries):
            if not isinstance(raw, Mapping):
                raise ValueError(f"alias entry {index} must be an object")
            raw_aliases = raw.get("aliases", [])
            if not isinstance(raw_aliases, list):
                raise ValueError(f"alias entry {index} aliases must be a list")
            position = raw.get("position")
            entries.append(
                AliasEntry(
                    str(raw["id"]),
                    str(raw["name"]),
                    tuple(str(alias) for alias in raw_aliases),
                    None if position is None else int(position),
                )
            )
        known = {"version", "entries"}
        table = cls(
            tuple(entries),
            int(payload.get("version", 1)),
            {key: value for key, value in payload.items() if key not in known},
        )
        conflicts = table.conflicts()
        if conflicts:
            raise ValueError(conflicts[0].message)
        return table

    def conflicts(self) -> tuple[AliasConflict, ...]:
        owners: dict[str, list[str]] = {}
        for entry in self.entries:
            for name in (entry.canonical_name, *entry.aliases):
                owners.setdefault(name, []).append(entry.stable_id)
        return tuple(
            AliasConflict(
                alias,
                tuple(sorted(ids)),
                f"name {alias!r} belongs to {', '.join(sorted(ids))}",
            )
            for alias, ids in sorted(owners.items())
            if len(set(ids)) > 1
        )

    def resolve_name(self, name: str) -> AliasEntry:
        matches = [entry for entry in self.entries if entry.accepts(name)]
        if not matches:
            raise KeyError(f"unknown tensor alias {name!r}")
        if len(matches) != 1:
            raise ValueError(f"ambiguous tensor alias {name!r}")
        return matches[0]

    def resolve_position(self, position: int) -> AliasEntry:
        matches = [entry for entry in self.entries if entry.legacy_position == position]
        if not matches:
            raise KeyError(f"unknown legacy tensor position {position}")
        if len(matches) != 1:
            raise ValueError(f"ambiguous legacy tensor position {position}")
        return matches[0]

    def bind_named(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        result: dict[str, Any] = {}
        for supplied, value in values.items():
            entry = self.resolve_name(supplied)
            if entry.canonical_name in result:
                raise ValueError(f"tensor {entry.canonical_name!r} was supplied more than once")
            result[entry.canonical_name] = value
        return result

    def bind_positional(self, values: Sequence[Any]) -> Mapping[str, Any]:
        result: dict[str, Any] = {}
        for position, value in enumerate(values):
            entry = self.resolve_position(position)
            result[entry.canonical_name] = value
        expected = sum(entry.legacy_position is not None for entry in self.entries)
        if len(values) != expected:
            raise ValueError(f"received {len(values)} positional tensors, expected {expected}")
        return result

    def to_dict(self) -> dict[str, Any]:
        result = {
            "version": self.version,
            "entries": [entry.to_dict() for entry in sorted(self.entries, key=lambda item: item.stable_id)],
        }
        for key, value in sorted(self.extensions.items()):
            if key not in result:
                result[key] = value
        return result

    def digest(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _stable_id(model_name: str, kind: str, position: int, name: str) -> str:
    raw = f"{model_name}\0{kind}\0{position}\0{name}".encode("utf-8")
    return f"tensor-{hashlib.sha256(raw).hexdigest()[:20]}"

