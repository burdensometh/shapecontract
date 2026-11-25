"""The real v1 writer retained for producing compatibility fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def dump_v1(model: Mapping[str, Any], path: str | Path) -> None:
    """Write the positional v1 protocol exactly as legacy clients did."""

    payload = {
        "version": 1,
        "name": model.get("name", "legacy-model"),
        "inputs": [list(item) for item in model.get("inputs", [])],
        "nodes": [dict(item) for item in model.get("nodes", [])],
        "outputs": list(model.get("outputs", [])),
    }
    Path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

