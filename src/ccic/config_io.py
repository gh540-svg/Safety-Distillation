"""Read JSON as JSON: YAML 1.1 can misread JSON's 2e-05 as a string."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def read_config_mapping(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        if path.suffix.lower() == ".json":
            raise ValueError(f"Invalid JSON configuration: {path}") from None
        raw = yaml.safe_load(text)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return raw
