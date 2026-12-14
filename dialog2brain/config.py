from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    target = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def load_config(path: Path, overrides: list[str] | None = None) -> dict[str, Any]:
    path = path.resolve()
    config = yaml.safe_load(path.read_text()) or {}
    for override in overrides or []:
        key, raw_value = override.split("=", 1)
        _set_nested(config, key, yaml.safe_load(raw_value))
    config["_config_path"] = str(path)
    return copy.deepcopy(config)
