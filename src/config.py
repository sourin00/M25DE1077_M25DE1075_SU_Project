"""YAML config loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dict with attribute-style access (recursively)."""

    def __init__(self, d: dict[str, Any]):
        super().__init__()
        for k, v in d.items():
            self[k] = Config(v) if isinstance(v, dict) else v

    def __getattr__(self, item: str):
        try:
            return self[item]
        except KeyError as e:
            raise AttributeError(item) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    path = Path(path)
    with path.open("r") as f:
        raw = yaml.safe_load(f)
    return Config(raw)
