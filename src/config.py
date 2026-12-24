"""Configuration helpers for the feedback and filter pipelines."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return _expand_env(config)


def resolve_model_config(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve credentials without exposing their values in validation errors."""
    config = _expand_env(entry)
    for key in ("model_name", "api_key", "api_url"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip() or re.search(r"\$\{[^}]+\}|\$[A-Za-z_]\w*", value):
            raise ValueError(f"Model configuration {key} is missing or has an unset environment variable")
    return config
