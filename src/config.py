"""Configuration helpers for the feedback and filter pipelines."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml


_ENV_TOKEN_RE = re.compile(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)")


def _expand_str_once(text: str) -> tuple[str, bool]:
    """单次展开原始模板里的 ${VAR}/$VAR；不递归展开环境变量值内部自带的 $。"""
    unresolved = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal unresolved
        var_name = match.group(1) or match.group(2)
        env_val = os.environ.get(var_name)
        if env_val is None:
            unresolved = True
            return match.group(0)
        return env_val

    return _ENV_TOKEN_RE.sub(_replace, text), unresolved


class _ExpandedDict(dict):
    """标记已做过一次环境变量展开的 dict，避免二次展开破坏含 $ 的密钥值。"""

    def __init__(self, *args: Any, unresolved_keys: set[str] | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._env_expanded = True
        self._unresolved_keys: set[str] = set(unresolved_keys or ())


def _expand_env(value: Any) -> Any:
    if isinstance(value, _ExpandedDict):
        return value
    if isinstance(value, str):
        expanded, _ = _expand_str_once(value)
        return expanded
    if isinstance(value, dict):
        unresolved_keys: set[str] = set()
        out: Dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(item, str):
                expanded, missing = _expand_str_once(item)
                out[key] = expanded
                if missing:
                    unresolved_keys.add(str(key))
            else:
                out[key] = _expand_env(item)
        return _ExpandedDict(out, unresolved_keys=unresolved_keys)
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
    if not isinstance(entry, dict):
        raise ValueError("Model configuration must be a mapping")
    if isinstance(entry, _ExpandedDict):
        config = _ExpandedDict(entry, unresolved_keys=entry._unresolved_keys)
        unresolved = set(entry._unresolved_keys)
    else:
        expanded = _expand_env(entry)
        unresolved = set(expanded._unresolved_keys) if isinstance(expanded, _ExpandedDict) else set()
        config = _ExpandedDict(expanded, unresolved_keys=unresolved)
    for key in ("model_name", "api_key", "api_url"):
        value = config.get(key)
        if key in unresolved or not isinstance(value, str) or not value.strip():
            raise ValueError(f"Model configuration {key} is missing or has an unset environment variable")
    return config
