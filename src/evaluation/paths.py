from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def build_experiment_dir(
    dataset_name: str,
    model_name: str,
    results_path: str,
    exp_dir: Optional[str] = None,
    create: bool = False,
) -> Path:
    base_dir = Path(results_path) / dataset_name / model_name
    if exp_dir:
        exp_name = Path(exp_dir).name
        if exp_name.startswith("exp_"):
            target_dir = base_dir / exp_name
        else:
            target_dir = base_dir / f"exp_{exp_name}"
    else:
        timestamp = os.environ.get("RUN_TIMESTAMP") or datetime.now().strftime("%Y%m%d_%H%M%S")
        target_dir = base_dir / f"exp_{timestamp}"

    if create:
        target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def find_latest_experiment_dir(dataset_name: str, model_name: str, results_path: str) -> Path:
    base_dir = Path(results_path) / dataset_name / model_name
    candidates = [p for p in sorted(base_dir.glob("exp_*")) if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No experiment directory found under {base_dir}")
    return candidates[-1]


_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:api_key|api_url|base_url|secret|token|password|passwd|credential|private_key|cookie|auth|authorization)(?:$|_)",
    re.I,
)


def _is_secret_key(key: Any) -> bool:
    """规范化连字符/驼峰命名后匹配敏感键名，覆盖 X-API-Key/X-Auth-Token/Set-Cookie/accessToken 等同时保留 max_tokens。"""
    normalized = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", str(key))
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", normalized).strip("_").lower()
    return bool(_SECRET_KEY_RE.search(normalized))


def _strip_connection_secrets(mapping: Any) -> Any:
    if isinstance(mapping, dict):
        cleaned: Dict[str, Any] = {}
        for key, value in mapping.items():
            if _is_secret_key(key):
                continue
            cleaned[key] = _strip_connection_secrets(value)
        return cleaned
    if isinstance(mapping, list):
        return [_strip_connection_secrets(item) for item in mapping]
    return mapping


def save_config(
    output_dir: Path,
    dataset_config: Dict[str, Any],
    experiment_config: Dict[str, Any],
) -> None:
    # 对 dataset_config 与 experiment_config 全树递归脱敏（覆盖 llm_config/agent_config/headers/judge*）。
    config_data = {
        "dataset": dataset_config["dataset"],
        "dataset_config": _strip_connection_secrets(dict(dataset_config)),
        "experiment_config": _strip_connection_secrets(dict(experiment_config)),
    }

    (output_dir / "config.json").write_text(
        json.dumps(config_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def average_metrics(all_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not all_metrics:
        return {}

    # 只对数值（不含 bool）和嵌套 dict 做跨 repeat 平均，其它字段不进入 avg_metrics。
    avg: Dict[str, Any] = {}
    keys = set()
    for metric in all_metrics:
        keys.update(metric.keys())

    for key in sorted(keys):
        values = [metric.get(key) for metric in all_metrics if key in metric]
        non_null = [v for v in values if v is not None]
        if not non_null:
            continue
        first = non_null[0]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            numeric_values = [
                float(value)
                for value in non_null
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            ]
            avg[key] = sum(numeric_values) / len(numeric_values) if numeric_values else 0.0
        elif isinstance(first, dict):
            dict_values = [value for value in non_null if isinstance(value, dict)]
            avg[key] = average_metrics(dict_values)
    return avg
