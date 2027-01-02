"""Minimal shared helpers for the standardized QA evaluation flow."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List

import yaml

from src.config import _ExpandedDict, _expand_env
from src.dataloader import load_dataset

logger = logging.getLogger(__name__)


def _expand_env_vars(value: Any) -> Any:
    return _expand_env(value)


def _coerce_int(value: Any, default: int, field_name: str) -> int:
    if value is None:
        return default
    if isinstance(value, (bool, float)):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__} {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc


def load_experiment_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, encoding="utf-8") as file:
        raw_loaded = yaml.safe_load(file)
    if raw_loaded is None:
        raw_loaded = {}
    if not isinstance(raw_loaded, dict):
        raise ValueError(f"Experiment config {config_path!r} must be a YAML mapping")
    config = _expand_env_vars(raw_loaded)

    raw_llm = config.get("llm")
    if raw_llm is not None and not isinstance(raw_llm, dict):
        raise ValueError("experiment_config.llm must be a mapping")
    llm_config = _ExpandedDict(
        raw_llm or {},
        unresolved_keys=getattr(raw_llm, "_unresolved_keys", None),
    )

    repeats = _coerce_int(config.get("repeats"), 1, "experiment_config.repeats")
    seed = _coerce_int(config.get("seed"), 42, "experiment_config.seed")
    protocol = config.get("protocol")

    # agent(智能体评测)模式:predictor 仅允许 None 或 "agent"（拼写错误立即报错而非静默回退）。
    predictor = config.get("predictor")
    if predictor not in (None, "agent"):
        raise ValueError(f"Unknown experiment_config.predictor: {predictor!r}; expected 'agent' or null")
    agent_mode = predictor == "agent"
    raw_agent = config.get("agent")
    if raw_agent is not None and not isinstance(raw_agent, dict):
        raise ValueError("experiment_config.agent must be a mapping")
    agent_config = _ExpandedDict(
        raw_agent or {},
        unresolved_keys=getattr(raw_agent, "_unresolved_keys", None),
    )
    if agent_mode:
        # agent 模式与采样协议互斥:agent 内部自定采样,protocol 权威表不再适用。
        if protocol is not None:
            logger.info("predictor=agent:忽略 protocol,采样由 agent 内部决定。")
            protocol = None
        # repeats 固定为 1(agent 若要多次采样/投票由其内部实现)。
        repeats = 1

    # 设了协议:采样参数(temperature/top_p/max_tokens/enable_thinking)由协议权威表覆盖，
    # repeats 取协议的 n_samples(direct/direct_think/cot→1, del_tom→8)，忽略 config 的 repeats。
    if protocol is not None:
        from src.evaluation.protocols import llm_overrides_for, repeats_for

        llm_config.update(llm_overrides_for(protocol))
        derived_repeats = repeats_for(protocol, repeats)
        if derived_repeats != repeats:
            logger.info(
                f"Protocol '{protocol}': repeats overridden {repeats} -> {derived_repeats} (= n_samples)."
            )
        repeats = derived_repeats
        logger.info(f"Protocol '{protocol}': llm sampling overridden to {llm_overrides_for(protocol)}.")

    if repeats < 1:
        raise ValueError(f"experiment_config.repeats must be >= 1, got {repeats!r}")

    max_samples = _coerce_int(config.get("max_samples"), 0, "experiment_config.max_samples")
    if max_samples < 0:
        raise ValueError(f"experiment_config.max_samples must be >= 0, got {max_samples!r}")

    raw_datasets = config.get("datasets")
    if raw_datasets is None:
        datasets_list: List[str] = []
    elif isinstance(raw_datasets, list) and all(isinstance(d, str) and d.strip() for d in raw_datasets):
        datasets_list = [d.strip() for d in raw_datasets]
    else:
        raise ValueError("experiment_config.datasets must be a list of non-empty dataset names")

    dataset_variants = config.get("dataset_variants") or {}
    if not isinstance(dataset_variants, dict):
        raise ValueError("experiment_config.dataset_variants must be a mapping")
    normalized_variants = {}
    for dataset_name, variants in dataset_variants.items():
        if not isinstance(variants, list) or not variants or not all(isinstance(item, str) and item for item in variants):
            raise ValueError(f"dataset_variants.{dataset_name} must be a non-empty string list")
        normalized_variants[str(dataset_name)] = list(dict.fromkeys(variants))

    judge_version = config.get("judge_version")
    if judge_version is not None:
        from src.evaluation.open_judge import get_rubric_judge_preset

        judge_version = get_rubric_judge_preset(judge_version)["version"]

    scoring_version = config.get("scoring_version")
    if scoring_version is not None:
        from src.evaluation.protocols import normalize_scoring_version

        scoring_version = normalize_scoring_version(scoring_version)

    return {
        "llm_config": llm_config,
        "repeats": repeats,
        "seed": seed,
        "max_samples": max_samples,
        "normalized_datasets_path": config.get("normalized_datasets_path") or "datasets",
        "results_path": config.get("results_path") or "results",
        "figures_path": config.get("figures_path") or "figures",
        # judge 参数默认由各数据集 tasks/<DS>/config.yaml 管理；此处仅支持可选预设版本覆盖(v1/v2)。
        "judge_version": judge_version,
        "scoring_version": scoring_version,
        "protocol": protocol,
        # stage 与 datasets 由配置驱动:stage 控制 predict/metric/all,datasets 供 run_eval 批量评测。
        "stage": config.get("stage") or "all",
        "datasets": datasets_list,
        "dataset_variants": normalized_variants,
        # agent(智能体)评测:agent_mode 标识走远程黑盒 HTTP 端点;agent_config 为 agent 段(api_url/api_key/超时/并发)。
        "agent_mode": agent_mode,
        "agent_config": agent_config,
    }


def _prepare_client_config(llm_config: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(llm_config, _ExpandedDict):
        expanded = llm_config
    else:
        expanded = _expand_env_vars(dict(llm_config))
    unresolved = getattr(expanded, "_unresolved_keys", set())
    for key in ("model_name", "api_key", "api_url", "base_url"):
        if key in unresolved:
            raise ValueError(f"Model configuration {key} contains an unset environment variable")
    return dict(expanded)


def create_llm_client(llm_config: Dict[str, Any]) -> Any:
    config = _prepare_client_config(llm_config)
    from src.llm import StructureClient

    return StructureClient.from_config(config)


def create_content_client(llm_config: Dict[str, Any]) -> Any:
    config = _prepare_client_config(llm_config)
    from src.llm import ContentClient

    return ContentClient.from_config(config)


def load_and_limit_data(
    subset: str,
    datasets_root: str = "datasets",
    max_samples: int = 0,
    seed: int = 42,
    allowed_variants: List[str] | None = None,
) -> List[Dict[str, Any]]:
    import random

    data = load_dataset(subset, datasets_root=datasets_root)
    if allowed_variants:
        allowed = set(allowed_variants)
        before = len(data)
        data = [row for row in data if (row.get("meta") or {}).get("variant") in allowed]
        logger.info(
            "Variant filter for %s: allowed=%s, rows=%d/%d",
            subset,
            sorted(allowed),
            len(data),
            before,
        )
        if not data:
            raise ValueError(f"Variant filter removed every row for {subset}: {sorted(allowed)}")
    if max_samples > 0:
        data = random.Random(seed).sample(data, min(max_samples, len(data)))
    return data
