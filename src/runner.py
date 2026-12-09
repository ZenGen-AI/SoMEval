"""Minimal shared helpers for the standardized QA evaluation flow."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

import yaml

from src.dataloader import load_dataset

logger = logging.getLogger(__name__)


def _expand_env_vars(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {key: _expand_env_vars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    return value


def load_experiment_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, encoding="utf-8") as file:
        config = _expand_env_vars(yaml.safe_load(file) or {})

    llm_config = dict(config.get("llm", {}))
    repeats = config.get("repeats", 1)
    protocol = config.get("protocol")

    # agent(智能体评测)模式:predictor: agent 时走远程黑盒 HTTP 端点,不使用采样协议 protocol。
    # agent 内部代码自写、协议不限、可多轮/多次调 model;调 model 用的凭证(我们部署的统一后端)
    # 随每条请求体的 model 字段下发给 agent。
    predictor = config.get("predictor")
    agent_mode = predictor == "agent"
    agent_config = dict(config.get("agent", {}))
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

    dataset_variants = config.get("dataset_variants") or {}
    if not isinstance(dataset_variants, dict):
        raise ValueError("experiment_config.dataset_variants must be a mapping")
    normalized_variants = {}
    for dataset_name, variants in dataset_variants.items():
        if not isinstance(variants, list) or not all(isinstance(item, str) and item for item in variants):
            raise ValueError(f"dataset_variants.{dataset_name} must be a non-empty string list")
        normalized_variants[str(dataset_name)] = list(dict.fromkeys(variants))

    judge_version = config.get("judge_version")
    if judge_version is not None:
        from src.evaluation.open_judge import get_rubric_judge_preset

        judge_version = get_rubric_judge_preset(judge_version)["version"]

    return {
        "llm_config": llm_config,
        "repeats": repeats,
        "max_samples": config.get("max_samples", 0),
        "normalized_datasets_path": config.get("normalized_datasets_path", "datasets_normalized"),
        "results_path": config.get("results_path", "results"),
        "figures_path": config.get("figures_path", "figures"),
        # judge 参数默认由各数据集 tasks/<DS>/config.yaml 管理；此处仅支持可选预设版本覆盖(v1/v2)。
        "judge_version": judge_version,
        "protocol": protocol,
        # stage 与 datasets 由配置驱动:stage 控制 predict/metric/all,datasets 供 run_eval 批量评测。
        "stage": config.get("stage", "all"),
        "datasets": list(config.get("datasets") or []),
        "dataset_variants": normalized_variants,
        # agent(智能体)评测:agent_mode 标识走远程黑盒 HTTP 端点;agent_config 为 agent 段(api_url/api_key/超时/并发)。
        "agent_mode": agent_mode,
        "agent_config": agent_config,
    }


def create_llm_client(llm_config: Dict[str, Any]) -> Any:
    config = _expand_env_vars(llm_config.copy())
    from src.llm import StructureClient

    return StructureClient.from_config(config)


def create_content_client(llm_config: Dict[str, Any]) -> Any:
    config = _expand_env_vars(llm_config.copy())
    from src.llm import ContentClient

    return ContentClient.from_config(config)


def load_and_limit_data(
    subset: str,
    datasets_root: str = "datasets_normalized",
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
        random.seed(seed)
        data = random.sample(data, min(max_samples, len(data)))
    return data
