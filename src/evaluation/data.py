from __future__ import annotations

from typing import Any, Dict, List

import yaml

from src import runner

from .types import AnswerBlock, StandardizedSample


def read_yaml(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def load_task_config(config_path: str) -> Dict[str, Any]:
    config = read_yaml(config_path)
    if "dataset" not in config or "path" not in config:
        raise ValueError(f"{config_path} must contain 'dataset' and 'path'.")
    return config


def normalize_text_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if item is not None and str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def build_sample_id(row: Dict[str, Any], index: int) -> str:
    meta = row["meta"]
    raw_sid = row.get("sample_id")
    if raw_sid is not None and str(raw_sid).strip() != "":
        return str(raw_sid)
    raw_meta_id = meta.get("id")
    if raw_meta_id is not None and str(raw_meta_id).strip() != "":
        return str(raw_meta_id)
    return f"sample_{index}"


def normalize_sample(row: Dict[str, Any], index: int) -> StandardizedSample:
    answer = row.get("answer")
    meta = row.get("meta")
    if not isinstance(answer, dict):
        raise ValueError("Each standardized sample must contain an 'answer' object.")
    if not isinstance(meta, dict):
        raise ValueError("Each standardized sample must contain a 'meta' object.")

    story = row.get("story")
    question = row.get("question")
    if not isinstance(story, str):
        raise ValueError("Each standardized sample must contain a string 'story'.")
    if not isinstance(question, str):
        raise ValueError("Each standardized sample must contain a string 'question'.")

    normalized_answer: AnswerBlock = {
        "correct_answers": normalize_text_list(answer.get("correct_answers")),
        "wrong_answers": normalize_text_list(answer.get("wrong_answers")),
    }

    normalized: StandardizedSample = {
        "sample_id": build_sample_id({"meta": meta, **row}, index),
        "story": story.strip(),
        "question": question.strip(),
        "answer": normalized_answer,
        "meta": meta,
    }

    if not normalized["question"]:
        raise ValueError(f"Sample {normalized['sample_id']} is missing question.")
    if not normalized_answer["correct_answers"]:
        raise ValueError(f"Sample {normalized['sample_id']} is missing correct_answers.")
    return normalized


def load_standardized_data(
    dataset_config: Dict[str, Any],
    experiment_config: Dict[str, Any],
) -> List[StandardizedSample]:
    # 先加载全量（含 variant 过滤），若有任务级 prepare_samples（如 EmoBench 合并 EU 成对样本）
    # 则先构造完整评测单位，再执行 max_samples 抽样，避免随机行抽样拆散配对题。
    import random
    from .prompt_loaders import load_task_prepare_samples

    dataset_name = dataset_config["dataset"]
    max_samples = experiment_config.get("max_samples") or 0
    prepare = load_task_prepare_samples(dataset_name)

    rows = runner.load_and_limit_data(
        subset=dataset_config["path"],
        datasets_root=experiment_config["normalized_datasets_path"],
        max_samples=0 if prepare is not None else max_samples,
        allowed_variants=experiment_config.get("dataset_variants", {}).get(dataset_name),
    )
    samples = [normalize_sample(row, index) for index, row in enumerate(rows)]
    if prepare is not None:
        samples = prepare(samples)
        if max_samples > 0:
            seed = int(experiment_config.get("seed", 42))
            samples = random.Random(seed).sample(samples, min(max_samples, len(samples)))
    return samples


def analyze_question_types(samples: List[StandardizedSample]) -> Dict[str, Any]:
    """分析数据集的题型分布"""
    open_count = 0
    mcq_count = 0

    from .prompts import prompt_type

    for sample in samples:
        # 优先尊重任务级 prompt_type_override（如 EmoBench mcq_grouped、FictionalQA open）。
        override = (sample.get("meta") or {}).get("prompt_type_override")
        effective_type = override or prompt_type(sample["answer"])
        if effective_type == "open":
            open_count += 1
        else:
            mcq_count += 1

    total = len(samples)
    if open_count == 0:
        question_type = "Multiple Choice"
    elif mcq_count == 0:
        question_type = "Open QA"
    else:
        question_type = f"Mixed (MCQ: {mcq_count}, Open: {open_count})"

    return {
        "total": total,
        "open_count": open_count,
        "mcq_count": mcq_count,
        "question_type": question_type
    }
