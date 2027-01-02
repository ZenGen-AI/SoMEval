from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from src.llm.client import LLMResponse

from .lang import get_sample_lang
from .prompt_loaders import (
    load_task_prepare_samples,
    load_task_prompt_builder,
    load_task_system_prompt_builder,
)
from .prompts import build_option_bundle, build_prompt, prompt_type
from .protocols import (
    AGENT_EXTRACTOR,
    DEFAULT_SCORING_VERSION,
    extractor_name_for,
    normalize_scoring_version,
    shuffle_for,
    shuffle_repeat_for,
    system_prompt_for,
)
from .storage import serialize_llm_response
from .types import PredictionRecord, StandardizedSample


def predict_records(
    samples: List[StandardizedSample],
    dataset_name: str,
    client: Any,
    repeats: int,
    protocol: Optional[str] = None,
    agent_mode: bool = False,
    *,
    scoring_version: int = DEFAULT_SCORING_VERSION,
) -> List[PredictionRecord]:
    if int(repeats) < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats!r}")
    resolved_scoring_version = normalize_scoring_version(scoring_version) or DEFAULT_SCORING_VERSION
    records: List[PredictionRecord] = []
    # 协议评测下：选项是否 shuffle、答题指令是否进 user prompt、用哪个 extractor 全部由协议决定。
    # agent 模式:extractor 固定为 "agent"(直通归一化);shuffle 沿用默认(True);
    # 答题格式指令不进 body(agent 吃结构化字段,按契约直接返回字母)。
    use_shuffle = shuffle_for(protocol)
    extractor = AGENT_EXTRACTOR if agent_mode else extractor_name_for(protocol)
    # 渲染 body 是否带答题格式指令:仅 legacy(无协议、非 agent)才带。
    include_instruction = protocol is None and not agent_mode

    # 数据集自定义 prompt 钩子（缺省回退通用实现）：
    # - prepare：预测前整体变换样本（如 EmoBench 合并 emotion+cause 成 grouped 多问样本）。
    # - custom_builder：按原论文措辞排版 body；签名同 prompts.build_prompt。
    prepare = load_task_prepare_samples(dataset_name)
    if prepare is not None:
        samples = prepare(samples)

    seen_sample_ids = set()
    for sample in samples:
        sid = str(sample["sample_id"])
        if sid in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id detected in {dataset_name}: {sid!r}")
        seen_sample_ids.add(sid)

    custom_builder = load_task_prompt_builder(dataset_name)
    builder = custom_builder or build_prompt
    # per-dataset 官方 system prompt(缺省回退通用 system_prompt_for)。
    custom_system = load_task_system_prompt_builder(dataset_name)

    for repeat in range(repeats):
        repeat_payloads: List[PredictionRecord] = []
        # 按题型分批调用模型，避免不同题型混在一起影响输出稳定性。
        # 用 defaultdict 让新题型（如 mcq_grouped）无需改动这里即可分批。
        grouped_prompts: Dict[str, List[str]] = defaultdict(list)
        grouped_system: Dict[str, List[str]] = defaultdict(list)
        grouped_indices: Dict[str, List[int]] = defaultdict(list)
        # agent 模式:与 grouped_prompts 一一对应的结构化样本(发给 agent 的 /predict body)。
        grouped_agent_payloads: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        shuffle_repeat = shuffle_repeat_for(protocol, repeat)

        for sample_index, sample in enumerate(samples):
            # grouped 多问样本由 prepare_samples 预先打包好选项(meta.sub_questions)，
            # 这里按当轮 shuffle_repeat 刷新子问选项顺序；其余题型照旧按 answer 生成选项映射。
            override = (sample.get("meta") or {}).get("prompt_type_override")
            sample_for_repeat = sample
            if override == "mcq_grouped":
                option_map, correct_letters, wrong_letters, shuffle_seed = None, [], [], 0
                current_prompt_type = override
                raw_subs = (sample.get("meta") or {}).get("sub_questions") or []
                if raw_subs and any("_raw_answer" in sub for sub in raw_subs):
                    refreshed_subs = []
                    for sub_idx, sub in enumerate(raw_subs):
                        if "_raw_answer" in sub:
                            sub_opt, sub_corr, _, _ = build_option_bundle(
                                dataset_name,
                                f"{sample['sample_id']}|{sub_idx}",
                                sub["_raw_answer"],
                                shuffle_repeat,
                                shuffle=use_shuffle,
                                force_mcq=True,
                            )
                            refreshed_subs.append({
                                "subtype": sub.get("subtype"),
                                "question": sub["question"],
                                "options": sub_opt or {},
                                "correct_letters": sub_corr,
                            })
                        else:
                            refreshed_subs.append(dict(sub))
                    new_meta = dict(sample["meta"], sub_questions=refreshed_subs)
                    sample_for_repeat = dict(sample, meta=new_meta)
            elif override == "open":
                option_map, correct_letters, wrong_letters, shuffle_seed = None, [], [], 0
                current_prompt_type = "open"
            else:
                option_map, correct_letters, wrong_letters, shuffle_seed = build_option_bundle(
                    dataset_name,
                    sample["sample_id"],
                    sample["answer"],
                    shuffle_repeat,
                    shuffle=use_shuffle,
                    force_mcq=(override == "mcq_multi"),
                )
                # A task can require set scoring even when the key contains one letter.
                current_prompt_type = override or prompt_type(sample["answer"])
            # 设了协议 / agent 模式:答题格式指令不进 body(协议走 system prompt，agent 走结构化字段)。
            prompt = builder(sample_for_repeat, option_map, include_instruction=include_instruction)
            if agent_mode:
                # 发给 agent 的结构化样本:绝不含 correct_letters/wrong_letters/answer。
                lang = get_sample_lang(sample_for_repeat.get("meta"))
                agent_payload: Dict[str, Any] = {
                    "sample_id": sample_for_repeat["sample_id"],
                    "prompt_type": current_prompt_type,
                    "lang": lang,
                    "story": sample_for_repeat["story"],
                    "question": sample_for_repeat["question"],
                }
                if current_prompt_type == "mcq_grouped":
                    subs = (sample_for_repeat.get("meta") or {}).get("sub_questions") or []
                    agent_payload["sub_questions"] = [
                        {"question": sub["question"], "options": dict(sub.get("options") or {})}
                        for sub in subs
                    ]
                elif option_map:
                    agent_payload["options"] = option_map
                system_prompt = ""
            elif protocol is None:
                system_prompt = ""
            else:
                lang = get_sample_lang(sample_for_repeat.get("meta"))
                if custom_system is not None:
                    system_prompt = custom_system(sample_for_repeat, protocol, lang, current_prompt_type)
                else:
                    system_prompt = system_prompt_for(protocol, lang, current_prompt_type)

            # 清理内部临时字段，不把 _raw_answer 持久化进 prediction.jsonl
            persisted_meta = dict(sample_for_repeat["meta"])
            if current_prompt_type == "mcq_grouped" and isinstance(persisted_meta.get("sub_questions"), list):
                persisted_meta["sub_questions"] = [
                    {k: v for k, v in sub.items() if not str(k).startswith("_")}
                    for sub in persisted_meta["sub_questions"]
                ]

            payload: PredictionRecord = {
                "dataset": dataset_name,
                "sample_id": sample_for_repeat["sample_id"],
                "sample_index": sample_index,
                "repeat": repeat,
                "story": sample_for_repeat["story"],
                "question": sample_for_repeat["question"],
                "correct_answers": sample_for_repeat["answer"]["correct_answers"],
                "wrong_answers": sample_for_repeat["answer"]["wrong_answers"],
                "prompt_type": current_prompt_type,
                "prompt": prompt,
                "options": option_map,
                "correct_letters": correct_letters,
                "wrong_letters": wrong_letters,
                "shuffle_seed": shuffle_seed,
                "meta": persisted_meta,
                "pred": {"content": None, "reasoning": ""},
                "protocol": protocol,
                "extractor": extractor,
                "scoring_version": resolved_scoring_version,
            }
            # Persist the extraction policy so regrading older files remains reproducible.
            if (dataset_name == "SoMBench" and extractor in ("cot", "direct")
                    and option_map and sample_for_repeat["meta"].get("qtype") in ("Q1", "Q2", "Q3")):
                payload["extractor"] = "option_aware"
            repeat_payloads.append(payload)
            grouped_prompts[current_prompt_type].append(prompt)
            grouped_system[current_prompt_type].append(system_prompt)
            grouped_indices[current_prompt_type].append(sample_index)
            if agent_mode:
                grouped_agent_payloads[current_prompt_type].append(agent_payload)

        responses_by_index: Dict[int, LLMResponse] = {}
        prompt_type_labels = {
            "open": "Open QA",
            "mcq_single": "Multiple Choice (Single)",
            "mcq_multi": "Multiple Choice (Multi)",
            "mcq_grouped": "Multiple Choice (Grouped)",
        }
        for current_prompt_type in sorted(grouped_prompts):
            prompts = grouped_prompts[current_prompt_type]
            if not prompts:
                continue
            desc = f"Generating ({prompt_type_labels.get(current_prompt_type, current_prompt_type)})"
            # 未设协议时 system_prompts=None，沿用客户端单一 system_prompt（旧行为）。
            system_prompts = grouped_system[current_prompt_type] if protocol is not None else None
            if agent_mode:
                # agent 模式:把结构化样本交给 AgentClient，system_prompts 无意义。
                responses = client.batch_generate(
                    prompts,
                    desc=desc,
                    payloads=grouped_agent_payloads[current_prompt_type],
                )
            else:
                responses = client.batch_generate(prompts, desc=desc, system_prompts=system_prompts)
            for sample_index, response in zip(grouped_indices[current_prompt_type], responses):
                responses_by_index[sample_index] = response

        for payload in repeat_payloads:
            # prediction.jsonl 只保留原始模型输出，答案提取统一放在 judge 阶段进行。
            response = responses_by_index.get(payload["sample_index"])
            payload["pred"] = serialize_llm_response(response)
            records.append(payload)

    return records
