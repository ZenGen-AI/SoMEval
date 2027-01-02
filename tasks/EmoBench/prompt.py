"""EmoBench 原论文 prompt(忠实复刻 Sahandfer/EmoBench 的 prompts.yaml / response.yaml）。

- system prompt 复刻官方 "# Instructions ... take the perspective ... # Output"，
  把官方 JSON(answer_q1/answer_q2)输出格式换成本框架的 \\boxed{}。
- body 复刻官方结构：EU 用 ## Scenario / ## Question 1 / ## Choices for Question 1 /
  ## Question 2 / ## Choices for Question 2(中文 ## 场景 / ## 问题 1 / ## 问题 1 的选项 …)；
  EA 用 ## Scenario / ## Question / ## Choices。
- EU 两问在预测前由 prepare_samples 合并成 mcq_grouped(两问都对才得分)。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional

from src.evaluation.lang import get_sample_lang
from src.evaluation.prompts import boxed_directive, build_option_bundle, prompt_type, render_options_block
from src.evaluation.protocols import reasoning_for
from src.evaluation.types import StandardizedSample

# ----- 官方 system prompt 框架(# Instructions ... # Output) -----
SYS_EN = (
    "# Instructions\n\n"
    "In this task, you are presented with a scenario, a question, and multiple choices. "
    "Carefully analyze the scenario and take the perspective of the individual involved. "
    "Then, select the option that best reflects their perspective or emotional response.\n\n"
    "# Output\n"
)
SYS_ZH = (
    "# 说明\n\n"
    "在这个任务中，你会面临一个场景、一个问题和多个选项。"
    "仔细分析场景，并从相关人员的角度进行思考。"
    "然后，选择最能反映他们的观点或情绪反应的选项。\n\n"
    "# 输出\n"
)


def build_system_prompt(sample, protocol: str, lang: str, prompt_type: str) -> str:
    reasoning = reasoning_for(protocol)
    base = SYS_ZH if lang == "zh" else SYS_EN
    return base + boxed_directive(lang, prompt_type, reasoning)


# ----- EU grouped 样本合并(同前) -----


def _is_valid_pair_id(value: Any) -> bool:
    return value is not None and str(value).strip() != ""


def _is_eu_sample(meta: Dict[str, Any]) -> bool:
    subset = str(meta.get("subset") or "").strip()
    subtype = str(meta.get("question_subtype") or "").strip()
    if subset:
        return subset in ("emotional_understanding", "EU")
    return subtype in ("emotion", "cause")


def prepare_samples(samples: List[StandardizedSample]) -> List[StandardizedSample]:
    """同 paired_group_id（且同故事/同语言/EU 子集且含 emotion+cause 组成）合并成 mcq_grouped；幂等。"""
    groups: "OrderedDict[tuple, List[StandardizedSample]]" = OrderedDict()
    out_passthrough: Dict[int, StandardizedSample] = {}

    for idx, sample in enumerate(samples):
        meta = sample.get("meta") or {}
        if meta.get("prompt_type_override") == "mcq_grouped":
            out_passthrough[idx] = sample
            continue
        pair_id = meta.get("paired_group_id")
        if _is_valid_pair_id(pair_id) and _is_eu_sample(meta):
            lang = get_sample_lang(meta)
            group_key = ("eu", str(pair_id), sample["story"], lang)
        else:
            group_key = ("single", idx, sample["sample_id"])
        groups.setdefault(group_key, []).append(sample)

    # 统计同一 paired_group_id 下出现多少个不同 EU 分组（如中英文共享同 pair_id）以生成唯一 sample_id；
    # 同时预先保留所有非合并样本（EA/未成对 EU/passthrough）的 sample_id，防止先出现的 EU 分组与后出现的单题撞 ID。
    pair_id_group_counts: Dict[str, int] = {}
    used_sample_ids: set = {str(s["sample_id"]) for s in out_passthrough.values()}
    for gkey, members in groups.items():
        subtypes = {str((m.get("meta") or {}).get("question_subtype") or "") for m in members}
        if gkey[0] == "eu" and len(members) == 2 and subtypes == {"emotion", "cause"}:
            pair_id_group_counts[gkey[1]] = pair_id_group_counts.get(gkey[1], 0) + 1
        else:
            for member in members:
                if member.get("sample_id") is not None:
                    used_sample_ids.add(str(member["sample_id"]))

    # 保持原始出现顺序输出
    out: List[StandardizedSample] = []
    emitted_groups: set = set()
    for idx, sample in enumerate(samples):
        if idx in out_passthrough:
            out.append(out_passthrough[idx])
            continue
        meta = sample.get("meta") or {}
        pair_id = meta.get("paired_group_id")
        if _is_valid_pair_id(pair_id) and _is_eu_sample(meta):
            lang = get_sample_lang(meta)
            group_key = ("eu", str(pair_id), sample["story"], lang)
        else:
            group_key = ("single", idx, sample["sample_id"])
        if group_key in emitted_groups:
            continue
        emitted_groups.add(group_key)
        members = groups[group_key]
        subtypes = {str((m.get("meta") or {}).get("question_subtype") or "") for m in members}
        if group_key[0] != "eu" or len(members) != 2 or subtypes != {"emotion", "cause"}:
            for member in members:
                out.append(member)
                used_sample_ids.add(str(member["sample_id"]))
            continue

        base_pair_id = group_key[1]
        group_lang = group_key[3]
        if pair_id_group_counts.get(base_pair_id, 0) > 1:
            candidate_id = f"{base_pair_id}__{group_lang}"
        else:
            candidate_id = base_pair_id
        key = candidate_id
        suffix = 2
        while key in used_sample_ids:
            key = f"{candidate_id}__{suffix}"
            suffix += 1
        used_sample_ids.add(key)

        members = sorted(
            members,
            key=lambda s: 0 if (s.get("meta") or {}).get("question_subtype") == "emotion" else 1,
        )
        sub_questions: List[Dict[str, Any]] = []
        for index, member in enumerate(members):
            option_map, correct_letters, _wrong, _seed = build_option_bundle(
                "EmoBench", f"{key}|{index}", member["answer"], 0, shuffle=True, force_mcq=True
            )
            sub_questions.append(
                {
                    "question": member["question"],
                    "subtype": (member.get("meta") or {}).get("question_subtype"),
                    "options": option_map or {},
                    "correct_letters": correct_letters,
                    "_raw_answer": member["answer"],
                }
            )
        merged_meta = dict(members[0].get("meta") or {})
        merged_meta["prompt_type_override"] = "mcq_grouped"
        merged_meta["sub_questions"] = sub_questions
        merged_meta["question_subtype"] = "emotion+cause"
        out.append(
            {
                "sample_id": key,
                "story": members[0]["story"],
                "question": " || ".join(member["question"] for member in members),
                "answer": {"correct_answers": [], "wrong_answers": []},
                "meta": merged_meta,
            }
        )
    return out


# ----- body(官方 ## 结构) -----


def _grouped_body(sample: StandardizedSample, lang: str) -> str:
    subs: List[Dict[str, Any]] = (sample.get("meta") or {}).get("sub_questions") or []
    if lang == "zh":
        parts = [f"## 场景\n{sample['story']}"]
        for index, sub in enumerate(subs, start=1):
            parts.append(f"## 问题 {index}\n{sub['question']}")
            parts.append(f"## 问题 {index} 的选项\n{render_options_block(sub.get('options') or {})}")
    else:
        parts = [f"## Scenario\n{sample['story']}"]
        for index, sub in enumerate(subs, start=1):
            parts.append(f"## Question {index}\n{sub['question']}")
            parts.append(f"## Choices for Question {index}\n{render_options_block(sub.get('options') or {})}")
    return "\n\n".join(parts)


def _single_body(sample: StandardizedSample, lang: str, option_map: Optional[Dict[str, str]]) -> str:
    options_block = render_options_block(option_map or {})
    if lang == "zh":
        return f"## 场景\n{sample['story']}\n\n## 问题\n{sample['question']}\n\n## 选项\n{options_block}"
    return f"## Scenario\n{sample['story']}\n\n## Question\n{sample['question']}\n\n## Choices\n{options_block}"


def build_prompt(
    sample: StandardizedSample,
    option_map: Optional[Dict[str, str]],
    include_instruction: bool = True,
) -> str:
    meta = sample.get("meta") or {}
    lang = get_sample_lang(meta)
    if meta.get("prompt_type_override") == "mcq_grouped":
        body = _grouped_body(sample, lang)
        ptype = "mcq_grouped"
    else:
        body = _single_body(sample, lang, option_map)
        ptype = prompt_type(sample["answer"])
    if include_instruction:
        body += "\n\n" + boxed_directive(lang, ptype, reasoning=False)
    return body.rstrip()
