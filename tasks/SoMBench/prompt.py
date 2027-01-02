"""SoMBench question-specific generation and grading constraints."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from src.evaluation.lang import get_sample_lang
from src.evaluation.prompts import (
    CHOICE_QA_TEMPLATE,
    CHOICE_QA_TEMPLATE_ZH,
    build_prompt as _generic_build_prompt,
    prompt_type,
    render_options_block,
)
from src.evaluation.protocols import reasoning_for, system_prompt_for
from src.evaluation.types import PromptType, StandardizedSample

_Q2_TAG = re.compile(r"([（(])(?:单选题?|可?多选题?|不定项)(?=[)），；])")
_LIMIT = re.compile(
    r"(?:不超过|至多|最多|上限为?|限|≤)\s*([0-9]{1,4})\s*个?字(?:符)?"
    r"|(?<![0-9])([0-9]{1,4})\s*个?字(?:符)?\s*以?内"
)
_DEFAULT_LIMIT = 2000


def _answer_limit(question: str) -> int:
    """Use a single explicit upper bound. Do not scan the story or reference."""
    limits = {int(a or b) for a, b in _LIMIT.findall(question)}
    if len(limits) == 1:
        limit = limits.pop()
        if 0 < limit <= _DEFAULT_LIMIT:
            return limit
    return _DEFAULT_LIMIT


def prepare_samples(samples: List[StandardizedSample]) -> List[StandardizedSample]:
    prepared = []
    for sample in samples:
        meta = sample["meta"]
        if meta.get("qtype") == "Q2":
            # This also keeps the structured agent payload independent of the key size.
            sample = {
                **sample,
                "question": _Q2_TAG.sub(r"\1不定项选择题", sample["question"]),
                "meta": {**meta, "prompt_type_override": "mcq_multi"},
            }
        elif meta.get("qtype") == "Q4" and get_sample_lang(meta) == "zh":
            limit = _answer_limit(sample["question"])
            sample = {**sample, "meta": {**meta, "rubric_answer_max_chars": limit}}
        prepared.append(sample)
    return prepared


_Q2_FORMAT = {
    "zh": r"把所有正确选项的字母放进同一个 \boxed{} 中，有多个答案时用英文逗号分隔。",
    "en": r"Put all correct letters in one \boxed{}, separated by commas if needed.",
}


def build_system_prompt(sample: StandardizedSample, protocol: str, lang: str, ptype: PromptType) -> str:
    qtype = sample["meta"].get("qtype")
    if qtype == "Q2":
        if lang != "zh":
            return "One or more options may be correct. " + system_prompt_for(protocol, lang, "mcq_multi")
        intro = "你是一个认真阅读的人,正在回答一道关于心理状态(theory-of-mind)的不定项选择题，可以有一个或多个答案。"
        if reasoning_for(protocol):
            return (
                intro + "请一步步推理角色的心理状态，然后输出最终答案。"
                + _Q2_FORMAT["zh"] + r"把最终的 \boxed{} 放在最后一行。"
            )
        return intro + "请仔细阅读故事和问题，然后给出最终答案。" + _Q2_FORMAT["zh"]
    if qtype == "Q4" and ptype == "open" and lang == "zh" and reasoning_for(protocol):
        return "你是一个认真阅读的人,正在回答一道关于故事的问题。请一步步推理角色的心理状态,然后给出最终答案。"
    return system_prompt_for(protocol, lang, ptype)


OPEN_QA_TEMPLATE_ZH = """请根据下面的故事回答问题。

故事：
{story}

问题：
{question}

请直接回答问题，答案最多不超过 {limit} 个字符。
超过 {limit} 个字符的内容不会参与模型评分。
不要复制或改写参考答案；只能依据故事本身推理。
使用简洁、基于证据的句子。
每句话最多表达一个独立要点。
避免堆砌松散相关的概念或理论术语。
只输出答案文本。"""


def build_prompt(
    sample: StandardizedSample,
    option_map: Optional[Dict[str, str]],
    include_instruction: bool = True,
) -> str:
    meta = sample["meta"]
    lang = get_sample_lang(meta)
    if meta.get("qtype") == "Q2" and option_map:
        template = CHOICE_QA_TEMPLATE_ZH if lang == "zh" else CHOICE_QA_TEMPLATE
        introduction = "不定项选择题，可以有一个或多个答案。" if lang == "zh" else "One or more options may be correct. "
        return template.format(
            story=sample["story"],
            question=_Q2_TAG.sub(r"\1不定项选择题", sample["question"]),
            options_block=render_options_block(option_map),
            answer_instruction=introduction + _Q2_FORMAT[lang] if include_instruction else "",
        ).rstrip()
    if lang != "zh" or prompt_type(sample["answer"]) != "open":
        return _generic_build_prompt(sample, option_map, include_instruction)
    limit = _DEFAULT_LIMIT
    if meta.get("qtype") == "Q4":
        # Standalone callers can render a prompt without running prepare_samples.
        limit = meta.get("rubric_answer_max_chars") or _answer_limit(sample["question"])
    return OPEN_QA_TEMPLATE_ZH.format(story=sample["story"], question=sample["question"], limit=limit)
