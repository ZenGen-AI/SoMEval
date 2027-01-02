"""TactfulToM 原论文 prompt(忠实复刻 nii-cl/tactful-tom 的 get_original_results.py)。

- system prompt 复刻官方 "You are an expert in social reasoning." + 题型相关的答案格式要求；
  官方按 binary/mcq/list 给不同格式，这里统一换成本框架 \\boxed{}(list 题→mcq_multi 多字母 boxed)。
- user body 复刻官方 "# Context: … / # Question: … / # Options: …"。
  (官方对部分题型还会插入 information_prompt；我们标准化数据未单独保留该字段，question 文本已含所需信息。)
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.evaluation.lang import get_sample_lang
from src.evaluation.prompts import boxed_directive, prompt_type, render_options_block
from src.evaluation.protocols import reasoning_for
from src.evaluation.types import StandardizedSample

SYS = "You are an expert in social reasoning."

BODY = """# Context:
{context}

# Question:
{question}

# Options:
{options_block}"""


def prepare_samples(samples: List[StandardizedSample]) -> List[StandardizedSample]:
    """list 类题型统一设为 mcq_multi（幂等），避免单正确项时泄漏答案个数。"""
    out: List[StandardizedSample] = []
    for sample in samples:
        meta = dict(sample.get("meta") or {})
        qtype = str(meta.get("question_type") or meta.get("qtype") or "").lower()
        if "list" in qtype:
            meta["prompt_type_override"] = "mcq_multi"
        out.append({**sample, "meta": meta})
    return out


def build_system_prompt(sample, protocol: str, lang: str, prompt_type: str) -> str:
    return SYS + " " + boxed_directive(lang, prompt_type, reasoning_for(protocol))


def build_prompt(
    sample: StandardizedSample,
    option_map: Optional[Dict[str, str]],
    include_instruction: bool = True,
) -> str:
    meta = sample.get("meta") or {}
    lang = get_sample_lang(meta)
    body = BODY.format(
        context=sample["story"],
        question=sample["question"],
        options_block=render_options_block(option_map or {}),
    )
    if include_instruction:
        ptype = meta.get("prompt_type_override") or prompt_type(sample["answer"])
        body += "\n\n" + boxed_directive(lang, ptype, reasoning=False)
    return body.rstrip()
