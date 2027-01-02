"""FictionalQA prompt(Kirchenbauer et al. 2025, arXiv:2506.05639)。

给一篇虚构文档，问其中的事实细节（开放短答）。FictionalQA 测记忆/知识获取，非 ToM，
作对照集。开放题：要求把最终答案放进 \\boxed{}（走 open_judge: f1 判分，判分时抽取 \\boxed{} 内的短答案）。
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.evaluation.lang import get_sample_lang
from src.evaluation.prompts import boxed_directive, prompt_type
from src.evaluation.protocols import reasoning_for
from src.evaluation.types import StandardizedSample

BODY = """Document:
{story}

Question:
{question}"""


def prepare_samples(samples: List[StandardizedSample]) -> List[StandardizedSample]:
    """无干扰项的多参考答案样本仍按 open 处理（供 max_f1 匹配多个可接受参考答案），而非误入 mcq_multi。"""
    out: List[StandardizedSample] = []
    for sample in samples:
        meta = dict(sample.get("meta") or {})
        if not (sample.get("answer") or {}).get("wrong_answers"):
            meta["prompt_type_override"] = "open"
        out.append({**sample, "meta": meta})
    return out


def build_system_prompt(sample, protocol: str, lang: str, prompt_type: str) -> str:
    return boxed_directive(lang, prompt_type, reasoning_for(protocol))


def build_prompt(
    sample: StandardizedSample,
    option_map: Optional[Dict[str, str]],
    include_instruction: bool = True,
) -> str:
    meta = sample.get("meta") or {}
    lang = get_sample_lang(meta)
    body = BODY.format(story=sample["story"], question=sample["question"])
    if include_instruction:
        ptype = meta.get("prompt_type_override") or prompt_type(sample["answer"])
        body += "\n\n" + boxed_directive(lang, ptype, reasoning=False)
    return body.rstrip()
