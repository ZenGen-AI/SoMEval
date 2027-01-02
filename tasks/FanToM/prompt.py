"""FANToM 原论文 prompt(忠实复刻 skywalker023/fantom 的 eval_fantom.py 输入模板)。

官方各题型输入模板：
  factQA / belief:   {context}\\n\\nQuestion: {q}\\nAnswer:
  answerability:     {context}\\n\\nTarget: {fact_q}\\nQuestion: {q}\\nAnswer:
  info-accessibility:{context}\\n\\nInformation: {fact_q} {fact_a}\\nQuestion: {q}\\nAnswer:
  binary 题额外带 "Answer yes or no."
前置固定 prompt_header(theory-of-mind test …)。默认用 short_context(官方默认/最易档)。

Target/Information 前缀属上下文(保留)；"Answer:" 结尾与 "Answer yes or no." 属答案格式
(按统一策略移交 system prompt 的 \\boxed{} 指令)。fact_question/fact_answer/short_context
由 scripts/convert_fantom.py 补进 meta。
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.evaluation.lang import get_sample_lang
from src.evaluation.prompts import boxed_directive, prompt_type, render_options_block
from src.evaluation.protocols import reasoning_for
from src.evaluation.types import StandardizedSample

HEADER = (
    "This is a theory-of-mind test. Please answer the question regarding facts or beliefs, "
    "based on the following in-person conversation between individuals who have just met."
)

TEMPLATE = """{header}

{context}

{extra}Question: {question}

Options:
{options_block}"""


def _extra_line(meta: Dict) -> str:
    qtype = str(meta.get("question_type") or "")
    fact_q = str(meta.get("fact_question") or "").strip()
    fact_a = str(meta.get("fact_answer") or "").strip()
    if qtype.startswith("answerability") and fact_q:
        return f"Target: {fact_q}\n"
    if qtype.startswith("infoAccessibility"):
        info = " ".join(part for part in (fact_q, fact_a) if part)
        if info:
            return f"Information: {info}\n"
    return ""


def prepare_samples(samples: List[StandardizedSample]) -> List[StandardizedSample]:
    """统一预处理 FANToM 样本（幂等）：
    1. *_list 题型强制设为 mcq_multi，避免 1-correct 时题型/答案个数泄漏。
    2. 优先把 short_context 与 Target:/Information: 上下文注入 story/question，
       确保 agent 模式也能拿到完整题面，同时 build_prompt 不重复拼接。
    """
    out: List[StandardizedSample] = []
    for sample in samples:
        meta = dict(sample.get("meta") or {})
        qtype = str(meta.get("question_type") or "")
        if qtype.endswith("_list"):
            meta["prompt_type_override"] = "mcq_multi"
        story = str(meta.get("short_context") or sample["story"])
        question = sample["question"]
        extra = _extra_line(meta)
        if extra:
            if not question.startswith(extra.strip()):
                question = f"{extra}{question}"
            meta["_fantom_extra_in_question"] = True
        out.append({**sample, "story": story, "question": question, "meta": meta})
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
    context = meta.get("short_context") or sample["story"]
    extra = "" if meta.get("_fantom_extra_in_question") else _extra_line(meta)
    question = sample["question"]
    if meta.get("_fantom_extra_in_question"):
        # 还原官方模板顺序：{extra}Question: {q}
        prefix = _extra_line(meta)
        if prefix and question.startswith(prefix):
            extra = prefix
            question = question[len(prefix):]
    body = TEMPLATE.format(
        header=HEADER,
        context=context,
        extra=extra,
        question=question,
        options_block=render_options_block(option_map or {}),
    )
    if include_instruction:
        ptype = meta.get("prompt_type_override") or prompt_type(sample["answer"])
        body += "\n\n" + boxed_directive(lang, ptype, reasoning=False)
    return body.rstrip()
