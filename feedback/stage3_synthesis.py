"""
Stage 3：从维度诊断报告合成新样本

读取 Stage 2 输出的 dimension_reports.jsonl，按报告生成新题目，
保存为与 train_data parquet 一致的格式（小写 story/question/answer/meta）。
"""

import hashlib
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, Field
from tqdm import tqdm

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import runner
from .prompts import (
    build_stage2_generation_from_report_prompt,
    SYNTHESIS_FORMAT_REGISTRY,
    DATASET_SKILL_REGISTRY,
    _sombench_parse_dim,
)

logger = logging.getLogger(__name__)


# 定位末尾最后一个完整 A..D 选项序列（支持中英文标点后直接接 A. 且不被题干中的 "Room A." / "Ph.D." 误截断）
_OPT_A_START_RE = re.compile(r"(?:^|(?<=[\s？?：:。！!，,；;)\）]))(?<![A-Za-z])A[.．)）、]\s*")
_SEQ_ABCD_FROM_START_RE = re.compile(
    r"^A[.．)）、]\s*(.+?)\s+"
    r"(?<![A-Za-z])B[.．)）、]\s*(.+?)\s+"
    r"(?<![A-Za-z])C[.．)）、]\s*(.+?)\s+"
    r"(?<![A-Za-z])D[.．)）、]\s*(.+?)\s*$",
    re.DOTALL,
)
_INLINE_OPT_RE = re.compile(
    r'(?:^|[\s？?：:。！!，,；;)\）])(?<![A-Za-z])([A-D])[.．)）、]\s*(.*?)'
    r'(?=(?:[\s？?：:。！!，,；;)\）])(?<![A-Za-z])[A-D][.．)）、]|$)',
    re.DOTALL,
)


def _find_last_abcd_block(q_text: str):
    """从末尾向左寻找最后一个完整 A..D 选项块，返回 (start_pos, options_map) 或 None。"""
    starts = [m.start() for m in _OPT_A_START_RE.finditer(q_text)]
    for pos in reversed(starts):
        m = _SEQ_ABCD_FROM_START_RE.match(q_text[pos:])
        if m:
            return pos, {
                "A": m.group(1).strip(),
                "B": m.group(2).strip(),
                "C": m.group(3).strip(),
                "D": m.group(4).strip(),
            }
    return None


def _parse_options_from_question(q_text: str, correct_letter: str):
    """从内嵌选项的 question 文本中解析正确答案和错误答案文本。

    支持 'A. ...' / 'A．...' / 'A) ...' / 'A、...' 格式，兼容中文标点后无空格接 A. 且不被缩写/Room A. 截断。
    返回 (correct_text, wrong_texts)。
    """
    correct_letter = correct_letter.strip().upper()
    options_map: dict = {}
    found = _find_last_abcd_block(q_text)
    if found is not None:
        _, options_map = found
    else:
        for m in _INLINE_OPT_RE.finditer(q_text):
            options_map[m.group(1)] = m.group(2).strip()
    correct_text = options_map.get(correct_letter, "")
    wrong_texts = [v for k, v in sorted(options_map.items()) if k != correct_letter and v]
    return correct_text, wrong_texts


def _strip_inline_options(q_text: str) -> str:
    """去掉题干末尾内嵌的 A..D 选项段，与 _parse_options_from_question 共用同一末尾定位结果。"""
    found = _find_last_abcd_block(q_text)
    if found is not None:
        pos, _ = found
        stem = q_text[:pos].strip()
        return stem or q_text.strip()
    m = _INLINE_OPT_RE.search(q_text)
    if not m:
        return q_text.strip()
    stem = q_text[: m.start()].strip()
    return stem or q_text.strip()


# ============ 数据合成Schema ============

# ---- ToMBench ----
class ToMBenchQuestionFlat(BaseModel):
    story: str = Field(description="Complete story text as a plain string")
    question: str = Field(
        description="Question text with all 4 answer options embedded inline, "
                    "e.g. 'What does X think? A. ... B. ... C. ... D. ...'"
    )
    correct_letter: str = Field(
        description="The single correct answer letter: A, B, C, or D"
    )
    meta_ability: str = Field(
        description="The theory-of-mind ability tested, e.g. 'theory_of_mind', "
                    "'false_belief', 'perspective_taking'"
    )
    meta_id: str = Field(
        description="Unique identifier for this question, e.g. 'synthetic_0001'"
    )

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        q_text = self.question
        correct_text, wrong_texts = _parse_options_from_question(q_text, self.correct_letter)
        # 严格校验 A-D 四项完整且去重后至少 3 个有效干扰项，拒绝残缺选项污染训练集。
        unique_wrong = [w for w in dict.fromkeys(wrong_texts) if w != correct_text]
        if not correct_text or len(unique_wrong) < 3:
            raise ValueError(
                f"Failed to parse complete A-D options for ToMBench question "
                f"(correct_letter={self.correct_letter!r}, parsed_wrong={len(unique_wrong)})"
            )
        return {
            "story": self.story,
            "question": _strip_inline_options(q_text),
            "answer": {
                "correct_answers": [correct_text],
                "wrong_answers": unique_wrong,
            },
            "meta": {
                "id": self.meta_id,
                "ability": self.meta_ability,
                "condition_type": "",
                "dimension": [self.meta_ability],
            },
        }

class ToMBenchSynthesisOutput(BaseModel):
    questions: List[ToMBenchQuestionFlat]


# ---- SocialIQA ----
class SocialIQAQuestionFlat(BaseModel):
    story_full: str = Field(description="Full story text describing a social situation")
    question: str = Field(description="Question about what someone wants, needs, or reacts to")
    correct_answer: str = Field(description="The correct answer text (full sentence)")
    wrong_answer_1: str = Field(description="First plausible but incorrect answer text")
    wrong_answer_2: str = Field(description="Second plausible but incorrect answer text")
    meta_id: str = Field(description="Unique identifier, e.g. 'synthetic_0001'")
    meta_dimension: str = Field(
        description="Social dimension being tested: xWant, xNeed, xReact, xEffect, xAttr, oWant, oReact, oEffect"
    )
    meta_difficulty: str = Field(description="Difficulty level: easy, medium, or hard")

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        return {
            "story": self.story_full,
            "question": self.question,
            "answer": {
                "correct_answers": [self.correct_answer],
                "wrong_answers": [self.wrong_answer_1, self.wrong_answer_2],
            },
            "meta": {
                "id": self.meta_id,
                "condition_type": "",
                "dimension": [self.meta_dimension],
            },
        }

class SocialIQASynthesisOutput(BaseModel):
    questions: List[SocialIQAQuestionFlat]


# ---- BigToM ----
class BigToMQuestionFlat(BaseModel):
    story_full: str = Field(description="Full story text involving an agent's belief state")
    question: str = Field(description="Question about what the agent believes / will do / perceives")
    correct_answer: str = Field(description="The correct answer text")
    wrong_answer: str = Field(description="Exactly 1 wrong answer — what a model outputs when it skips the required belief operation")
    meta_id: str = Field(
        description="Unique identifier, e.g. 'synthetic_001__backward_belief'"
    )
    meta_condition_type: str = Field(
        description=(
            "The BigToM condition type. Must be one of: "
            "forward_belief (what does agent believe will happen), "
            "backward_belief (what does agent believe caused a past event), "
            "forward_action (what will agent do given their belief), "
            "percept_to_belief (what does agent believe based on perception), "
            "true_belief (agent has correct belief), "
            "false_belief (agent has incorrect belief). "
            "Use the condition type that matches the diagnosed error pattern in the report."
        )
    )
    meta_dimension: str = Field(
        description="Belief order: first_order or second_order"
    )

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        cond = str(self.meta_condition_type or "").strip()
        dim_val = (
            cond
            if cond in ("true_belief", "false_belief", "true_control", "false_control")
            else str(self.meta_dimension or "first_order")
        )
        return {
            "story": self.story_full,
            "question": self.question,
            "answer": {
                "correct_answers": [self.correct_answer],
                "wrong_answers": [self.wrong_answer],
            },
            "meta": {
                "id": self.meta_id,
                "condition_type": cond,
                "dimension": [dim_val],
                "belief_order": self.meta_dimension,
            },
        }

class BigToMSynthesisOutput(BaseModel):
    questions: List[BigToMQuestionFlat]


# ---- EmoBench ----
class EmoBenchQuestionFlat(BaseModel):
    story_full: str = Field(description="Full story describing an emotional situation")
    question: str = Field(description="Question about the cause or reaction to an emotion")
    correct_answer: str = Field(
        description="Correct emotion answer (exact text that will appear as an option)"
    )
    wrong_answer_1: str = Field(description="First wrong emotion option text")
    wrong_answer_2: str = Field(description="Second wrong emotion option text")
    wrong_answer_3: str = Field(
        default="",
        description="Third wrong option (leave empty string if not needed)"
    )
    wrong_answer_4: str = Field(
        default="",
        description="Fourth wrong option (leave empty string if not needed)"
    )
    wrong_answer_5: str = Field(
        default="",
        description="Fifth wrong option (leave empty string if not needed)"
    )
    meta_id: str = Field(description="Unique identifier, e.g. 'synthetic_0001'")
    meta_question_subtype: str = Field(
        description="Question subtype: cause, reaction, or desire"
    )
    meta_coarse_category: str = Field(
        description="Broad emotion category, e.g. 'joy', 'sadness', 'anger'"
    )
    meta_finegrained_category: str = Field(
        description="Specific emotion name, e.g. 'excitement', 'grief', 'frustration'"
    )
    meta_dimension: str = Field(
        description="Measured dimension, e.g. 'emotion_attribution'"
    )
    meta_subset: str = Field(
        default="",
        description="Optional subset ('emotional_understanding' or 'emotional_application')"
    )
    meta_language: str = Field(
        default="",
        description="Optional language code ('en' or 'zh'); auto-detected from text if omitted"
    )

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        wrong_answers = [self.wrong_answer_1, self.wrong_answer_2]
        for w in [self.wrong_answer_3, self.wrong_answer_4, self.wrong_answer_5]:
            if w.strip():
                wrong_answers.append(w)
        raw_subset = str(self.meta_subset or "").strip()
        if raw_subset in ("emotional_understanding", "emotional_application"):
            subset = raw_subset
        elif raw_subset.upper() == "EU":
            subset = "emotional_understanding"
        elif raw_subset.upper() == "EA":
            subset = "emotional_application"
        else:
            subset = (
                "emotional_understanding"
                if str(self.meta_question_subtype or "").strip().lower() in ("emotion", "cause")
                else "emotional_application"
            )
        raw_lang = str(self.meta_language or "").strip().lower()
        if raw_lang in ("zh", "en"):
            language = raw_lang
        else:
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in f"{self.story_full}{self.question}")
            language = "zh" if has_cjk else "en"
        return {
            "story": self.story_full,
            "question": self.question,
            "answer": {
                "correct_answers": [self.correct_answer],
                "wrong_answers": wrong_answers,
            },
            "meta": {
                "id": self.meta_id,
                "subset": subset,
                "language": language,
                "condition_type": "",
                "dimension": [self.meta_dimension],
                "question_subtype": self.meta_question_subtype,
                "coarse_category": self.meta_coarse_category,
                "finegrained_category": self.meta_finegrained_category,
            },
        }

class EmoBenchSynthesisOutput(BaseModel):
    questions: List[EmoBenchQuestionFlat]


# ---- FanToM ----
_FANTOM_BINARY_TYPES = {
    "beliefQAs", "factQA", "answerabilityQAs_binary", "infoAccessibilityQAs_binary"
}
_FANTOM_LIST_TYPES = {"answerabilityQA_list", "infoAccessibilityQA_list"}


class FanToMQuestionFlat(BaseModel):
    story_full: str = Field(description="Full conversation story text with multiple speakers")
    story_summary: str = Field(
        default="",
        description="Brief summary of the story (can be empty string)"
    )
    question: str = Field(
        description="Question about what a character knows or believes"
    )
    # binary types: use correct_answer + wrong_answer
    correct_answer: str = Field(
        default="",
        description="For binary types: single correct answer text. For list types: leave empty."
    )
    wrong_answer: str = Field(
        default="",
        description="For binary types: single wrong answer text. For list types: leave empty."
    )
    # list types: use correct_names + wrong_names
    correct_names: List[str] = Field(
        default_factory=list,
        description="For list types (answerabilityQA_list / infoAccessibilityQA_list): "
                    "list of character names who CAN answer / DO know the info. "
                    "For binary types: leave empty."
    )
    wrong_names: List[str] = Field(
        default_factory=list,
        description="For list types: character names who CANNOT answer / do NOT know the info. "
                    "For binary types: leave empty."
    )
    meta_id: str = Field(
        description="ID in format '{topic}__{question_type}__{index}', "
                    "e.g. 'synthetic_001__infoAccessibilityQA_list__1'. "
                    "question_type must be one of: beliefQAs, factQA, "
                    "answerabilityQAs_binary, infoAccessibilityQAs_binary, "
                    "answerabilityQA_list, infoAccessibilityQA_list"
    )
    meta_question_type: str = Field(
        description="Question type: beliefQAs, factQA, answerabilityQAs_binary, "
                    "infoAccessibilityQAs_binary, answerabilityQA_list, or infoAccessibilityQA_list"
    )
    meta_order: int = Field(
        default=1,
        description="Belief order (1 for first-order, 2 for second-order, etc.)"
    )

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        if self.meta_question_type in _FANTOM_LIST_TYPES:
            correct = [str(x).strip() for x in (self.correct_names or []) if str(x).strip()]
            wrong = [str(x).strip() for x in (self.wrong_names or []) if str(x).strip()]
            answer = {"correct_answers": correct, "wrong_answers": wrong}
        else:
            correct = [self.correct_answer.strip()] if str(self.correct_answer or "").strip() else []
            wrong = [self.wrong_answer.strip()] if str(self.wrong_answer or "").strip() else []
            answer = {"correct_answers": correct, "wrong_answers": wrong}
        if not answer["correct_answers"]:
            raise ValueError(f"FanToM synthesized sample missing correct_answers (type={self.meta_question_type})")
        snippet_id = str(self.meta_id).split("__")[0] if self.meta_id else ""
        return {
            "story": self.story_full,
            "question": self.question,
            "answer": answer,
            "meta": {
                "id": self.meta_id,
                "condition_type": "",
                "dimension": [self.meta_question_type],
                "question_type": self.meta_question_type,
                "order": int(self.meta_order),
                "short_context": self.story_summary or "",
                "snippet_id": snippet_id,
            },
        }

class FanToMSynthesisOutput(BaseModel):
    questions: List[FanToMQuestionFlat]


# ---- HiToM ----
class HiToMQuestionFlat(BaseModel):
    story_full: str = Field(
        description="Full story involving agents with higher-order nested beliefs"
    )
    question: str = Field(
        description="Higher-order belief question (15-choice, A through O)"
    )
    correct_answer: str = Field(description="The single correct answer text")
    wrong_1: str = Field(description="Wrong option 1 (of 14 wrong options)")
    wrong_2: str = Field(description="Wrong option 2")
    wrong_3: str = Field(description="Wrong option 3")
    wrong_4: str = Field(description="Wrong option 4")
    wrong_5: str = Field(description="Wrong option 5")
    wrong_6: str = Field(description="Wrong option 6")
    wrong_7: str = Field(description="Wrong option 7")
    wrong_8: str = Field(description="Wrong option 8")
    wrong_9: str = Field(description="Wrong option 9")
    wrong_10: str = Field(description="Wrong option 10")
    wrong_11: str = Field(description="Wrong option 11")
    wrong_12: str = Field(description="Wrong option 12")
    wrong_13: str = Field(description="Wrong option 13")
    wrong_14: str = Field(description="Wrong option 14 (of 14 wrong options)")
    meta_id: str = Field(description="Unique identifier, e.g. 'synthetic_0001'")
    meta_order: int = Field(
        description="ToM recursion depth (belief order): 1, 2, 3, or 4"
    )

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        def _clean(text: str) -> str:
            # 去除括号注释，如 "shelf (what X believes)" -> "shelf"
            return re.sub(r'\s*\(.*?\)', '', text).strip()

        correct = _clean(self.correct_answer)
        raw_wrong = [
            self.wrong_1, self.wrong_2, self.wrong_3, self.wrong_4,
            self.wrong_5, self.wrong_6, self.wrong_7, self.wrong_8,
            self.wrong_9, self.wrong_10, self.wrong_11, self.wrong_12,
            self.wrong_13, self.wrong_14,
        ]
        seen: set = set()
        deduped = []
        for w in raw_wrong:
            cleaned = _clean(w)
            if cleaned and cleaned != correct and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)

        return {
            "story": self.story_full,
            "question": self.question,
            "answer": {
                "correct_answers": [correct],
                "wrong_answers": deduped,
            },
            "meta": {
                "id": self.meta_id,
                "order": self.meta_order,
                "condition_type": "",
                "dimension": ["belief"],
            },
        }

class HiToMSynthesisOutput(BaseModel):
    questions: List[HiToMQuestionFlat]


# ---- SoMBench（中文，4 题型异构，按 qtype 选 schema）----
_SM_VERDICTS = ["是", "否", "无法确定"]


def _sm_meta(meta_dim: str, perspective: str, domain: str,
             length_mode: str, qtype: str, q4_reference: Optional[List[str]] = None) -> dict:
    """构造 SoMBench 合成样本的 meta：dim1/dim2 由 dim 拆出，variant 标 synthetic。
    与 eval parquet 的 meta 对齐（id/lang/history 由 stage3 后处理写入）。"""
    parts = str(meta_dim).split(".")
    dim1 = parts[0] if parts else ""
    dim2 = ".".join(parts[:2]) if len(parts) >= 2 else dim1
    return {
        "dim": str(meta_dim), "dim1": dim1, "dim2": dim2, "qtype": qtype,
        "perspective": perspective or "third_person",
        "domain": domain or "", "length_mode": length_mode or "long",
        "variant": "synthetic", "lang": "zh",
        "q4_reference": list(q4_reference or []),
    }


class SoMBenchQ1Flat(BaseModel):
    story: str = Field(description="以①②③编号的完整中文故事")
    question: str = Field(description="中文问题")
    correct_answer: str = Field(description="正确答案中文句")
    wrong_answer_1: str = Field(description="干扰项1")
    wrong_answer_2: str = Field(description="干扰项2")
    wrong_answer_3: str = Field(description="干扰项3")
    meta_dim: str = Field(description="三级维度，如 1.1.1")
    meta_perspective: str = Field(default="third_person")
    meta_domain: str = Field(default="")
    meta_length_mode: str = Field(default="long")

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        return {
            "story": self.story,
            "question": self.question,
            "answer": {
                "correct_answers": [self.correct_answer],
                "wrong_answers": [self.wrong_answer_1, self.wrong_answer_2, self.wrong_answer_3],
            },
            "meta": _sm_meta(self.meta_dim, self.meta_perspective, self.meta_domain,
                             self.meta_length_mode, "Q1"),
        }


class SoMBenchQ1Output(BaseModel):
    questions: List[SoMBenchQ1Flat]


class SoMBenchQ2Flat(BaseModel):
    story: str = Field(description="以①②③编号的完整中文故事")
    question: str = Field(description="中文多选问题")
    correct_answers: List[str] = Field(description="正确答案（≥2 个）")
    wrong_answers: List[str] = Field(description="干扰项")
    meta_dim: str = Field(description="三级维度，如 1.1.1")
    meta_perspective: str = Field(default="third_person")
    meta_domain: str = Field(default="")
    meta_length_mode: str = Field(default="long")

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        correct = [str(c).strip() for c in (self.correct_answers or []) if str(c).strip()]
        wrong = [str(w).strip() for w in (self.wrong_answers or []) if str(w).strip()]
        if not correct or not wrong:
            raise ValueError(f"SoMBench Q2 缺少有效答案或干扰项: dim={self.meta_dim}")
        if len(correct) < 2:
            logger.warning(
                f"SoMBench Q2 正确项 <2（{len(correct)}），会被反推成 mcq_single: dim={self.meta_dim}"
            )
        return {
            "story": self.story,
            "question": self.question,
            "answer": {
                "correct_answers": correct,
                "wrong_answers": wrong,
            },
            "meta": _sm_meta(self.meta_dim, self.meta_perspective, self.meta_domain,
                             self.meta_length_mode, "Q2"),
        }


class SoMBenchQ2Output(BaseModel):
    questions: List[SoMBenchQ2Flat]


class SoMBenchQ3Flat(BaseModel):
    story: str = Field(description="以①②③编号的完整中文故事")
    question: str = Field(description="判断题题面（含待判断陈述）")
    correct_verdict: str = Field(description="是 / 否 / 无法确定 之一")
    meta_dim: str = Field(description="三级维度，如 1.1.1")
    meta_perspective: str = Field(default="third_person")
    meta_domain: str = Field(default="")
    meta_length_mode: str = Field(default="long")

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        cv = str(self.correct_verdict or "").strip().strip("。.，,!！?？\"'“”")
        if cv not in _SM_VERDICTS:
            raise ValueError(f"SoMBench Q3 非法 verdict={self.correct_verdict!r}，拒绝静默改写为'无法确定'")
        wrong = [v for v in _SM_VERDICTS if v != cv]  # 另两个判定作干扰
        return {
            "story": self.story,
            "question": self.question,
            "answer": {"correct_answers": [cv], "wrong_answers": wrong},
            "meta": _sm_meta(self.meta_dim, self.meta_perspective, self.meta_domain,
                             self.meta_length_mode, "Q3"),
        }


class SoMBenchQ3Output(BaseModel):
    questions: List[SoMBenchQ3Flat]


class SoMBenchQ4Flat(BaseModel):
    story: str = Field(description="以①②③编号的完整中文故事")
    question: str = Field(description="开放分析问题")
    reference_points: List[str] = Field(description="参考答案要点（3-8 条）")
    meta_dim: str = Field(description="三级维度，如 1.1.1（必须命中 q4 rubric 键）")
    meta_perspective: str = Field(default="third_person")
    meta_domain: str = Field(default="")
    meta_length_mode: str = Field(default="long")

    def to_storage_dict(self, synthesis_diagnosis=None) -> dict:
        pts = [str(p).strip() for p in (self.reference_points or []) if str(p).strip()]
        if not pts:
            raise ValueError(f"SoMBench Q4 缺少参考要点 reference_points: dim={self.meta_dim}")
        return {
            "story": self.story,
            "question": self.question,
            # 1 正 0 误 -> 下游 prompt_type() 判为 open
            "answer": {"correct_answers": ["\n".join(pts)], "wrong_answers": []},
            "meta": _sm_meta(self.meta_dim, self.meta_perspective, self.meta_domain,
                             self.meta_length_mode, "Q4", q4_reference=pts),
        }


class SoMBenchQ4Output(BaseModel):
    questions: List[SoMBenchQ4Flat]


SOMBENCH_SCHEMA_BY_QTYPE: Dict[str, Any] = {
    "Q1": SoMBenchQ1Output,
    "Q2": SoMBenchQ2Output,
    "Q3": SoMBenchQ3Output,
    "Q4": SoMBenchQ4Output,
}


SYNTHESIS_SCHEMA_REGISTRY: Dict[str, Any] = {
    "ToMBench": ToMBenchSynthesisOutput,
    "SocialIQA": SocialIQASynthesisOutput,
    "BigToM": BigToMSynthesisOutput,
    "EmoBench": EmoBenchSynthesisOutput,
    "FanToM": FanToMSynthesisOutput,
    "HiToM": HiToMSynthesisOutput,
}

# 通用 fallback schema
class _FallbackSynthesisOutput(BaseModel):
    questions: List[Dict[str, Any]] = Field(description="Generated questions")


# ============ 从维度诊断报告合成新数据 ============

def synthesize_from_reports(
    reports: List[Dict[str, Any]],
    dataset_name: str,
    synthesis_llm_config: Dict[str, Any],
    samples_per_report: int = 2,
    max_retries: int = 3,
    existing_pairs: Optional[set] = None,
    batch_size: int = 10,
    output_file: Optional[Path] = None,
    model_slug: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """从维度级诊断报告合成新样本，每份报告生成 samples_per_report 条题目。

    跳过 pass@k 验证，直接合成后交守门员过滤。

    Args:
        reports: DimensionDiagnosisReport dict 列表
        dataset_name: 数据集名称
        synthesis_llm_config: 合成模型配置
        samples_per_report: 每份报告生成的样本数
        max_retries: 生成失败时最多重试次数
        batch_size: 每批并发请求数，每批完成后立即写盘
        output_file: 若提供，每批完成后追加写入该文件
        model_slug: 合成模型安全标识，写入 meta.id 防止多模型合成 ID 碰撞

    Returns:
        (synthesized_data, stats) 元组
    """
    if not reports:
        logger.warning("No reports provided for synthesis")
        return [], {"total_reports": 0, "total_target": 0, "succeeded": 0, "failed": 0}

    # 与 prompts.py 对齐：未注册数据集默认使用 SocialIQASynthesisOutput，保证产出标准存储 schema。
    output_schema = SYNTHESIS_SCHEMA_REGISTRY.get(dataset_name, SocialIQASynthesisOutput)

    def _schema_for_report(r_idx: int):
        """SoMBench 按 report 的 qtype 选 schema；其余数据集恒用 output_schema。
        用 _meta.dimension（stage2 程序化写入、权威），避免读 LLM 回显的顶层 dimension。"""
        if dataset_name != "SoMBench":
            return output_schema
        rep = reports[r_idx]
        key = str((rep.get("_meta") or {}).get("dimension") or rep.get("dimension", ""))
        _dim, qtype = _sombench_parse_dim(key)
        return SOMBENCH_SCHEMA_BY_QTYPE.get(qtype, SoMBenchQ1Output)

    total_target = len(reports) * samples_per_report
    logger.info(
        f"synthesize_from_reports: {len(reports)} reports × {samples_per_report} = "
        f"{total_target} target questions, schema={output_schema.__name__}"
    )

    # pending_pairs: list of (report_idx, sample_idx)，跳过已生成的 pair
    _skip = existing_pairs or set()
    pending_pairs: List[Tuple[int, int]] = [
        (r_idx, s_idx)
        for r_idx in range(len(reports))
        for s_idx in range(samples_per_report)
        if (r_idx, s_idx) not in _skip
    ]
    results: Dict[Tuple[int, int], Dict[str, Any]] = {}
    last_failed: Dict[Tuple[int, int], Dict[str, Any]] = {}
    generation_attempts: Dict[Tuple[int, int], int] = {p: 0 for p in pending_pairs}

    # 客户端跨重试轮次复用，避免每轮重复创建连接池。
    client = runner.create_llm_client(synthesis_llm_config) if pending_pairs else None
    id_prefix = f"synthetic_{dataset_name.lower()}_{model_slug}" if model_slug else f"synthetic_{dataset_name.lower()}"

    for round_idx in range(max_retries):
        if not pending_pairs:
            break

        logger.info(f"  Round {round_idx + 1}/{max_retries}: generating {len(pending_pairs)} questions...")

        # 合成语言由 Stage 2 报告的 _meta.lang 决定（维度分组已按语言拆分）。
        gen_prompts = [
            build_stage2_generation_from_report_prompt(
                report=reports[r_idx],
                dataset_name=dataset_name,
                target_count=1,
                previous_question=last_failed.get((r_idx, s_idx)) if round_idx > 0 else None,
                lang=str((reports[r_idx].get("_meta") or {}).get("lang") or "en"),
            )
            for (r_idx, s_idx) in pending_pairs
        ]

        success_this_round = 0
        for batch_start in range(0, len(gen_prompts), batch_size):
            batch_prompts = gen_prompts[batch_start: batch_start + batch_size]
            batch_pairs = pending_pairs[batch_start: batch_start + batch_size]

            # SoMBench 一个 batch 可能混不同 qtype（schema），按 schema 子分组各调一次，
            # 再按原顺序拼回，保持与 batch_pairs 对齐。其余数据集走单一 schema。
            if dataset_name == "SoMBench":
                groups: Dict[Any, List[int]] = {}
                for i, (r_idx, _s) in enumerate(batch_pairs):
                    groups.setdefault(_schema_for_report(r_idx), []).append(i)
                gen_results_raw = [None] * len(batch_pairs)
                for schema, idxs in groups.items():
                    sub = client.batch_generate_structure(
                        [batch_prompts[i] for i in idxs], schema,
                        desc=f"Synthesizing {dataset_name}[{schema.__name__}]",
                        mode="create",
                    )
                    for i, res in zip(idxs, sub):
                        gen_results_raw[i] = res
            else:
                gen_results_raw = client.batch_generate_structure(
                    batch_prompts, output_schema,
                    desc=f"Synthesizing {dataset_name}",
                    mode="create",
                )

            batch_new: List[Dict[str, Any]] = []
            for pair, resp in zip(batch_pairs, gen_results_raw):
                r_idx, s_idx = pair
                generation_attempts[pair] = generation_attempts.get(pair, 0) + 1
                r = resp.content if resp else None
                if r is not None and hasattr(r, 'questions') and r.questions:
                    q = r.questions[0]
                    try:
                        if hasattr(q, "to_storage_dict"):
                            q_dict = q.to_storage_dict()
                        else:
                            q_dict = q if isinstance(q, dict) else dict(q)
                            q_dict.setdefault("meta", {})
                    except (ValueError, KeyError, TypeError) as exc:
                        logger.warning(f"  Synthesized item rejected for {pair}: {exc}")
                        continue

                    meta = q_dict.get("meta", {})
                    if isinstance(meta, dict):
                        meta["id"] = f"{id_prefix}_{r_idx:03d}_{s_idx}"
                        meta.setdefault("history", [])
                        # 写入语言标记（同时兼容 lang 与 EmoBench 的 language 字段）。
                        rep_lang = str((reports[r_idx].get("_meta") or {}).get("lang") or "en")
                        meta["lang"] = rep_lang
                        if dataset_name == "EmoBench":
                            meta.setdefault("language", rep_lang)

                    results[pair] = q_dict
                    batch_new.append(q_dict)
                    success_this_round += 1

            if output_file is not None and batch_new:
                output_file.parent.mkdir(parents=True, exist_ok=True)
                with open(output_file, "a", encoding="utf-8") as _f:
                    for item in batch_new:
                        clean = {k: v for k, v in item.items() if not k.startswith("_")}
                        _f.write(json.dumps(clean, ensure_ascii=False) + "\n")

        logger.info(f"  Round {round_idx + 1}: {success_this_round}/{len(pending_pairs)} generated")
        pending_pairs = [p for p in pending_pairs if p not in results]

    final_results = list(results.values())
    stats = {
        "total_reports": len(reports),
        "total_target": total_target,
        "succeeded": len(final_results),
        "failed": total_target - len(final_results),
        "total_generation_calls": sum(generation_attempts.values()),
    }

    logger.info(f"synthesize_from_reports complete: {len(final_results)}/{total_target} questions produced")
    return final_results, stats


# ============ 保存合成数据 ============

def save_synthesized_data(
    synthesized: List[Dict[str, Any]],
    dataset_name: str,
    output_path: str = "data_output/synth_raw",
    model_name: str = "unknown_model",
) -> Path:
    """保存合成数据为 JSONL（守门员过滤前的 raw 候选）

    Args:
        synthesized: 合成数据
        dataset_name: 数据集名称
        output_path: 输出目录
        model_name: 合成模型名称

    Returns:
        输出文件路径
    """
    output_dir = Path(output_path) / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_model = model_name.replace("/", "_").replace(":", "_").replace(" ", "_")
    output_file = output_dir / f"candidates_{safe_model}.jsonl"

    with open(output_file, "w", encoding="utf-8") as f:
        for item in synthesized:
            # 清理内部追踪字段
            clean = {k: v for k, v in item.items() if not k.startswith("_")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    logger.info(f"Saved {len(synthesized)} synthesized questions (raw) to {output_file}")
    return output_file


# ============ 阶段三：从诊断报告合成数据 ============

def run_stage3_synthesis(
    reports_dir: str,
    dataset_name: str,
    synthesis_llm_config: Dict[str, Any],
    samples_per_report: int = 2,
    max_retries: int = 3,
    output_dir: str = "data_output/synth_raw",
    model_name: str = "unknown_model",
    batch_size: int = 10,
) -> Optional[Path]:
    """从维度诊断报告（dimension_reports.jsonl）生成并保存原始候选数据

    Args:
        reports_dir:           diagnosis_reports 输出目录（含 dimension_reports.jsonl）
        dataset_name:          数据集名称
        synthesis_llm_config:  合成/生成模型配置
        samples_per_report:    每份报告生成的新样本数
        max_retries:           生成失败最多重试次数
        output_dir:            输出根目录（synth_raw，守门员过滤前）
        model_name:            合成模型名称

    Returns:
        保存候选数据的文件 Path；若无报告则返回 None
    """
    reports_dir_ = Path(reports_dir)
    reports_path = reports_dir_ / "dimension_reports.jsonl"

    if not reports_path.exists():
        raise FileNotFoundError(f"dimension_reports.jsonl not found: {reports_path}")

    logger.info(f"Stage 3 Synthesis: {dataset_name}")
    logger.info(f"  Reading from: {reports_path}")

    reports: List[Dict[str, Any]] = []
    with open(reports_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            reports.append(json.loads(line))

    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model_name or "unknown_model"))
    output_file = Path(output_dir) / dataset_name / f"candidates_{safe_model}.jsonl"
    meta_file = output_file.with_suffix(".meta.json")

    if not reports:
        logger.warning("  No reports found, skipping synthesis and clearing stale candidates")
        if output_file.exists():
            output_file.unlink()
        if meta_file.exists():
            meta_file.unlink()
        return None

    logger.info(f"  Loaded {len(reports)} dimension reports")

    # 读取已有候选文件，校验报告指纹 + 模型 slug + samples_per_report，防止复用过期报告/旧模型候选。
    reports_bytes = reports_path.read_bytes()
    synth_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "dataset": dataset_name,
                "model_slug": safe_model,
                "samples_per_report": samples_per_report,
                "reports_sha256": hashlib.sha256(reports_bytes).hexdigest(),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    prev_fingerprint = None
    if meta_file.exists():
        try:
            prev_fingerprint = json.loads(meta_file.read_text(encoding="utf-8")).get("synth_fingerprint")
        except Exception:
            prev_fingerprint = None

    expected_prefix = f"synthetic_{dataset_name.lower()}_{safe_model}_"
    id_pattern = re.compile(rf"^{re.escape(expected_prefix)}(\d+)_(\d+)$")
    existing_pairs: set = set()
    if output_file.exists():
        if prev_fingerprint != synth_fingerprint:
            logger.warning(f"  ⚠️  [{dataset_name}] 诊断报告或合成参数已变更（或旧版无指纹缓存），重建 {output_file.name}")
            output_file.unlink()
        else:
            valid_lines: List[str] = []
            had_bad_lines = False
            with open(output_file, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                        mid = str((item.get("meta") or {}).get("id", ""))
                        m = id_pattern.match(mid)
                        if m:
                            existing_pairs.add((int(m.group(1)), int(m.group(2))))
                            valid_lines.append(line.rstrip("\n"))
                        else:
                            had_bad_lines = True
                    except Exception:
                        had_bad_lines = True
            if had_bad_lines:
                output_file.write_text(
                    ("\n".join(valid_lines) + "\n") if valid_lines else "",
                    encoding="utf-8",
                )
            if existing_pairs:
                logger.info(f"  ⏭️  已有 {len(existing_pairs)} 条有效候选，只生成缺失的")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(
        json.dumps(
            {
                "dataset": dataset_name,
                "model_slug": safe_model,
                "samples_per_report": samples_per_report,
                "synth_fingerprint": synth_fingerprint,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    target_pairs = {
        (r_idx, s_idx)
        for r_idx in range(len(reports))
        for s_idx in range(samples_per_report)
    }
    total_target = len(target_pairs)
    if target_pairs.issubset(existing_pairs):
        logger.info(f"  ⏭️  [{dataset_name}] 所有 {total_target} 条已生成，跳过合成")
        return output_file

    synthesized, stats = synthesize_from_reports(
        reports=reports,
        dataset_name=dataset_name,
        synthesis_llm_config=synthesis_llm_config,
        samples_per_report=samples_per_report,
        max_retries=max_retries,
        existing_pairs=existing_pairs,
        batch_size=batch_size,
        output_file=output_file,
        model_slug=safe_model,
    )

    if not synthesized:
        logger.warning("  No new synthesized questions produced")
        return output_file if output_file.exists() else None

    total_written = len(existing_pairs) + len(synthesized)
    logger.info(f"Stage 3 done: {len(synthesized)} new + {len(existing_pairs)} existing = {total_written}/{total_target} saved to {output_file}")
    return output_file
