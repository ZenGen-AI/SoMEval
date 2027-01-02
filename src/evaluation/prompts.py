from __future__ import annotations

import hashlib
import logging
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from src.llm.client import LLMResponse

from .choice_extraction import extract_choices
from .lang import get_sample_lang
from .protocols import (
    LEGACY_SCORING_VERSION,
    extract_cot,
    extract_direct,
    find_all_boxed,
    record_scoring_version,
    strip_think_blocks,
)
from .types import AnswerBlock, PromptType, StandardizedSample

logger = logging.getLogger(__name__)


OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

OPEN_QA_BODY_TEMPLATE = """You are answering a question about a story.

Story:
{story}

Question:
{question}"""

OPEN_QA_TEMPLATE = """You are answering a question about a story.

Story:
{story}

Question:
{question}

Answer the question directly.
Return only the answer text."""

CHOICE_QA_TEMPLATE = """You are answering a question about a story.

Story:
{story}

Question:
{question}

Options:
{options_block}

{answer_instruction}"""

# 中文样本使用中文指令模板（参考 ToMBench 官方中文 prompt 风格）；
# 选项字母 A-Z 与 \boxed{} 输出协议保持不变，保证下游规则判分逻辑通用。
OPEN_QA_BODY_TEMPLATE_ZH = """请根据下面的故事回答问题。

故事：
{story}

问题：
{question}"""

OPEN_QA_TEMPLATE_ZH = """请根据下面的故事回答问题。

故事：
{story}

问题：
{question}

请直接回答问题。
只输出答案文本。"""

CHOICE_QA_TEMPLATE_ZH = """请根据下面的故事回答问题。

故事：
{story}

问题：
{question}

选项：
{options_block}

{answer_instruction}"""

ANSWER_INSTRUCTIONS = {
    ("en", "mcq_single"): "Select the single best option.\nPut your final answer letter inside \\boxed{}, e.g. \\boxed{A}.",
    ("en", "mcq_multi"): "Select every correct option.\nPut all your final answer letters inside one \\boxed{}, comma-separated, e.g. \\boxed{A,C}.",
    ("zh", "mcq_single"): "请选出唯一最合适的选项。\n将最终答案的选项字母放进 \\boxed{} 中，例如 \\boxed{A}。",
    ("zh", "mcq_multi"): "请选出所有正确的选项。\n将所有最终答案的选项字母放进同一个 \\boxed{} 中，用英文逗号分隔，例如 \\boxed{A,C}。",
}


def normalize_answer_block(
    answer: AnswerBlock,
    *,
    dataset_name: str = "",
    sample_id: str = "",
    strict_mcq_conflict: bool = False,
) -> AnswerBlock:
    """对正确/错误答案去重并剔除正误交集；当原题含干扰项但剔除交集后失去所有干扰项时可显式报错。"""
    raw_correct = list(answer.get("correct_answers") or [])
    raw_wrong = list(answer.get("wrong_answers") or [])
    correct_answers = list(dict.fromkeys(raw_correct))
    correct_set = set(correct_answers)
    wrong_answers: List[str] = []
    for text in dict.fromkeys(raw_wrong):
        if text in correct_set:
            logger.warning(
                "Sample %s (%s) has identical text in correct_answers and wrong_answers; dropping duplicate distractor.",
                sample_id,
                dataset_name,
            )
            continue
        wrong_answers.append(text)
    if strict_mcq_conflict and raw_wrong and not wrong_answers and len(correct_answers) == 1:
        raise ValueError(
            f"Sample {sample_id!r} ({dataset_name}) had conflicting wrong_answers identical to "
            "correct_answers; no distractors remain for MCQ construction."
        )
    return {"correct_answers": correct_answers, "wrong_answers": wrong_answers}


def build_option_bundle(
    dataset_name: str,
    sample_id: str,
    answer: AnswerBlock,
    repeat: int,
    shuffle: bool = True,
    *,
    force_mcq: bool = False,
) -> Tuple[Optional[Dict[str, str]], List[str], List[str], int]:
    # 只有“无干扰项且唯一正确答案”才是开放题（除非任务显式要求 force_mcq）；
    # 无 wrong 但多正确（如 5选5）仍按 MCQ 用正确项构造选项，避免被误判为开放题。
    cleaned = normalize_answer_block(
        answer,
        dataset_name=dataset_name,
        sample_id=sample_id,
        strict_mcq_conflict=True,
    )
    correct_answers = cleaned["correct_answers"]
    wrong_answers = cleaned["wrong_answers"]
    if not force_mcq and not wrong_answers and len(correct_answers) == 1:
        return None, [], [], 0

    option_rows = [{"text": text, "is_correct": True} for text in correct_answers] + [
        {"text": text, "is_correct": False} for text in wrong_answers
    ]
    if force_mcq and len(option_rows) < 2:
        raise ValueError(
            f"Sample {sample_id!r} ({dataset_name}) has fewer than 2 distinct options after conflict cleanup "
            f"(force_mcq=True, remaining={len(option_rows)})."
        )
    if len(option_rows) > len(OPTION_LETTERS):
        raise ValueError(f"Too many options for sample {sample_id}: {len(option_rows)}")

    # shuffle 必须可复现，所以只依赖 dataset/sample/repeat 生成确定性种子。
    # del_tom 传入固定 repeat=0，使同一 sample 各 repeat 共享一致的确定性洗牌顺序。
    seed_source = f"{dataset_name}|{sample_id}|{repeat}"
    seed = int(hashlib.sha256(seed_source.encode("utf-8")).hexdigest()[:16], 16)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(option_rows)

    letters = list(OPTION_LETTERS[: len(option_rows)])
    option_map = {letter: row["text"] for letter, row in zip(letters, option_rows)}
    correct_letters = [letter for letter, row in zip(letters, option_rows) if row["is_correct"]]
    wrong_letters = [letter for letter, row in zip(letters, option_rows) if not row["is_correct"]]
    return option_map, correct_letters, wrong_letters, seed


def prompt_type(answer: AnswerBlock) -> PromptType:
    # 开放题严格定义:去重规范化后无干扰项且正确答案恰好 1 个。
    # 防止“无 wrong 但多正确”(如 5选5)被误判为开放题——这类按多选题处理。
    cleaned = normalize_answer_block(answer)
    if not cleaned["wrong_answers"] and len(cleaned["correct_answers"]) == 1:
        return "open"
    if len(cleaned["correct_answers"]) > 1:
        return "mcq_multi"
    return "mcq_single"


# 把官方各自的答案格式(ToMBench [[X]] / EmoBench JSON / BigToM Answer:<option> / 生成式)
# 统一替换成本框架的 \boxed{} 协议。reasoning=True 时措辞允许“先推理再给答案”。
# 供 per-dataset 的 build_system_prompt 复用，保证下游 \boxed 抽取通用。
_BOXED_DIRECTIVE = {
    ("en", "mcq_single", False): "Give your answer as \\boxed{X}, where X is the letter of the single best option.",
    ("en", "mcq_single", True): "Reason step by step about the characters' mental states, then give your final answer as \\boxed{X}, where X is the letter of the single best option.",
    ("en", "mcq_multi", False): "Give your answer as one \\boxed{} containing every correct option letter, comma-separated, e.g. \\boxed{A,C}.",
    ("en", "mcq_multi", True): "Reason step by step, then give your final answer as one \\boxed{} containing every correct option letter, comma-separated, e.g. \\boxed{A,C}.",
    ("en", "mcq_grouped", False): "For each question in order, give its answer as a separate \\boxed{X}, e.g. \\boxed{A} for question 1 then \\boxed{C} for question 2.",
    ("en", "mcq_grouped", True): "Reason step by step, then for each question in order give its answer as a separate \\boxed{X}, e.g. \\boxed{A} for question 1 then \\boxed{C} for question 2.",
    ("en", "open", False): "Put your final answer as a short phrase inside \\boxed{}, e.g. \\boxed{Paris}.",
    ("en", "open", True): "Reason step by step, then put your final answer as a short phrase inside \\boxed{}, e.g. \\boxed{Paris}.",
    ("zh", "mcq_single", False): "请把答案放进 \\boxed{X},其中 X 是唯一最合适选项的字母。",
    ("zh", "mcq_single", True): "请先一步步推理角色的心理状态,然后把最终答案放进 \\boxed{X},其中 X 是唯一最合适选项的字母。",
    ("zh", "mcq_multi", False): "请把所有正确选项的字母放进同一个 \\boxed{} 中,用英文逗号分隔,例如 \\boxed{A,C}。",
    ("zh", "mcq_multi", True): "请先一步步推理,然后把所有正确选项的字母放进同一个 \\boxed{} 中,用英文逗号分隔,例如 \\boxed{A,C}。",
    ("zh", "mcq_grouped", False): "请按顺序对每一道问题各输出一个 \\boxed{X},例如第一问 \\boxed{A}、第二问 \\boxed{C}。",
    ("zh", "mcq_grouped", True): "请先一步步推理,然后按顺序对每一道问题各输出一个 \\boxed{X},例如第一问 \\boxed{A}、第二问 \\boxed{C}。",
    ("zh", "open", False): "请把最终答案以简短短语放进 \\boxed{} 中,例如 \\boxed{巴黎}。",
    ("zh", "open", True): "请先一步步推理,然后把最终答案以简短短语放进 \\boxed{} 中,例如 \\boxed{巴黎}。",
}


def boxed_directive(lang: str, current_prompt_type: PromptType, reasoning: bool) -> str:
    """返回 \\boxed{} 答题格式指令(替换官方各自的答案格式)。"""
    lang = "zh" if str(lang).lower().startswith("zh") else "en"
    return _BOXED_DIRECTIVE[(lang, current_prompt_type, reasoning)]


def render_options_block(option_map: Dict[str, str]) -> str:
    """渲染“字母. 文本”选项块；per-dataset prompt.py 复用，保证与默认模板一致。"""
    return "\n".join(f"{letter}. {text}" for letter, text in option_map.items())


def answer_instruction_for(lang: str, current_prompt_type: PromptType, include_instruction: bool) -> str:
    """协议评测(include_instruction=False)时答题格式指令由 system prompt 承载，body 留空。"""
    if not include_instruction:
        return ""
    return ANSWER_INSTRUCTIONS[(lang, current_prompt_type)]


def build_prompt(
    sample: StandardizedSample,
    option_map: Optional[Dict[str, str]],
    include_instruction: bool = True,
) -> str:
    override = (sample.get("meta") or {}).get("prompt_type_override")
    current_prompt_type = override or prompt_type(sample["answer"])
    # 指令语言跟随样本语言（meta.lang / meta.language），结构协议不变。
    lang = get_sample_lang(sample.get("meta"))
    if current_prompt_type == "open" or not option_map:
        if include_instruction:
            template = OPEN_QA_TEMPLATE_ZH if lang == "zh" else OPEN_QA_TEMPLATE
        else:
            template = OPEN_QA_BODY_TEMPLATE_ZH if lang == "zh" else OPEN_QA_BODY_TEMPLATE
        return template.format(story=sample["story"], question=sample["question"])

    # 在 prompt 中显式展示“字母 -> 文本”的当轮映射，方便 prediction 和 judge 对齐。
    options_block = "\n".join(f"{letter}. {text}" for letter, text in option_map.items())
    # include_instruction=False 时（协议评测），答题格式指令改由 system prompt 承载，user prompt 只留选项块。
    answer_instruction = ANSWER_INSTRUCTIONS[(lang, current_prompt_type)] if include_instruction else ""
    template = CHOICE_QA_TEMPLATE_ZH if lang == "zh" else CHOICE_QA_TEMPLATE
    return template.format(
        story=sample["story"],
        question=sample["question"],
        options_block=options_block,
        answer_instruction=answer_instruction,
    ).rstrip()


def extract_boxed(text: str, *, scoring_version: int = LEGACY_SCORING_VERSION) -> Optional[str]:
    if scoring_version >= 2:
        matches = find_all_boxed(text, strip_think=True)
        return matches[-1] if matches else None
    # v1 历史兼容：仅匹配非嵌套 \boxed{...} / \box{...}。
    matches = re.findall(r"\\box(?:ed)?\s*\{([^{}]*)\}", text)
    if not matches:
        return None
    return matches[-1]


def extract_final_answer(
    content: Optional[str],
    *,
    scoring_version: int = LEGACY_SCORING_VERSION,
) -> str:
    """判分用：取模型的最终答案文本。

    open 题的答题指令要求把最终答案放进 `\\boxed{}`，reasoning 协议（cot 等）下整段推理
    也在输出里。优先抽最后一个 `\\boxed{}` 拿到干净的最终答案；抽不到再回退全文
    （direct 直答、或未套 `\\boxed{}` 的输出）。v2 支持嵌套 LaTeX（如 \\boxed{\\text{Paris}}）
    并先剥离 <think> 块。
    """
    if not content:
        return ""
    raw = str(content)
    if scoring_version >= 2:
        raw = strip_think_blocks(raw).strip()
    boxed = extract_boxed(raw, scoring_version=scoring_version)
    return boxed if boxed is not None else raw


def extract_prediction_value(
    current_prompt_type: PromptType,
    response: Optional[LLMResponse],
    extractor: str = "legacy",
    *,
    scoring_version: int = LEGACY_SCORING_VERSION,
    options: Optional[Dict[str, str]] = None,
) -> Any:
    if response is None or response.content is None:
        return None
    if scoring_version >= 2 and getattr(response, "finish_reason", None) == "length":
        return None
    return extract_prediction_from_text(
        current_prompt_type,
        str(response.content),
        extractor,
        scoring_version=scoring_version,
        options=options,
    )


def extract_record_choice(
    record: Dict[str, Any],
    content: str,
    default: str = "legacy",
    *,
    scoring_version: Optional[int] = None,
) -> Any:
    """Keep per-repeat grading, voting and diagnostic output on the same policy.

    - extractor=="option_aware" (SoMBench 协议评测) 或 v2 下的 SoMBench legacy(Q1/Q2/Q3) 走
      choice_extraction.extract_choices（并按 ver=1|2 版本冻结历史行为）；
    - 其余 18 个任务的 MCQ 走 extract_prediction_from_text（支持句中/非末行 \\boxed{\\text{A}}，
      v2 同时校验选项范围并支持嵌套 LaTeX）。
    """
    extractor = record.get("extractor", default)
    ver = record_scoring_version(record, scoring_version)
    if extractor == "agent":
        return _normalize_agent_letters(record["prompt_type"], content)
    options = record.get("options") or {}
    qtype = (record.get("meta") or {}).get("qtype")
    is_sombench_legacy = record.get("dataset") == "SoMBench" and qtype in ("Q1", "Q2", "Q3")
    if extractor == "option_aware" or (ver >= 2 and is_sombench_legacy and options):
        return extract_choices(
            content,
            options,
            multiple=record["prompt_type"] == "mcq_multi",
            allow_text=qtype == "Q3",
            prefer_first=record.get("protocol") == "direct",
            scoring_version=ver,
        )
    return extract_prediction_from_text(
        record["prompt_type"],
        content,
        extractor,
        scoring_version=ver,
        options=options if ver >= 2 else None,
    )


def extract_prediction_from_text(
    current_prompt_type: PromptType,
    content: str,
    extractor: str = "legacy",
    *,
    scoring_version: int = LEGACY_SCORING_VERSION,
    options: Optional[Dict[str, str]] = None,
) -> Any:
    # judge 阶段直接拿 prediction.jsonl 里的 content 文本做提取，不依赖 LLMResponse 对象。
    text = (strip_think_blocks(content) if scoring_version >= 2 else content).strip()
    if current_prompt_type == "open":
        return text

    # agent 后端已按契约直接返回选项字母(不含 \boxed{})：mcq_single 是单个字母，
    # mcq_multi/grouped 是逗号分隔字母(如 "A,C")。这里只做归一化，不再找 \boxed{}。
    if extractor == "agent":
        return _normalize_agent_letters(current_prompt_type, text)

    # 协议感知的 boxed 提取：direct 取第一个 \boxed{}，cot 取最后一个，legacy 沿用历史的“最后一个”。
    # v2 下优先抽取显式 \boxed{}（支持嵌套 LaTeX）；若无盒，仅当整段输出（去 <think> 后）本身
    # 就是纯粹的合法选项字母（如思考模型在 content 只输出 "D" / "**E**" / "A, C"）时做保守回退，
    # 绝不从正文段落中抓取随机字母。
    if extractor == "direct":
        boxed = extract_direct(text, scoring_version=scoring_version)
    elif extractor == "cot":
        boxed = extract_cot(text, scoring_version=scoring_version)
    else:
        boxed = extract_boxed(text, scoring_version=scoring_version)

    is_bare_fallback = False
    if boxed is None:
        if scoring_version < 2 or not text or "\n" in text:
            return None
        bare = re.sub(r"^(?:[\s*$\x60]|\\[(\[])+", "", text).strip()
        bare = re.sub(r"(?:[\s*$\x60]|\\[)\]])+$", "", bare).strip()
        if not bare:
            return None
        boxed = bare
        is_bare_fallback = True

    if scoring_version >= 2:
        cleaned = boxed.replace(r"\&", "&")
        cleaned = re.sub(r"\\(?:,|;|quad\b|qquad\b)", " ", cleaned).strip()
        cleaned = re.sub(r"^\(\s*([^()]+?)\s*\)$", r"\1", cleaned).strip()
        cleaned = re.sub(r"[.。]+$", "", cleaned).strip()
        if not is_bare_fallback:
            cleaned = re.sub(r"\s+\band\b\s+", ", ", cleaned, flags=re.I)
        if not cleaned or re.search(r"[A-Za-z][a-z]|[a-z][A-Za-z]", cleaned):
            return None
        # 无盒裸答禁止连续双字母（如 "BAD" / "NO" / "OK"），与 SoMBench option_aware 对齐
        if is_bare_fallback and re.search(r"[A-Za-z]{2}", cleaned):
            return None
        if not re.fullmatch(r"[A-Za-z](?:[A-Za-z]|\s*(?:[,、;和及与&/]|以及)\s*[A-Za-z]|\s+[A-Za-z])*", cleaned):
            return None
        raw_letters = [ch.upper() for ch in re.findall(r"[A-Za-z]", cleaned)]
        if options and not set(raw_letters).issubset(options):
            return None
        if current_prompt_type == "mcq_multi":
            return sorted(set(raw_letters)) or None
        return raw_letters[0] if len(raw_letters) == 1 else None

    if current_prompt_type == "mcq_multi":
        # 从 boxed 内容提取字母列表并去重，天然兼容 "A,C" / "A, C" / "AC" 等写法。
        letters = []
        seen = set()
        for token in re.findall(r"[A-Za-z]", boxed):
            letter = token.upper()
            if letter not in seen:
                letters.append(letter)
                seen.add(letter)
        return letters or None

    m = re.search(r"[A-Za-z]", boxed)
    return m.group(0).upper() if m else None


def _normalize_agent_letters(current_prompt_type: PromptType, text: str) -> Any:
    """把 agent 返回的选项字母归一化成判分所需形态。

    - mcq_multi:抽取所有字母、去重、返回列表(兼容 "A,C" / "A, C" / "AC" / ["A","C"] 序列化后的文本)。
    - mcq_grouped:按顺序抽取全部字母（保留重复，如 ["A", "A"]）。
    - mcq_single:返回首个字母(大写)。
    无任何字母时返回 None → 落进现有 extraction_failed 判错，不 crash。
    """
    if current_prompt_type == "mcq_grouped":
        letters = [token.upper() for token in re.findall(r"[A-Za-z]", text)]
        return letters or None

    if current_prompt_type == "mcq_multi":
        letters: List[str] = []
        seen = set()
        for token in re.findall(r"[A-Za-z]", text):
            letter = token.upper()
            if letter not in seen:
                letters.append(letter)
                seen.add(letter)
        return letters or None

    m = re.search(r"[A-Za-z]", text)
    return m.group(0).upper() if m else None
