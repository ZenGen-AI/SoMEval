"""filter 共享工具函数。"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import logging

import pandas as pd

from src.evaluation.protocols import DEFAULT_SCORING_VERSION

logger = logging.getLogger(__name__)


def resolve_sample_id(row: Any, fallback_idx: int) -> str:
    """从 row 的 meta.id 提取 sample_id，保留整型 0；缺失或空白时回退 row_{idx}。

    Args:
        row: DataFrame row 或 dict
        fallback_idx: 回退索引

    Returns:
        sample_id 字符串
    """
    meta = row.get("meta")
    if isinstance(meta, dict):
        sid = meta.get("id")
        if sid is not None and not isinstance(sid, bool):
            sid_str = str(sid).strip()
            if sid_str:
                return sid_str
    return f"row_{fallback_idx}"


def row_to_sample(row: Any) -> Dict[str, Any]:
    """将 DataFrame row 转换为标准化的 sample dict。

    Args:
        row: DataFrame row

    Returns:
        dict 包含 story/question/answer/meta 字段
    """
    answer = row.get("answer")
    if not isinstance(answer, dict):
        answer = {"correct_answers": [], "wrong_answers": []}
    correct_raw = answer.get("correct_answers")
    wrong_raw = answer.get("wrong_answers")
    correct = list(correct_raw) if correct_raw is not None else []
    wrong = list(wrong_raw) if wrong_raw is not None else []
    meta = row.get("meta")
    return {
        "story": str(row.get("story", "") or ""),
        "question": str(row.get("question", "") or ""),
        "answer": {"correct_answers": correct, "wrong_answers": wrong},
        # 透传 meta，让下游 prompt 构造能感知样本语言（meta.lang / meta.language）。
        "meta": meta if isinstance(meta, dict) else {},
    }


# open 题 F1 判分的默认阈值（与 src/evaluation/open_judge 的 f1 模式同量纲）。
# 可由 filter/config.yaml 的 open_f1_threshold 覆盖，经各 eval 阶段透传。
DEFAULT_OPEN_F1_THRESHOLD = 0.5


def is_correct_open(
    response: Any,
    correct_answers: List[str],
    meta: Any = None,
    threshold: float = DEFAULT_OPEN_F1_THRESHOLD,
    scoring_version: int = DEFAULT_SCORING_VERSION,
) -> bool:
    """判断 open 题答案是否正确：模型输出与任一参考答案的 F1 >= 阈值。

    默认按 scoring_version=2 复用 eval 侧 F1 判分链路：
    - 拦截 finish_reason == "length" 的截断输出（直接判错）；
    - 先用 extract_final_answer 抽取最终答案（支持剥离 <think> 与嵌套 \\boxed{}）；
    - 调用 max_f1(..., scoring_version=scoring_version) 归一化中英文标点与缩写。
    """
    from src.evaluation.lang import get_sample_lang
    from src.evaluation.open_judge import max_f1
    from src.evaluation.prompts import extract_final_answer

    if response is None or response.content is None:
        return False
    if scoring_version >= 2 and getattr(response, "finish_reason", None) == "length":
        return False
    pred = extract_final_answer(response.content, scoring_version=scoring_version).strip()
    golds = [str(c) for c in (correct_answers or []) if str(c).strip()]
    if not pred or not golds:
        return False
    lang = get_sample_lang(meta)
    return max_f1(pred, golds, lang, scoring_version=scoring_version) >= threshold


def is_correct_mcq(
    prompt_type: str,
    response: Any,
    correct_letters: List[str],
    options: Optional[Dict[str, str]] = None,
    scoring_version: int = DEFAULT_SCORING_VERSION,
) -> bool:
    """判断 MCQ 答案是否正确（默认 scoring_version=2，透传 options 并拦截截断输出）。

    仅用于 mcq_single / mcq_multi。open 题请改用 is_correct_open（F1 判分）——
    open 题没有选项字母，correct_letters 恒为空，旧的“子串包含”分支已废弃。
    """
    from src.evaluation.prompts import extract_prediction_value

    if response is None or response.content is None:
        return False
    pred = extract_prediction_value(
        prompt_type,
        response,
        scoring_version=scoring_version,
        options=options,
    )
    if prompt_type == "mcq_single":
        return pred in correct_letters
    if prompt_type == "mcq_multi":
        return pred is not None and set(pred) == set(correct_letters)
    # open 题不应再走本函数（保留兜底：无字母可比，判错）。
    return False


def write_parquet(df: pd.DataFrame, out_path: Path, desc: str = "") -> None:
    """写入 parquet 文件的统一接口。

    Args:
        df: 要写入的 DataFrame
        out_path: 输出路径
        desc: 描述（用于日志）
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    prefix = f"[{desc}] " if desc else ""
    logger.info(f"{prefix}wrote {len(df)} rows → {out_path}")


def normalize_answer_dict(answer: Any) -> Dict[str, List[str]]:
    """规范化 answer dict，确保 correct_answers 和 wrong_answers 是 list。

    Args:
        answer: answer 字段（可能是 dict 或其他类型）

    Returns:
        规范化的 dict
    """
    if not isinstance(answer, dict):
        return {"correct_answers": [], "wrong_answers": []}

    ca = answer.get("correct_answers")
    wa = answer.get("wrong_answers")

    return {
        "correct_answers": list(ca) if ca is not None else [],
        "wrong_answers": list(wa) if wa is not None else [],
    }


def stringify_answer_list(values: Any, separator: str = ", ") -> str:
    """将 answer list 转换为字符串。

    Args:
        values: list、tuple 或其他类型
        separator: 分隔符

    Returns:
        字符串表示
    """
    if values is None:
        return ""
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        return str(values) if values not in (None, "", 0, False) else ""
    if len(values) == 0:
        return ""
    return separator.join(str(v) for v in values)


__all__ = [
    "resolve_sample_id",
    "row_to_sample",
    "is_correct_mcq",
    "is_correct_open",
    "DEFAULT_OPEN_F1_THRESHOLD",
    "write_parquet",
    "normalize_answer_dict",
    "stringify_answer_list",
]
