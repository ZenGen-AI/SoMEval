"""del_tom 协议的多数投票聚合。

del_tom 复用 repeats 机制对同一 sample 跑 n_samples=8 次(且不 shuffle，选项顺序一致)，
本模块把同一 sample 的多次结果折叠成「每样本一条」的判分结果，供 metric 阶段聚合。

- mcq_single(主路径):每次 extract_cot 得字母 → 多数投票(平局取字母序最小)。
- mcq_multi(退化):逐字母严格多数(某字母在 > n/2 个 repeat 的 boxed 集合中才计入)。
- open(退化):文本投票不可靠，取 repeat 最小的代表样本走正常 open LLM judge。
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional

from .judge import backfill_meta, judge_repeat
from .prompts import extract_record_choice
from .protocols import record_scoring_version
from .storage import is_empty_content, pred_content


def majority_vote_letter(letters: List[Optional[str]]) -> Optional[str]:
    """出现最多的非 None 字母；平局取字母序最小；全为 None 时返回 None。"""
    valid = [letter for letter in letters if letter]
    if not valid:
        return None
    counts = Counter(valid)
    top = max(counts.values())
    return sorted(letter for letter, count in counts.items() if count == top)[0]


def _validate_vote_group(sample_id: str, group: List[Dict[str, Any]], rep: Dict[str, Any]) -> None:
    """校验同一 sample_id 下的多次 repeat 选项映射与 repeat 编号唯一性，防止跨洗牌误投票。"""
    seen_repeats = set()
    ref_options = rep.get("options")
    ref_correct = rep.get("correct_letters")
    for record in group:
        rep_id = int(record.get("repeat", 0))
        if rep_id in seen_repeats:
            raise ValueError(f"Duplicate repeat={rep_id} for sample_id={sample_id!r} in vote_collapse.")
        seen_repeats.add(rep_id)
        if rep["prompt_type"] in ("mcq_single", "mcq_multi"):
            if record.get("options") != ref_options or record.get("correct_letters") != ref_correct:
                raise ValueError(
                    f"Inconsistent option mapping across repeats for sample_id={sample_id!r}; "
                    f"cannot majority-vote shuffled repeats."
                )


def _vote_single(
    group: List[Dict[str, Any]],
    rep: Dict[str, Any],
    *,
    scoring_version: Optional[int] = None,
) -> Dict[str, Any]:
    letters: List[Optional[str]] = []
    any_non_empty = False
    any_truncated = False
    any_non_truncated_non_empty = False
    for record in group:
        ver = record_scoring_version(record, scoring_version)
        content = pred_content(record)
        if ver >= 2 and (record.get("pred") or {}).get("finish_reason") == "length":
            any_truncated = True
            letters.append(None)
            continue
        if is_empty_content(content):
            letters.append(None)
            continue
        any_non_empty = True
        any_non_truncated_non_empty = True
        extracted = extract_record_choice(record, str(content), default="cot", scoring_version=ver)
        letters.append(extracted if isinstance(extracted, str) else None)

    voted = majority_vote_letter(letters)
    if voted is None:
        if any_truncated and not any_non_truncated_non_empty:
            reason = "truncated"
        elif any_non_empty:
            reason = "extraction_failed"
        else:
            reason = "content_none"
        return {
            "is_correct": False,
            "error_reason": reason,
            "extracted": None,
            "votes": letters,
        }
    correct_letters = rep.get("correct_letters") or []
    is_correct = voted in correct_letters
    return {
        "is_correct": is_correct,
        "error_reason": None if is_correct else "wrong_answer",
        "extracted": voted,
        "votes": letters,
    }


def _vote_multi(
    group: List[Dict[str, Any]],
    rep: Dict[str, Any],
    *,
    scoring_version: Optional[int] = None,
) -> Dict[str, Any]:
    n = len(group)
    counts: Counter = Counter()
    valid = 0
    any_non_empty = False
    any_truncated = False
    any_non_truncated_non_empty = False
    for record in group:
        ver = record_scoring_version(record, scoring_version)
        content = pred_content(record)
        if ver >= 2 and (record.get("pred") or {}).get("finish_reason") == "length":
            any_truncated = True
            continue
        if is_empty_content(content):
            continue
        any_non_empty = True
        any_non_truncated_non_empty = True
        extracted = extract_record_choice(record, str(content), default="cot", scoring_version=ver)
        if not extracted:
            continue
        valid += 1
        for letter in set(extracted):
            counts[letter] += 1

    if valid == 0:
        if any_truncated and not any_non_truncated_non_empty:
            reason = "truncated"
        elif any_non_empty:
            reason = "extraction_failed"
        else:
            reason = "content_none"
        return {
            "is_correct": False,
            "error_reason": reason,
            "extracted": None,
        }
    # 严格多数（docs/protocols.md 约定：分母为总 repeat 数 n）:某字母出现在 > n/2 个 repeat 中才计入。
    voted_set = sorted(letter for letter, count in counts.items() if count > n / 2)
    correct_letters = rep.get("correct_letters") or []
    is_correct = set(voted_set) == set(correct_letters)
    return {
        "is_correct": is_correct,
        "error_reason": None if is_correct else "wrong_answer",
        "extracted": voted_set,
    }


def vote_collapse(
    records: List[Dict[str, Any]],
    open_ctx: Any = None,
    *,
    scoring_version: Optional[int] = None,
):
    """把同一 sample 的多次 repeat 折叠成每样本一条 (代表 record, 判分结果)。

    open_ctx:OpenJudgeContext，open 题的退化判分按其模式分派(f1/llm_simple/rubric)。
    返回 (voted_records, voted_results),两者等长且一一对应,可直接喂给 aggregate_metrics。
    """
    groups: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
    for record in records:
        groups.setdefault(record["sample_id"], []).append(record)

    voted_records: List[Dict[str, Any]] = []
    voted_results: List[Optional[Dict[str, Any]]] = []
    open_reps: List[Dict[str, Any]] = []
    open_positions: List[int] = []

    for sample_id, group in groups.items():
        # 代表样本取 repeat 最小的一条，保证 meta / 分组键稳定可复现。
        rep = min(group, key=lambda record: int(record["repeat"]))
        _validate_vote_group(sample_id, group, rep)
        ptype = rep["prompt_type"]
        voted_records.append(rep)
        if ptype == "mcq_single":
            voted_results.append(_vote_single(group, rep, scoring_version=scoring_version))
        elif ptype == "mcq_multi":
            voted_results.append(_vote_multi(group, rep, scoring_version=scoring_version))
        else:
            # open → 退化为对代表样本做一次 LLM judge；
            # mcq_grouped(多问) → 不做逐字母投票，交给 judge_repeat 的 rule_judge_grouped
            #   对代表样本规则判一次(del_tom×grouped 是边界组合，按代表样本退化处理)。
            voted_results.append(None)
            open_positions.append(len(voted_results) - 1)
            open_reps.append(rep)

    if open_reps:
        open_results = judge_repeat(open_reps, open_ctx=open_ctx, scoring_version=scoring_version)
        for position, result in zip(open_positions, open_results):
            voted_results[position] = result

    for record, result in zip(voted_records, voted_results):
        backfill_meta(result, record)
    return voted_records, voted_results


__all__ = ["majority_vote_letter", "vote_collapse"]
