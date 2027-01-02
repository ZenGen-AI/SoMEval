from __future__ import annotations

from typing import Any, Dict, List

from src.evaluation.task_metrics import (
    add_dimension,
    by_meta,
    first_value,
    hierarchical_metrics,
    make_split,
    meta,
    safe_div,
)


def _step_kind(record: Dict[str, Any]) -> str:
    """把 meta.step 归一成 belief_update / belief_matching / unknown。"""
    step = first_value(meta(record).get("step"), default="").lower()
    if step in {"time_t+1", "time_t1", "t+1", "time_t_1", "belief_update"}:
        return "belief_update"
    if step in {"time_t", "t", "time_t0", "belief_matching"}:
        return "belief_matching"
    return "unknown"


def compute_metrics(records: List[Dict[str, Any]], per_sample_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = hierarchical_metrics(
        records,
        per_sample_results,
        [
            ("step", lambda r: [_step_kind(r)]),
            # modus：推理式（ponens 肯定前件 / tollens 否定后件）；
            # types_of_relation：条件规则的关系类型（事件→事件 / 事件→心理状态）。
            ("modus", by_meta("modus")),
            ("types_of_relation", by_meta("types_of_relation")),
        ],
    )

    bu_correct = bu_total = bm_correct = bm_total = 0
    for record, result in zip(records, per_sample_results):
        kind = _step_kind(record)
        if kind == "belief_update":
            bu_total += 1
            bu_correct += int(result["is_correct"])
        elif kind == "belief_matching":
            bm_total += 1
            bm_correct += int(result["is_correct"])

    bu_acc = safe_div(bu_correct, bu_total)
    bm_acc = safe_div(bm_correct, bm_total)
    # 仅在非空 split 上求均分，避免单侧为空时 BREU 被拉半（(1.0 + 0.0) / 2 = 0.5）。
    non_empty_accs = []
    if bu_total > 0:
        non_empty_accs.append(bu_acc)
    if bm_total > 0:
        non_empty_accs.append(bm_acc)
    breu = sum(non_empty_accs) / len(non_empty_accs) if non_empty_accs else 0.0
    add_dimension(metrics, "belief_reasoning", {
        "BREU": make_split(breu, bu_total + bm_total),
        "BU-Acc": make_split(bu_acc, bu_total),
        "BM-Acc": make_split(bm_acc, bm_total),
    })
    return metrics
