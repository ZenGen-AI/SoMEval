"""
从 SoMEval 评估结果加载 bad case。

读取 results/<dataset>/<model>/exp_*/prediction.jsonl（自动取最新 exp_*），
对配置的多个模型取 bad case 并集，每条 bad case 保留：
  - row_data: {story, question, correct_answers, wrong_answers, meta, prompt_type}
  - _actual_prompt: 原始 prompt（来自 prediction）
  - _wrong_answer: 模型给出的错误答案（raw_prediction letter）
  - _wrong_reasoning: 模型 reasoning（若有）
  - _gold_answer: 正确答案 letter（correct_letters[0]）
  - _hard: bool，≥2 个模型均答错 = True（高价值合成目标）

输出：data_output/bad_cases/<dataset_name>/bad_cases.jsonl
"""

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


def _infer_prompt_type(rec: Dict[str, Any]) -> str:
    ptype = rec.get("prompt_type")
    if isinstance(ptype, str) and ptype.strip():
        return ptype.strip()
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    if isinstance(meta.get("sub_questions"), list) and meta.get("sub_questions"):
        return "mcq_grouped"
    if rec.get("options") or rec.get("correct_letters"):
        corr = rec.get("correct_letters") or []
        return "mcq_multi" if len(corr) > 1 else "mcq_single"
    return "open"


def _is_v2_truncated(rec: Dict[str, Any]) -> bool:
    from src.evaluation.protocols import record_scoring_version

    pred = rec.get("pred")
    if not isinstance(pred, dict):
        return False
    return record_scoring_version(rec) >= 2 and pred.get("finish_reason") == "length"


def _pred_content_and_reasoning(rec: Dict[str, Any]) -> Tuple[str, str]:
    pred = rec.get("pred")
    pred_dict = pred if isinstance(pred, dict) else {}
    raw = rec.get("raw_prediction")
    content = raw if raw not in (None, "") else pred_dict.get("content")
    if isinstance(content, list):
        content_str = ",".join(str(x) for x in content)
    elif content is None:
        content_str = ""
    else:
        content_str = str(content)
    reasoning = str(pred_dict.get("reasoning") or "").strip()
    return content_str, reasoning


def _rule_is_wrong(rec: Dict[str, Any]) -> bool:
    """无 judge 明细时复用 evaluation 规则判定对错（支持单选/多选/grouped 及旧版 raw_prediction）。"""
    from src.evaluation.judge import rule_judge_grouped, rule_judge_mcq
    from src.evaluation.storage import is_empty_content

    pred = rec.get("pred")
    pred_content_val = pred.get("content") if isinstance(pred, dict) else None
    eval_rec = dict(rec)
    eval_rec["prompt_type"] = _infer_prompt_type(eval_rec)
    if is_empty_content(pred_content_val) and rec.get("raw_prediction") not in (None, ""):
        eval_rec["pred"] = {"content": str(rec["raw_prediction"]), "reasoning": ""}

    ptype = eval_rec["prompt_type"]
    if ptype == "mcq_grouped":
        return not bool(rule_judge_grouped(eval_rec).get("is_correct", False))
    if ptype in ("mcq_single", "mcq_multi"):
        return not bool(rule_judge_mcq(eval_rec).get("is_correct", False))
    if _is_v2_truncated(eval_rec):
        return True
    content_str, _ = _pred_content_and_reasoning(eval_rec)
    return not content_str.strip()


def _format_record_answers(dataset_name: str, rec: Dict[str, Any]) -> Tuple[str, str]:
    """按当前失败记录 r 自身（而非首模型 repeat=0）计算 (_gold_answer, _wrong_answer)。"""
    from src.evaluation.judge import rule_judge_grouped
    from src.evaluation.prompts import extract_record_choice

    ptype = _infer_prompt_type(rec)
    eval_rec = dict(rec, prompt_type=ptype)
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    pred_str, _ = _pred_content_and_reasoning(rec)
    truncated = _is_v2_truncated(rec)

    is_open = ptype == "open" or (dataset_name == "SoMBench" and str(meta.get("qtype")) == "Q4")
    if is_open:
        refs = meta.get("q4_reference") or rec.get("correct_answers") or []
        gold = "\n".join(str(p) for p in refs if str(p).strip())
        return gold, ("[truncated]" if truncated else pred_str.strip()[:500])

    if ptype == "mcq_grouped":
        subs = meta.get("sub_questions") or []
        gold = ",".join(
            (s.get("correct_letters") or ["?"])[0]
            for s in subs
            if isinstance(s, dict)
        )
        if truncated:
            return gold, "[truncated]"
        if not (isinstance(rec.get("pred"), dict) and rec["pred"].get("content")) and pred_str:
            eval_rec["pred"] = {"content": pred_str, "reasoning": ""}
        judged = rule_judge_grouped(eval_rec)
        sub_results = judged.get("sub_results") or []
        extracted_subs = [str(sr["extracted"]) for sr in sub_results if sr.get("extracted")]
        if extracted_subs:
            wrong = ",".join(extracted_subs)
        else:
            wrong = pred_str.strip()[:200]
        return gold, wrong

    correct_letters = [str(c).upper() for c in (rec.get("correct_letters") or []) if str(c).strip()]
    gold = ",".join(correct_letters)
    if truncated:
        return gold, "[truncated]"
    extracted = extract_record_choice(eval_rec, pred_str) if pred_str.strip() else None
    if isinstance(extracted, list) and extracted:
        wrong = ",".join(str(x) for x in extracted)
    elif isinstance(extracted, str) and extracted.strip():
        wrong = extracted.strip()
    else:
        wrong = pred_str.strip()[:200]
    return gold, wrong


def _find_prediction_file(results_root: Path, dataset_name: str, model: str, exp: Optional[str] = None) -> Optional[Path]:
    """在 results/<dataset>/<model>/exp_<tag>/ 下找 prediction.jsonl。

    exp 为 None 或空时自动取最新的 exp_* 目录。
    """
    base = results_root / dataset_name / model
    if not base.exists():
        return None
    if exp:
        tag = exp if exp.startswith("exp_") else f"exp_{exp}"
        pred = base / tag / "prediction.jsonl"
        return pred if pred.exists() else None
    # 自动取最新
    for exp_dir in reversed(sorted(base.glob("exp_*"))):
        pred = exp_dir / "prediction.jsonl"
        if pred.exists():
            return pred
    return None


def _find_metrics_file(pred_file: Path) -> Optional[Path]:
    """返回与 prediction.jsonl 同目录的逐样本明细文件，不存在则返回 None。

    新版 storage.save_metrics 把逐样本结果落到 detailed_metrics.jsonl（metrics.json 只剩
    avg_metrics）。为兼容旧产物，detailed_metrics.jsonl 缺失时退回旧版 metrics.json。
    """
    detailed = pred_file.parent / "detailed_metrics.jsonl"
    if detailed.exists():
        return detailed
    legacy = pred_file.parent / "metrics.json"
    return legacy if legacy.exists() else None


def _load_judge_results(metrics_file: Path) -> Dict[Tuple[str, int], bool]:
    """从逐样本明细加载 judge model 的判断结果。

    返回 {(sample_id_str, repeat): is_correct} 字典。
    当同一 (sample_id, repeat) 在多个 run 中出现时，任一 run 判为错误即视为错误
    （与 bad case 取并集的语义一致）。

    新版读 detailed_metrics.jsonl（每行一条 per_sample 明细）；旧版退回 metrics.json
    的 all_metrics[].per_sample_results。
    """

    def _merge(results: Dict[Tuple[str, int], bool], r: Dict[str, Any]) -> None:
        key = (str(r["sample_id"]), int(r.get("repeat", 0)))
        # 任一 run 答错则标记为错误
        if not r.get("is_correct", True):
            results[key] = False
        elif key not in results:
            results[key] = True

    results: Dict[Tuple[str, int], bool] = {}
    if metrics_file.suffix == ".jsonl":
        with open(metrics_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                _merge(results, json.loads(line))
        return results

    # 旧版 metrics.json 布局
    with open(metrics_file, encoding="utf-8") as f:
        data = json.load(f)
    for run in data.get("all_metrics", []):
        for r in run.get("per_sample_results", []):
            _merge(results, r)
    return results


def load_bad_cases_from_predictions(
    dataset_name: str,
    predictions_root: str,
    models: List[Dict[str, Any]],
    max_bad_cases: int = 0,
    output_dir: str = "data_output/bad_cases",
) -> Path:
    """
    读取多个模型的 prediction.jsonl，取 bad case 并集，写入 bad_cases.jsonl。

    Args:
        dataset_name:      数据集名称（ToMBench / BigToM / ...）
        predictions_root:  SoMEval results/ 根目录，布局为 <dataset>/<model>/exp_<tag>/prediction.jsonl
        models:            模型列表，每项 {"name": str, "exp": str|None}
        max_bad_cases:     0=不限制，>0=每数据集最多 N 条 bad case
        output_dir:        输出根目录

    Returns:
        包含 bad_cases.jsonl 的目录 Path
    """
    if not models:
        raise ValueError("models list must be non-empty; configure models under each dataset in config.yaml")

    results_root = Path(predictions_root)

    # sample_key(sample_id 优先，缺省回退 sample_index) → {model_name: [records]}
    sample_records: Dict[str, Dict[str, List[Dict]]] = {}
    sample_order: Dict[str, Tuple[int, str]] = {}
    # model_name → judge 查找表 {(sample_id_str, repeat): is_correct}
    judge_tables: Dict[str, Dict[Tuple[str, int], bool]] = {}
    loaded_models = 0

    for model_cfg in models:
        model = model_cfg["name"]
        exp = model_cfg.get("exp") or None
        pred_file = _find_prediction_file(results_root, dataset_name, model, exp)
        if pred_file is None:
            logger.warning(f"    ⚠️  找不到预测文件: {model} (exp={exp})")
            continue
        loaded_models += 1
        logger.info(f"    📄 读取: {pred_file.relative_to(results_root)}")

        # 加载 judge model 判断结果（detailed_metrics.jsonl / 旧版 metrics.json 与 prediction.jsonl 同目录）
        metrics_file = _find_metrics_file(pred_file)
        if metrics_file is not None:
            table = _load_judge_results(metrics_file)
            if table:
                judge_tables[model] = table
                logger.info(f"       ✓ 加载 judge 结果: {metrics_file.name} ({len(table)} 条)")
            else:
                logger.warning(
                    f"       ⚠️  {metrics_file.name} 未包含逐样本 judge 结果（0 条），将回退规则判断"
                )
        else:
            logger.warning(f"       ⚠️  未找到 detailed_metrics.jsonl/metrics.json，将用规则判断对错: {pred_file.parent}")

        model_records: Dict[str, List[Dict]] = {}
        with open(pred_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                idx = rec.get("sample_index", rec.get("sample_idx", -1))
                raw_sid = rec.get("sample_id")
                if raw_sid is not None and str(raw_sid).strip() != "":
                    key = str(raw_sid)
                elif isinstance(idx, int) and idx >= 0:
                    key = f"idx:{idx}"
                else:
                    continue
                # 同模型内不同题面/故事意外共享 sample_id 时按 idx 消歧，避免合并错题。
                existing_same = model_records.get(key)
                if existing_same and (
                    (existing_same[0].get("question") and rec.get("question") and existing_same[0].get("question") != rec.get("question"))
                    or (existing_same[0].get("story") and rec.get("story") and existing_same[0].get("story") != rec.get("story"))
                ):
                    logger.warning(f"    ⚠️  模型 {model} 内 sample_id={key!r} 对应不同题面/故事，按 sample_index={idx} 消歧")
                    key = f"{key}#idx:{idx}"
                model_records.setdefault(key, []).append(rec)
                if key not in sample_order:
                    sort_idx = idx if isinstance(idx, int) and idx >= 0 else sys.maxsize
                    sample_order[key] = (sort_idx, key)

        for key, recs in model_records.items():
            if key in sample_records:
                existing_first = next(iter(sample_records[key].values()))[0]
                if existing_first.get("question") and recs[0].get("question") and existing_first.get("question") != recs[0].get("question"):
                    raise ValueError(
                        f"Cross-model sample_id={key!r} question mismatch for {dataset_name} ({model}); "
                        "refusing to merge unrelated samples under the same sample_id."
                    )
                if existing_first.get("story") and recs[0].get("story") and existing_first.get("story") != recs[0].get("story"):
                    raise ValueError(
                        f"Cross-model sample_id={key!r} story mismatch for {dataset_name} ({model}); "
                        "refusing to merge unrelated samples under the same sample_id."
                    )
            else:
                sample_records[key] = {}
            sample_records[key][model] = recs

        logger.info(f"       ✓ 加载 {len(model_records)} 个样本")

    if loaded_models == 0:
        raise FileNotFoundError(
            f"No prediction files found for dataset {dataset_name!r} under {results_root}"
        )

    # 对每个样本，把所有答错的 (model, repeat) 各自产生一条 bad case
    bad_cases: List[Dict[str, Any]] = []

    def _judge_is_wrong(model_name: str, rec: Dict) -> bool:
        """优先用 detailed_metrics.jsonl/metrics.json 的 judge 结果；del_tom 仅导出实际答错 repeat。"""
        judge = judge_tables.get(model_name)
        if judge is not None:
            sid_str = str(rec.get("sample_id", rec.get("sample_index", "")))
            repeat_num = int(rec.get("repeat", 0))
            is_correct = judge.get((sid_str, repeat_num))
            if rec.get("protocol") == "del_tom":
                # del_tom 投票结果只落 repeat=0：先看整体投票是否判错，再核查本条 repeat 自身是否答错，
                # 防止多数投错时把实际答对的 repeat 导出成 _wrong_answer == _gold_answer。
                voted_correct = is_correct if is_correct is not None else judge.get((sid_str, 0))
                if voted_correct is True:
                    return False
                if voted_correct is False:
                    if _infer_prompt_type(rec) == "open":
                        return repeat_num == 0
                    if _is_v2_truncated(rec):
                        # 隔离 del_tom 中的技术截断 repeat，防止截断样本含金标造成 _wrong_answer == _gold_answer。
                        return False
                    return _rule_is_wrong(rec)
            elif is_correct is not None:
                return not is_correct
        return _rule_is_wrong(rec)

    ordered_keys = sorted(sample_records.keys(), key=lambda k: sample_order.get(k, (sys.maxsize, k)))
    for sample_key in ordered_keys:
        model_data = sample_records[sample_key]

        # 取任一模型的第一条记录拿到 row_data（题干/原文/meta 跨模型相同）
        first_model = next(iter(model_data))
        ref_rec = model_data[first_model][0]
        ref_meta = ref_rec.get("meta", {}) or {}
        if isinstance(ref_meta, str):
            try:
                ref_meta = json.loads(ref_meta)
            except Exception:
                ref_meta = {}
        if not isinstance(ref_meta, dict):
            ref_meta = {}

        row_data = {
            "story":           ref_rec.get("story", ""),
            "question":        ref_rec.get("question", ""),
            "correct_answers": ref_rec.get("correct_answers", []),
            "wrong_answers":   ref_rec.get("wrong_answers", []),
            "meta":            ref_meta,
            "prompt_type":     ref_rec.get("prompt_type", "mcq_single"),
        }

        # 统计该 sample 跨所有模型的总答错 repeat 数，作为难度评级
        total_wrong_count = 0
        for model_name, model_recs in model_data.items():
            for r in model_recs:
                if _judge_is_wrong(model_name, r):
                    total_wrong_count += 1

        if total_wrong_count == 0:
            continue

        # 每个答错的 repeat 单独产生一条 bad case，按该条记录自身的选项映射计算 gold/wrong
        for model_name, model_recs in model_data.items():
            for r in model_recs:
                if not _judge_is_wrong(model_name, r):
                    continue
                gold, wrong_answer = _format_record_answers(dataset_name, r)
                _, wrong_reasoning = _pred_content_and_reasoning(r)
                rec_idx = r.get("sample_index", r.get("sample_idx", -1))
                bad_case = {
                    "sample_id":        str(r.get("sample_id", sample_key)),
                    "sample_idx":       rec_idx,
                    "dataset":          dataset_name,
                    "row_data":         row_data,
                    "_actual_prompt":   r.get("prompt", ""),
                    "_wrong_answer":    wrong_answer,
                    "_wrong_reasoning": wrong_reasoning,
                    "_gold_answer":     gold,
                    "_difficulty":      total_wrong_count,
                    "_model":           model_name,
                    "_repeat":          r.get("repeat", 0),
                }
                bad_cases.append(bad_case)

    total_bad = len(bad_cases)
    logger.info(f"    📊 收集到 {total_bad} 条错误记录（跨模型、跨 repeat）")

    # difficulty 高的优先，同样本内按 sample_idx/sample_id/model/repeat 稳定排序
    bad_cases.sort(key=lambda c: (-c["_difficulty"], c["sample_idx"], c.get("sample_id", ""), c["_model"], c["_repeat"]))

    if max_bad_cases > 0 and len(bad_cases) > max_bad_cases:
        import collections

        by_dim: Dict[str, List[Dict]] = collections.defaultdict(list)
        for bc in bad_cases:
            dim = get_dimension_key(bc["row_data"].get("meta", {}), dataset_name)
            by_dim[dim].append(bc)

        logger.info(f"    ⚠️  超出上限 {max_bad_cases}，按维度比例采样...")

        if len(by_dim) > 1:
            total_bad = len(bad_cases)
            dim_quotas: Dict[str, int] = {}
            allocated = 0
            dims_sorted = sorted(by_dim.items())

            for dim, cases in dims_sorted:
                q = max(1, round(max_bad_cases * len(cases) / total_bad))
                dim_quotas[dim] = q
                allocated += q
            diff = allocated - max_bad_cases
            ordered_dims = sorted(dims_sorted, key=lambda x: -len(x[1]))
            while diff != 0:
                progressed = False
                for dim, _ in ordered_dims:
                    if diff == 0:
                        break
                    if diff > 0 and dim_quotas[dim] > 1:
                        dim_quotas[dim] -= 1
                        diff -= 1
                        progressed = True
                    elif diff < 0:
                        dim_quotas[dim] += 1
                        diff += 1
                        progressed = True
                if not progressed:
                    break

            selected: List[Dict[str, Any]] = []
            remainder_pool: List[Dict[str, Any]] = []
            for dim, cases in dims_sorted:
                quota = dim_quotas[dim]
                selected.extend(cases[:quota])
                remainder_pool.extend(cases[quota:])
            remaining = max_bad_cases - len(selected)
            if remaining > 0 and remainder_pool:
                selected.extend(remainder_pool[:remaining])
            bad_cases = selected[:max_bad_cases]
            logger.info(f"       采样后保留 {len(bad_cases)} 条")
        else:
            logger.info(f"       采样后保留 {max_bad_cases} 条（原 {len(bad_cases)} 条）")
            bad_cases = bad_cases[:max_bad_cases]

    # 写输出
    out_dir = Path(output_dir) / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bad_cases.jsonl"

    with open(out_path, "w", encoding="utf-8") as f:
        for case in bad_cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    logger.info(f"    💾 保存到: {out_path}")

    # 计算每个维度的总样本数、答错样本数、错误率，供 Stage 2 按错误率分配报告配额
    dim_total: Dict[str, int] = {}
    dim_wrong: Dict[str, int] = {}
    for sample_key in ordered_keys:
        model_data = sample_records[sample_key]
        first_model = next(iter(model_data))
        ref_rec = model_data[first_model][0]
        meta = ref_rec.get("meta", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        dim = get_dimension_key(meta, dataset_name)
        dim_total[dim] = dim_total.get(dim, 0) + 1
        has_wrong = any(
            _judge_is_wrong(model_name, r)
            for model_name, recs in model_data.items()
            for r in recs
        )
        if has_wrong:
            dim_wrong[dim] = dim_wrong.get(dim, 0) + 1

    dim_stats = {
        dim: {
            "total": dim_total[dim],
            "wrong": dim_wrong.get(dim, 0),
            "error_rate": dim_wrong.get(dim, 0) / dim_total[dim] if dim_total[dim] > 0 else 0.0,
        }
        for dim in dim_total
    }
    stats_path = out_dir / "dim_stats.json"
    stats_path.write_text(json.dumps(dim_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 显示 top 5 错误率最高的维度
    top_error_dims = sorted(dim_stats.items(), key=lambda x: -x[1]["error_rate"])[:5]
    logger.info(f"    📈 维度错误率 Top 5:")
    for dim, stats in top_error_dims:
        logger.info(f"       • {dim}: {stats['error_rate']:.1%} ({stats['wrong']}/{stats['total']})")

    return out_dir


def load_bad_cases_all_datasets(
    config: Dict[str, Any],
    max_bad_cases: int = 0,
    only_dataset: str = "",
) -> Dict[str, Path]:
    """对所有配置数据集加载 bad case"""
    predictions_root = config.get("predictions_root", "results")
    output_dir = str(Path(config["output_path"]) / "bad_cases")

    synthesis_datasets = config.get("synthesis_datasets", [])
    results: Dict[str, Path] = {}

    for dataset_info in synthesis_datasets:
        dataset_name = dataset_info["name"]
        if only_dataset and dataset_name != only_dataset:
            continue
        models = dataset_info.get("models", [])
        if not models:
            logger.warning(f"  {dataset_name}: no models configured, skipping")
            continue
        try:
            out_dir = load_bad_cases_from_predictions(
                dataset_name=dataset_name,
                predictions_root=predictions_root,
                models=models,
                max_bad_cases=max_bad_cases,
                output_dir=output_dir,
            )
            results[dataset_name] = out_dir
        except Exception as e:
            logger.error(f"Failed to load bad cases for {dataset_name}: {e}")
            import traceback; traceback.print_exc()

    return results


def get_dimension_key(meta: Any, dataset_name: str) -> str:
    """从 meta 字段提取维度键（兼容 dict/str/None 及大小写字段名）

    各数据集维度字段映射：
      ToMBench    → meta.ability
      BigToM      → meta.condition_type（优先），否则 meta.dimension[0]
      SocialIQA / EmoBench → meta.dimension[0]
      HiToM       → str(meta.order)
      FanToM      → meta.question_type，或从 meta.id 解析

    多语言数据集（ToMBench/EmoBench 含 zh 行）按语言拆分维度组：
    非英文样本的维度键追加 "__{lang}" 后缀，保证诊断/合成的语言闭环干净。
    """
    from src.evaluation.lang import get_sample_lang

    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if not isinstance(meta, dict):
        meta = {}

    # zh/en bad case 不混组：诊断报告与后续合成的语言由分组决定。
    lang = get_sample_lang(meta)
    suffix = f"__{lang}" if lang != "en" else ""

    if dataset_name == "ToMBench":
        ability = meta.get("ability", meta.get("Ability", ""))
        return (str(ability) if ability else "unknown") + suffix

    elif dataset_name == "BigToM":
        ct = meta.get("condition_type", meta.get("Condition_type", ""))
        if ct:
            return str(ct)
        dim = meta.get("dimension", meta.get("Dimension", ["unknown"]))
        if isinstance(dim, list):
            return str(dim[0]) if dim else "unknown"
        return str(dim) if dim else "unknown"

    elif dataset_name in ("SocialIQA", "EmoBench"):
        dim = meta.get("dimension", meta.get("Dimension", ["unknown"]))
        if isinstance(dim, list):
            return (str(dim[0]) if dim else "unknown") + suffix
        return (str(dim) if dim else "unknown") + suffix

    elif dataset_name == "HiToM":
        order = meta.get("order", meta.get("Order", None))
        return f"order_{order}" if order is not None else "unknown"

    elif dataset_name == "FanToM":
        qt = meta.get("question_type", meta.get("question_Type", ""))
        if qt:
            return str(qt)
        meta_id = str(meta.get("id", ""))
        parts = meta_id.split("__")
        return parts[1] if len(parts) > 1 else "unknown"

    elif dataset_name == "SoMBench":
        # SoMBench 题型异构（Q1-Q4），把 qtype 编进维度键 → 每份诊断报告 qtype 同质，
        # 合成时据此选 qtype 专属 format/schema。dim 形如 "1.1.1"（含点不含下划线）。
        dim, qtype = meta.get("dim", ""), meta.get("qtype", "")
        base = f"{dim}__{qtype}" if dim and qtype else (str(dim) or "unknown")
        return base + suffix   # SoMBench 恒为 zh → suffix == "__zh"

    else:
        dim = meta.get("dimension", meta.get("Dimension", ["unknown"]))
        if isinstance(dim, list):
            return str(dim[0]) if dim else "unknown"
        return str(dim) if dim else "unknown"
