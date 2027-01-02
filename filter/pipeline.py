#!/usr/bin/env python3
"""V3 数据飞轮决策树编排器。

以 split（单个 parquet 文件）为最小处理单元，每个 split 独立迭代评估+修复。

    [输入] train_datasets/{dataset}/{split}.parquet
        ↓ Phase B 全量 pass@k
        ├─ all_passed                    → label=easy, repair_type=easy
        ├─ partial / all_failed
        │     ↓ Phase C answerability
        │     ├─ unanswerable             → label=bad, repair_type=unanswerable
        │     ├─ all_failed + answerable  → label=hard, repair_type=None
        │     └─ partial + answerable
        │           ↓ Phase D shortcut 三探测
        │           ├─ is_shortcut         → label=shortcut, repair_type=shortcut
        │           └─ not_shortcut        → label=medium, repair_type=None
        ↓ Phase E 修复（label∈{easy,bad,shortcut}）→ 下一轮输入
        ↓ 最后一轮修复产出 → 额外纯评估轮（不修复）

    [输出] filter_output/_intermediate/{dataset}/split_{stem}/
              eval_iter{N}/passk.parquet
              eval_iter{N}/answerability.parquet
              eval_iter{N}/shortcut.parquet
              eval_iter{N}/labels.parquet
              eval_iter{N}/repaired.parquet
              eval_iter{N}/summary.json
              sampled_input.parquet   ← iter=1 采样后保存，finalize 用
           filter_output/datasets/{dataset}_filtered.parquet
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from filter.base import (
    read_filter_config,
    load_answer_models,
    load_judge_client,
)
from filter.eval import (
    _BUCKET_ALL_FAILED,
    _BUCKET_ALL_PASSED,
    _BUCKET_API_ERROR,
    _BUCKET_PARTIAL,
    run_answerability_on_df,
    run_passk_on_df,
    run_shortcut_on_df,
    write_answerability_parquet,
    write_passk_parquet,
    write_shortcut_parquet,
)
from filter.repair import (
    repair_samples,
    write_repaired_parquet,
)
from filter.utils import resolve_sample_id

logger = logging.getLogger(__name__)

_ITER_CACHE_FILES = (
    "passk.parquet",
    "answerability.parquet",
    "shortcut.parquet",
    "labels.parquet",
    "repaired.parquet",
    "summary.json",
)
_ITER_META_FILE = "iter_meta.json"


# ──────────────────────────────────────────────────────────────────────────────
# V3 数据飞轮固定参数（不需要用户配置）
# ──────────────────────────────────────────────────────────────────────────────

_PASS_K = 3                    # pass@k 的 k 值
_OPEN_F1_THRESHOLD = 0.5       # open 题 F1 判分阈值（与 filter/utils.DEFAULT_OPEN_F1_THRESHOLD 一致）
_MAX_ITER_DEFAULT = 3          # 默认修复迭代上限
_PASSK_ENABLED_DEFAULT = True  # 是否启用 pass@k 难度分桶（关闭则全部按 partial 走后续阶段）
_ANSWERABILITY_ENABLED_DEFAULT = True  # 是否启用可回答性判断
_SHORTCUT_ENABLED = True       # 是否启用 shortcut 检测
_SHORTCUT_THRESHOLD = "majority"  # majority = ceil(k/2)
_SHORTCUT_DIMENSIONS = ["no_story", "no_question", "no_options"]
_SKIP_ANSWERABILITY_ON_ALL_PASSED = True  # all_passed 直接判 easy
_REPAIR_ENABLED_TYPES = ["unanswerable", "easy", "shortcut"]

_LABEL_EASY = "easy"
_LABEL_HARD = "hard"
_LABEL_MEDIUM = "medium"
_LABEL_SHORTCUT = "shortcut"
_LABEL_BAD = "bad"
_LABEL_API_ERROR = "api_error"
_LABEL_UNFIXABLE = "unfixable"
_KEEP_LABELS = {_LABEL_HARD, _LABEL_MEDIUM}


# ──────────────────────────────────────────────────────────────────────────────
# 配置 & 输入加载
# ──────────────────────────────────────────────────────────────────────────────


def load_filter_config() -> Dict[str, Any]:
    """读 filter/config.yaml，提取 paths、sampling 和 max_iter 配置。"""
    cfg = read_filter_config()

    paths = cfg.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("config.yaml 缺 paths 段")

    required = ("input_root", "output_root")
    missing = [k for k in required if k not in paths]
    if missing:
        raise ValueError(f"config.yaml paths 缺字段: {missing}")

    sampling = cfg.get("sampling") or {}
    max_iter = cfg.get("max_iter", _MAX_ITER_DEFAULT)

    return {
        "input_root": str(paths["input_root"]),
        "output_root": str(paths["output_root"]),
        "sampling_enabled": bool(sampling.get("enabled", False)),
        "max_samples": int(sampling.get("max_samples", 100)),
        "max_iter": int(max_iter),
        "pass_k": int(cfg.get("pass_k", _PASS_K)),          # 弱模型 pass@k 的 k
        "shortcut_k": int(cfg.get("shortcut_k", _PASS_K)),  # shortcut 探测的 k（独立于 pass_k）
        "open_f1_threshold": float(cfg.get("open_f1_threshold", _OPEN_F1_THRESHOLD)),  # open 题 F1 判分阈值
        "passk_enabled": bool(cfg.get("passk_enabled", _PASSK_ENABLED_DEFAULT)),
        "answerability_enabled": bool(cfg.get("answerability_enabled", _ANSWERABILITY_ENABLED_DEFAULT)),
        "shortcut_enabled": bool(cfg.get("shortcut_enabled", _SHORTCUT_ENABLED)),
        "repair_enabled": bool(cfg.get("repair_enabled", True)),
    }


def _split_dir(output_root: str, dataset: str, split_stem: str) -> Path:
    """返回某个 split 的输出根目录（中间产物）。"""
    return Path(output_root) / "_intermediate" / dataset / f"split_{split_stem}"


def _iter_dir(split_root: Path, iter_n: int) -> Path:
    return split_root / f"eval_iter{iter_n}"


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """将 Parquet 读取的 numpy array 字段统一转换为 Python 原生 list。

    Parquet/Arrow 格式会将嵌套列表存储为 Arrow 数组，pandas 读取后转换为
    numpy.ndarray。直接对这些对象做布尔判断或保存为 parquet 会出错。
    在数据进入 pipeline 前统一转换，从根本上解决类型问题。
    """
    def _to_native(val: Any) -> Any:
        if hasattr(val, "tolist"):
            return val.tolist()
        return val

    def _normalize_answer(ans: Any) -> Dict[str, Any]:
        if not isinstance(ans, dict):
            return {"correct_answers": [], "wrong_answers": []}
        ca = ans.get("correct_answers")
        wa = ans.get("wrong_answers")
        return {
            "correct_answers": _to_native(ca) if ca is not None else [],
            "wrong_answers": _to_native(wa) if wa is not None else [],
        }

    def _normalize_meta(meta: Any) -> Any:
        if not isinstance(meta, dict):
            return meta
        return {k: _to_native(v) for k, v in meta.items()}

    df = df.copy()
    if "answer" in df.columns:
        df["answer"] = df["answer"].apply(_normalize_answer)
    if "meta" in df.columns:
        df["meta"] = df["meta"].apply(_normalize_meta)
    return df


def load_split_df(
    split_file: Path,
    split_root: Path,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """加载单个 split 文件，应用采样，保存 sampled_input.parquet，返回规范化后的 DataFrame。

    采样结果持久化到 split_root/sampled_input.parquet，finalize 时直接读取，
    不再重新采样，避免行数不匹配问题。
    """
    df = pd.read_parquet(split_file)
    source = str(split_file)

    if config.get("sampling_enabled"):
        max_samples = config.get("max_samples", 100)
        if len(df) > max_samples:
            original_len = len(df)
            df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
            logger.info(f"[load_split] 采样 {max_samples}/{original_len} 条 from {split_file.name}")

    df = normalize_df(df)
    logger.info(f"[load_split] rows={len(df)} from {source}")

    # 持久化采样结果，供 finalize 使用
    split_root.mkdir(parents=True, exist_ok=True)
    sampled_path = split_root / "sampled_input.parquet"
    df.to_parquet(sampled_path, index=False)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# 决策树标签分配
# ──────────────────────────────────────────────────────────────────────────────


def _assign_one(
    bucket: str,
    answerable: Optional[bool],
    is_shortcut: Optional[bool],
    shortcut_api_error: bool = False,
    answerability_api_error: bool = False,
) -> Tuple[str, Optional[str]]:
    """单条样本的决策树规则 → (label, repair_type)。"""
    if bucket == _BUCKET_API_ERROR:
        # API/截断失败不进入 hard/unanswerable，避免服务端或长度故障污染训练集
        return _LABEL_API_ERROR, None

    if bucket == _BUCKET_ALL_PASSED:
        return _LABEL_EASY, "easy"

    if answerability_api_error:
        return _LABEL_API_ERROR, None

    if bucket == _BUCKET_ALL_FAILED:
        if answerable == True:  # noqa: E712
            return _LABEL_HARD, None
        # answerable False 或 None（解析失败也按 unanswerable 处理保守一些）
        return _LABEL_BAD, "unanswerable"

    # bucket == partial
    if answerable != True:  # noqa: E712
        return _LABEL_BAD, "unanswerable"
    if shortcut_api_error:
        return _LABEL_API_ERROR, None
    if is_shortcut == True:  # noqa: E712
        return _LABEL_SHORTCUT, "shortcut"
    return _LABEL_MEDIUM, None


def _has_explicit_meta_id(row: Any) -> bool:
    meta = row.get("meta")
    if not isinstance(meta, dict):
        return False
    sid = meta.get("id")
    if sid is None or isinstance(sid, bool):
        return False
    return bool(str(sid).strip())


def _derive_sample_ids(input_df: pd.DataFrame) -> List[str]:
    """从 input_df 的 meta.id 抽 sample_id（保留整型 0；缺失时回退 row_{idx}）。

    供 assign_labels 和 pass@k 关闭时的占位 passk_df 复用，保证两边 sample_id 完全一致。
    """
    ids: List[str] = []
    for idx, row in input_df.reset_index(drop=True).iterrows():
        ids.append(resolve_sample_id(row, idx))
    return ids


def _clients_fingerprint_meta(clients: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not isinstance(clients, dict):
        return {}
    out: Dict[str, str] = {}
    for role in ("simple", "strong", "judge", "repair"):
        cli = clients.get(role)
        if cli is not None:
            out[role] = str(getattr(cli, "model", None) or getattr(cli, "model_name", None) or "")
    return out


def _compute_iter_fingerprint(
    dataset: str,
    iter_n: int,
    input_df: pd.DataFrame,
    *,
    pass_k: int,
    shortcut_k: int,
    passk_enabled: bool,
    answerability_enabled: bool,
    shortcut_enabled: bool,
    repair_enabled: bool,
    open_f1_threshold: float,
    clients: Optional[Dict[str, Any]] = None,
) -> str:
    """计算单轮输入样本顺序 + 内容 + meta + 模型 + 配置指纹，防止重排/换模型/改 meta 误复用缓存。"""
    h = hashlib.sha256()
    header = {
        "schema_v": 3,
        "dataset": dataset,
        "iter": int(iter_n),
        "pass_k": int(pass_k),
        "shortcut_k": int(shortcut_k),
        "passk_enabled": bool(passk_enabled),
        "answerability_enabled": bool(answerability_enabled),
        "shortcut_enabled": bool(shortcut_enabled),
        "repair_enabled": bool(repair_enabled),
        "open_f1_threshold": float(open_f1_threshold),
        "models": _clients_fingerprint_meta(clients),
        "rows": int(len(input_df)),
    }
    h.update(json.dumps(header, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for idx, row in input_df.reset_index(drop=True).iterrows():
        raw_meta = row.get("meta")
        row_obj = {
            "sid": resolve_sample_id(row, idx),
            "story": str(row.get("story", "") or ""),
            "question": str(row.get("question", "") or ""),
            "answer": row.get("answer", {}),
            "meta": raw_meta if isinstance(raw_meta, dict) else {},
        }
        h.update(b"\n")
        h.update(json.dumps(row_obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
    return h.hexdigest()


def _is_iter_cache_compatible(out_dir: Path, expected_fingerprint: str, expected_rows: int) -> bool:
    """校验 eval_iterN 缓存的指纹及关键列（__row_idx 唯一性、覆盖范围与行数），不兼容则拒绝复用。"""
    meta_path = out_dir / _ITER_META_FILE
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("fingerprint") != expected_fingerprint or meta.get("rows") != expected_rows:
        return False

    # 额外检查已落盘 parquet 是否含唯一且合法范围的 __row_idx 及行数一致，阻断旧缓存错位
    for fname, must_equal_rows in (
        ("passk.parquet", True),
        ("answerability.parquet", False),
        ("shortcut.parquet", False),
    ):
        p = out_dir / fname
        if not p.exists():
            continue
        try:
            cached = pd.read_parquet(p)
        except Exception:
            return False
        if "__row_idx" not in cached.columns:
            return False
        if must_equal_rows and len(cached) != expected_rows:
            return False
        if not cached.empty:
            idxs = cached["__row_idx"].tolist()
            clean_idxs: List[int] = []
            for x in idxs:
                if isinstance(x, bool):
                    return False
                if isinstance(x, int):
                    iv = x
                elif hasattr(x, "item") and isinstance(x.item(), int) and not isinstance(x.item(), bool):
                    iv = int(x.item())
                else:
                    return False
                if iv < 0 or iv >= expected_rows:
                    return False
                clean_idxs.append(iv)
            if len(set(clean_idxs)) != len(clean_idxs):
                return False
            if must_equal_rows and set(clean_idxs) != set(range(expected_rows)):
                return False

    labels_path = out_dir / "labels.parquet"
    if labels_path.exists():
        try:
            lbl = pd.read_parquet(labels_path)
            if len(lbl) != expected_rows:
                return False
        except Exception:
            return False

    return True


def _validate_or_reset_iter_cache(
    out_dir: Path,
    expected_fingerprint: str,
    expected_rows: int,
    iter_n: int,
) -> None:
    """如目录中已有任何缓存文件但不兼容/指纹变化，则全部清理并重写 iter_meta.json。"""
    has_any_cache = any((out_dir / fname).exists() for fname in _ITER_CACHE_FILES) or (out_dir / _ITER_META_FILE).exists()
    if has_any_cache and not _is_iter_cache_compatible(out_dir, expected_fingerprint, expected_rows):
        logger.warning(
            f"[iter{iter_n}] 缓存指纹不匹配或存在无 __row_idx 的旧版不兼容缓存，清理重算: {out_dir}"
        )
        for fname in (*_ITER_CACHE_FILES, _ITER_META_FILE):
            p = out_dir / fname
            if p.exists():
                p.unlink()
    _write_json(
        {"fingerprint": expected_fingerprint, "rows": expected_rows, "iter": iter_n},
        out_dir / _ITER_META_FILE,
    )


def _compute_split_fingerprint(
    split_file: Path,
    max_iter: int,
    config: Dict[str, Any],
    clients: Optional[Dict[str, Any]] = None,
) -> str:
    """计算 split 级指纹（输入文件字节摘要 + 有效模型名 + 关键运行参数）。"""
    h = hashlib.sha256()
    if split_file.exists():
        h.update(split_file.read_bytes())
    cfg_payload = {
        "schema_v": 3,
        "max_iter": int(max_iter),
        "pass_k": int(config.get("pass_k", _PASS_K)),
        "shortcut_k": int(config.get("shortcut_k", _PASS_K)),
        "passk_enabled": bool(config.get("passk_enabled", _PASSK_ENABLED_DEFAULT)),
        "answerability_enabled": bool(config.get("answerability_enabled", _ANSWERABILITY_ENABLED_DEFAULT)),
        "shortcut_enabled": bool(config.get("shortcut_enabled", _SHORTCUT_ENABLED)),
        "repair_enabled": bool(config.get("repair_enabled", True)),
        "open_f1_threshold": float(config.get("open_f1_threshold", _OPEN_F1_THRESHOLD)),
        "sampling_enabled": bool(config.get("sampling_enabled", False)),
        "max_samples": int(config.get("max_samples", 100)),
        "models": _clients_fingerprint_meta(clients),
    }
    h.update(json.dumps(cfg_payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def assign_labels(
    input_df: pd.DataFrame,
    passk_df: pd.DataFrame,
    ans_df: pd.DataFrame,
    shortcut_df: pd.DataFrame,
    iter_n: int,
    answerability_enabled: bool = True,
    shortcut_enabled: bool = True,
) -> pd.DataFrame:
    """合并三阶段输出 → labels DataFrame。

    通过 sample_id left join，保证：
      - 每条 input_df 对应一行 labels（行序与 input_df 一致）
      - 缺失的字段（all_passed 没跑 answerability 等）→ NaN/None

    Returns:
        DataFrame 列：sample_id, pass_at_k, bucket, answerable, answerability_label,
                     answerability_reason, no_story_pass, no_question_pass,
                     no_options_pass, is_shortcut, label, repair_type, iter
    """
    # 从 input_df 抽 sample_id 顺序作为基准，同时保留稳定位置键 __row_idx 防止重复/缺失 ID 错位。
    reset_input = input_df.reset_index(drop=True)
    base = pd.DataFrame({
        "sample_id": _derive_sample_ids(reset_input),
        "__row_idx": list(range(len(reset_input))),
    })
    has_dup_ids = bool(base["sample_id"].duplicated().any())
    has_synthetic_ids = any(not _has_explicit_meta_id(row) for _, row in reset_input.iterrows())

    # passk: sample_id, prompt_type, correct_letters, pass_at_k, bucket
    if not passk_df.empty:
        if "__row_idx" in passk_df.columns:
            base = base.merge(
                passk_df[["__row_idx", "pass_at_k", "bucket"]],
                on="__row_idx", how="left",
            )
        elif has_dup_ids and len(passk_df) == len(base):
            passk_indexed = passk_df.copy()
            passk_indexed["__row_idx"] = list(range(len(passk_indexed)))
            base = base.merge(
                passk_indexed[["__row_idx", "pass_at_k", "bucket"]],
                on="__row_idx", how="left",
            )
        else:
            base = base.merge(
                passk_df[["sample_id", "pass_at_k", "bucket"]],
                on="sample_id", how="left",
            )
    else:
        base["pass_at_k"] = pd.NA
        base["bucket"] = pd.NA

    # answerability: sample_id, label, reason, answerable[, answerability_api_error]
    if not ans_df.empty:
        ans_renamed = ans_df.rename(columns={
            "label": "answerability_label",
            "reason": "answerability_reason",
        })
        ans_cols = ["answerability_label", "answerability_reason", "answerable"]
        if "answerability_api_error" in ans_renamed.columns:
            ans_cols.append("answerability_api_error")
        if "__row_idx" in ans_renamed.columns:
            base = base.merge(
                ans_renamed[["__row_idx", *ans_cols]],
                on="__row_idx", how="left",
            )
        elif not has_dup_ids and not has_synthetic_ids:
            base = base.merge(
                ans_renamed[["sample_id", *ans_cols]],
                on="sample_id", how="left",
            )
        elif len(ans_renamed) == len(base):
            ans_indexed = ans_renamed.copy()
            ans_indexed["__row_idx"] = list(range(len(ans_indexed)))
            base = base.merge(
                ans_indexed[["__row_idx", *ans_cols]],
                on="__row_idx", how="left",
            )
        else:
            raise ValueError(
                "[assign_labels] ans_df 缺少 __row_idx 且 input_df 存在重复或缺失 meta.id，无法安全对齐子集"
            )
        if "answerability_api_error" not in base.columns:
            base["answerability_api_error"] = False
    else:
        base["answerability_label"] = None
        base["answerability_reason"] = None
        base["answerable"] = None
        base["answerability_api_error"] = False

    # shortcut: sample_id, no_story_pass, no_question_pass, no_options_pass, is_shortcut[, shortcut_api_error]
    if not shortcut_df.empty:
        sc_cols = ["no_story_pass", "no_question_pass", "no_options_pass", "is_shortcut"]
        if "shortcut_api_error" in shortcut_df.columns:
            sc_cols.append("shortcut_api_error")
        if "__row_idx" in shortcut_df.columns:
            base = base.merge(
                shortcut_df[["__row_idx", *sc_cols]],
                on="__row_idx", how="left",
            )
        elif not has_dup_ids and not has_synthetic_ids:
            base = base.merge(
                shortcut_df[["sample_id", *sc_cols]],
                on="sample_id", how="left",
            )
        elif len(shortcut_df) == len(base):
            sc_indexed = shortcut_df.copy()
            sc_indexed["__row_idx"] = list(range(len(sc_indexed)))
            base = base.merge(
                sc_indexed[["__row_idx", *sc_cols]],
                on="__row_idx", how="left",
            )
        else:
            raise ValueError(
                "[assign_labels] shortcut_df 缺少 __row_idx 且 input_df 存在重复或缺失 meta.id，无法安全对齐子集"
            )
        if "shortcut_api_error" not in base.columns:
            base["shortcut_api_error"] = False
    else:
        base["no_story_pass"] = pd.NA
        base["no_question_pass"] = pd.NA
        base["no_options_pass"] = pd.NA
        base["is_shortcut"] = None
        base["shortcut_api_error"] = False

    # 清理临时索引列，保持对外 labels.parquet 列契约不变
    base = base.drop(columns=["__row_idx"])

    # 决策树打标
    labels: List[str] = []
    repair_types: List[Optional[str]] = []
    for _, row in base.iterrows():
        bucket = row.get("bucket")
        answerable = row.get("answerable")
        is_sc = row.get("is_shortcut")
        sc_api_err_raw = row.get("shortcut_api_error")
        ans_api_err_raw = row.get("answerability_api_error")

        # pandas NA / numpy array → Python scalar
        # 使用 == 而不是 is 来避免 numpy array 的布尔判断问题
        ans_clean: Optional[bool]
        ans_api_err = False
        if not answerability_enabled:
            ans_clean = True  # 优雅降级：可回答性关闭 → 假设可回答
        else:
            try:
                ans_api_err = bool(pd.notna(ans_api_err_raw) and ans_api_err_raw == True)  # noqa: E712
            except (ValueError, TypeError):
                ans_api_err = False
            try:
                if pd.notna(answerable) and answerable == True:  # noqa: E712
                    ans_clean = True
                elif pd.notna(answerable) and answerable == False:  # noqa: E712
                    ans_clean = False
                else:
                    ans_clean = None
            except (ValueError, TypeError):
                # 如果是 array 或其他无法比较的类型，标记为 None
                ans_clean = None

        sc_clean: Optional[bool]
        sc_api_err = False
        if not shortcut_enabled:
            sc_clean = False  # 优雅降级：shortcut 关闭 → 假设非 shortcut
        else:
            try:
                sc_api_err = bool(pd.notna(sc_api_err_raw) and sc_api_err_raw == True)  # noqa: E712
            except (ValueError, TypeError):
                sc_api_err = False
            try:
                if pd.notna(is_sc) and is_sc == True:  # noqa: E712
                    sc_clean = True
                elif pd.notna(is_sc) and is_sc == False:  # noqa: E712
                    sc_clean = False
                else:
                    sc_clean = None
            except (ValueError, TypeError):
                sc_clean = None

        if not isinstance(bucket, str):
            # passk 缺失 → 标 bad（防御性，正常不该走到）
            labels.append(_LABEL_BAD)
            repair_types.append("unanswerable")
            continue
        lbl, rt = _assign_one(
            bucket,
            ans_clean,
            sc_clean,
            shortcut_api_error=sc_api_err,
            answerability_api_error=ans_api_err,
        )
        labels.append(lbl)
        repair_types.append(rt)

    base["label"] = labels
    base["repair_type"] = repair_types
    base["iter"] = iter_n
    return base


# ──────────────────────────────────────────────────────────────────────────────
# Summary 汇总
# ──────────────────────────────────────────────────────────────────────────────


def build_summary(labels_df: pd.DataFrame, iter_n: int) -> Dict[str, Any]:
    """统计标签分布。"""
    n = len(labels_df)
    counts: Dict[str, int] = {}
    if n > 0:
        vc = labels_df["label"].value_counts(dropna=False).to_dict()
        for k, v in vc.items():
            counts[str(k)] = int(v)
    pct = {k: round(v / n, 4) for k, v in counts.items()} if n > 0 else {}
    repair_count = 0
    if n > 0 and "repair_type" in labels_df.columns:
        repair_count = int(labels_df["repair_type"].notna().sum())
    return {
        "iter": iter_n,
        "total": n,
        "label_counts": counts,
        "label_pct": pct,
        "repair_count": repair_count,
        "bad_reason_counts": count_bad_reasons(labels_df),
    }


def count_bad_reasons(labels_df: pd.DataFrame) -> Dict[str, int]:
    """统计 label==bad 样本的 answerability 细分原因分布。

    answerability_label ∈ {label_error, ambiguous, contradictory_premise, missing_info}；
    为空（解析失败 / 防御性 bad）归入 "unknown"。
    """
    counts: Dict[str, int] = {}
    if "label" not in labels_df.columns or "answerability_label" not in labels_df.columns:
        return counts
    bad_mask = labels_df["label"] == _LABEL_BAD
    for val in labels_df.loc[bad_mask, "answerability_label"]:
        key = val if isinstance(val, str) and val else "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _write_json(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# 单轮编排
# ──────────────────────────────────────────────────────────────────────────────


def _build_clients() -> Dict[str, Any]:
    """一次性构造所有 client（避免每轮重复连接）。"""
    answer = load_answer_models()
    return {
        "simple": answer["simple"],
        "strong": answer["strong"],
        "judge": load_judge_client("strong"),  # shortcut 的 no_options 维度判 open QA
        "repair": load_judge_client("strong"),  # repair 用 StructureClient
    }


def run_single_iteration(
    dataset: str,
    iter_n: int,
    input_df: pd.DataFrame,
    out_dir: Path,
    clients: Dict[str, Any],
    repair_enabled: bool = True,
    pass_k: int = _PASS_K,
    shortcut_k: int = _PASS_K,
    passk_enabled: bool = True,
    answerability_enabled: bool = True,
    shortcut_enabled: bool = True,
    open_f1_threshold: float = _OPEN_F1_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """一轮决策树评估 + 可选修复。

    Args:
        repair_enabled: False 时跳过 Phase E（用于最后一轮修复产出的纯评估）
        pass_k: Phase B pass@k 的 trial 次数
        shortcut_k: Phase D shortcut 探测每维的 trial 次数
        passk_enabled: False 时跳过难度分桶，所有样本按 partial 走后续阶段（失去 easy/hard）
        answerability_enabled: False 时跳过可回答性判断，优雅降级假设全部可回答
        shortcut_enabled: False 时跳过 shortcut 检测，优雅降级假设全部非 shortcut

    Returns:
        (labels_df, keep_df, repaired_df)
        - labels_df：本轮所有样本的标签
        - keep_df：label∈{hard,medium} 的原始样本
        - repaired_df：修复成功的样本（repair_enabled=False 时为空）
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_df.empty:
        logger.warning(f"[iter{iter_n}] input_df 为空，跳过该轮")
        empty = pd.DataFrame()
        return empty, empty, empty

    input_df = input_df.reset_index(drop=True)
    iter_fp = _compute_iter_fingerprint(
        dataset,
        iter_n,
        input_df,
        pass_k=pass_k,
        shortcut_k=shortcut_k,
        passk_enabled=passk_enabled,
        answerability_enabled=answerability_enabled,
        shortcut_enabled=shortcut_enabled,
        repair_enabled=repair_enabled,
        open_f1_threshold=open_f1_threshold,
        clients=clients,
    )
    _validate_or_reset_iter_cache(out_dir, iter_fp, len(input_df), iter_n)

    # ── Phase B：pass@k 全量 ────────────────────────────────────────────────
    passk_path = out_dir / "passk.parquet"
    if passk_enabled:
        if passk_path.exists():
            passk_df = pd.read_parquet(passk_path)
            logger.info(f"[iter{iter_n}] ⏭️  Phase B: 读取已有结果 ({len(passk_df)} rows)")
        else:
            logger.info(f"[iter{iter_n}] 📊 Phase B: pass@k 评估 (k={pass_k})")
            passk_df = run_passk_on_df(input_df, dataset, k=pass_k, simple_client=clients["simple"], open_f1_threshold=open_f1_threshold)
            passk_df["__row_idx"] = list(range(len(passk_df)))
            write_passk_parquet(passk_df, passk_path)
    else:
        # pass@k 关闭：不做难度分桶，所有样本按 partial（难度未知）走后续阶段
        logger.info(f"[iter{iter_n}] ⏭️  pass@k 已禁用，所有样本按 partial（难度未知）走后续判断")
        passk_df = pd.DataFrame({
            "sample_id": _derive_sample_ids(input_df),
            "__row_idx": list(range(len(input_df))),
            "pass_at_k": pd.NA,
            "bucket": _BUCKET_PARTIAL,
        })
    row_id_by_idx = {int(r_idx): sid for r_idx, sid in zip(passk_df["__row_idx"], passk_df["sample_id"])}

    # ── Phase C：answerability（仅 partial + all_failed；跳过 api_error）────
    ans_path = out_dir / "answerability.parquet"
    if answerability_enabled:
        if ans_path.exists():
            ans_df = pd.read_parquet(ans_path)
            logger.info(f"[iter{iter_n}] ⏭️  Phase C: 读取已有结果 ({len(ans_df)} rows)")
        else:
            logger.info(f"[iter{iter_n}] 🔍 Phase C: answerability 判断")
            if _SKIP_ANSWERABILITY_ON_ALL_PASSED:
                ans_target_mask = passk_df["bucket"].isin([_BUCKET_PARTIAL, _BUCKET_ALL_FAILED])
            else:
                ans_target_mask = passk_df["bucket"] != _BUCKET_API_ERROR
            ans_target_idx = [int(x) for x in passk_df.loc[ans_target_mask, "__row_idx"].tolist()]
            if len(ans_target_idx) > 0:
                ans_subset = input_df.iloc[ans_target_idx].reset_index(drop=True)
                ans_df = run_answerability_on_df(ans_subset, dataset, strong_client=clients["strong"])
                # 绑定原始行位置 __row_idx 与权威 sample_id，防止缺失/重复 ID 导致子集行错位
                ans_df["__row_idx"] = ans_target_idx
                ans_df["sample_id"] = [row_id_by_idx[i] for i in ans_target_idx]
            else:
                ans_df = pd.DataFrame(columns=["sample_id", "label", "reason", "answerable", "__row_idx"])
                logger.info(f"[iter{iter_n}] ⏭️  跳过 answerability (无 partial/all_failed)")
            write_answerability_parquet(ans_df, ans_path)
    else:
        # 可回答性关闭：优雅降级，assign_labels 与 Phase D 目标选取里假设全部可回答
        logger.info(f"[iter{iter_n}] ⏭️  answerability 已禁用，优雅降级：假设全部可回答")
        ans_df = pd.DataFrame(columns=["sample_id", "label", "reason", "answerable", "__row_idx"])

    # ── Phase D：shortcut 三探测（仅 partial + answerable）────────────────────
    shortcut_empty_cols = [
        "sample_id", "no_story_pass", "no_question_pass", "no_options_pass",
        "is_shortcut", "shortcut_api_error", "__row_idx",
    ]
    shortcut_path = out_dir / "shortcut.parquet"
    if shortcut_enabled:
        if shortcut_path.exists():
            shortcut_df = pd.read_parquet(shortcut_path)
            logger.info(f"[iter{iter_n}] ⏭️  Phase D: 读取已有结果 ({len(shortcut_df)} rows)")
        else:
            logger.info(f"[iter{iter_n}] 🎯 Phase D: shortcut 检测")
            partial_idx = {
                int(x) for x in passk_df.loc[passk_df["bucket"] == _BUCKET_PARTIAL, "__row_idx"].tolist()
            }
            if answerability_enabled:
                if not ans_df.empty:
                    if "__row_idx" not in ans_df.columns:
                        raise ValueError("[Phase D] answerability.parquet 缺少 __row_idx 列")
                    answerable_idx = {
                        int(x) for x in ans_df.loc[ans_df["answerable"] == True, "__row_idx"].tolist()  # noqa: E712
                    }
                    sc_target_idx = sorted(partial_idx & answerable_idx)
                else:
                    sc_target_idx = []
            else:
                sc_target_idx = sorted(partial_idx)  # 优雅降级：可回答性关闭 → 全部视为可回答
            if len(sc_target_idx) > 0:
                sc_subset = input_df.iloc[sc_target_idx].reset_index(drop=True)
                shortcut_df = run_shortcut_on_df(
                    sc_subset,
                    dataset,
                    k=shortcut_k,
                    threshold=_SHORTCUT_THRESHOLD,
                    simple_client=clients["simple"],
                    judge_client=clients["judge"],
                    dimensions=_SHORTCUT_DIMENSIONS,
                    open_f1_threshold=open_f1_threshold,
                )
                shortcut_df["__row_idx"] = sc_target_idx
                shortcut_df["sample_id"] = [row_id_by_idx[i] for i in sc_target_idx]
            else:
                shortcut_df = pd.DataFrame(columns=shortcut_empty_cols)
                logger.info(f"[iter{iter_n}] ⏭️  跳过 shortcut (无 partial+answerable)")
            write_shortcut_parquet(shortcut_df, shortcut_path)
    else:
        # shortcut 关闭：优雅降级，assign_labels 里假设全部非 shortcut
        logger.info(f"[iter{iter_n}] ⏭️  shortcut 已禁用，优雅降级：假设全部非 shortcut")
        shortcut_df = pd.DataFrame(columns=shortcut_empty_cols)

    # ── 决策树打标 ──────────────────────────────────────────────────────────
    labels_path = out_dir / "labels.parquet"
    if labels_path.exists():
        labels_df = pd.read_parquet(labels_path)
        logger.info(f"[iter{iter_n}] ⏭️  决策树打标: 读取已有结果 ({len(labels_df)} rows)")
    else:
        logger.info(f"[iter{iter_n}] 🏷️  决策树打标")
        labels_df = assign_labels(
            input_df, passk_df, ans_df, shortcut_df, iter_n,
            answerability_enabled=answerability_enabled,
            shortcut_enabled=shortcut_enabled,
        )
        labels_df.to_parquet(labels_path, index=False)

    if len(labels_df) != len(input_df):
        logger.error(
            f"[iter{iter_n}] labels_df 行数 ({len(labels_df)}) != input_df 行数 ({len(input_df)})"
        )
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # ── keep_df：hard + medium 的原始样本 ────────────────────────────────────
    keep_mask = labels_df["label"].isin(_KEEP_LABELS)
    keep_df = input_df.iloc[keep_mask.values].copy() if keep_mask.any() else pd.DataFrame(columns=input_df.columns)
    logger.info(f"[iter{iter_n}] ✅ 保留样本: {len(keep_df)} 条 (hard + medium)")

    # ── Phase E：repair ──────────────────────────────────────────────────────
    repaired_path = out_dir / "repaired.parquet"
    if repair_enabled:
        if repaired_path.exists():
            repaired_df = pd.read_parquet(repaired_path)
            repaired_df = normalize_df(repaired_df) if not repaired_df.empty else repaired_df
            logger.info(f"[iter{iter_n}] ⏭️  Phase E: 读取已有结果 ({len(repaired_df)} rows)")
        else:
            logger.info(f"[iter{iter_n}] 🔧 Phase E: 修复样本")
            repaired_df = repair_samples(
                input_df,
                labels_df,
                dataset,
                iter_n,
                repair_client=clients["repair"],
                enabled_types=_REPAIR_ENABLED_TYPES,
            )
            repaired_df = normalize_df(repaired_df) if not repaired_df.empty else repaired_df
            write_repaired_parquet(repaired_df, repaired_path)
    else:
        repaired_df = pd.DataFrame()
        logger.info(f"[iter{iter_n}] ⏭️  跳过 Phase E（纯评估轮）")

    # ── Summary ────────────────────────────────────────────────────────────
    summary = build_summary(labels_df, iter_n)
    summary["repair_ok"] = int(len(repaired_df))
    summary["keep_pool_count"] = int(len(keep_df))
    _write_json(summary, out_dir / "summary.json")
    logger.info(
        f"[iter{iter_n}] 📈 汇总: total={summary['total']} "
        f"labels={summary['label_counts']} repair_ok={summary['repair_ok']} keep={summary['keep_pool_count']}"
    )

    return labels_df, keep_df, repaired_df


# ──────────────────────────────────────────────────────────────────────────────
# 迭代循环
# ──────────────────────────────────────────────────────────────────────────────


def _mark_unfixable(out_dir: Path, labels_df: pd.DataFrame, iter_n: int) -> pd.DataFrame:
    """最后一轮仍需修复的样本 → label=unfixable，重写 labels.parquet + summary.json。"""
    unfixable_mask = labels_df["repair_type"].notna() & labels_df["label"].isin(
        [_LABEL_EASY, _LABEL_SHORTCUT, _LABEL_BAD]
    )
    if not unfixable_mask.any():
        return labels_df
    labels_df = labels_df.copy()
    labels_df.loc[unfixable_mask, "label"] = _LABEL_UNFIXABLE
    labels_df.to_parquet(out_dir / "labels.parquet", index=False)
    summary = build_summary(labels_df, iter_n)
    _write_json(summary, out_dir / "summary.json")
    logger.info(f"[iter{iter_n}] 最后一轮仍未修复 → 标 unfixable: {int(unfixable_mask.sum())}")
    return labels_df


def run_filter_loop(
    dataset: str,
    split_file: Path,
    max_iter: int,
    config: Dict[str, Any],
    clients: Dict[str, Any],
) -> Dict[str, Any]:
    """对单个 split 文件运行完整的迭代评估+修复循环。

    输出目录：{output_root}/_intermediate/{dataset}/split_{split_stem}/eval_iter{N}/

    Returns:
        汇总 dict {split, iters_run, label_counts_by_iter, total_keep}
    """
    if max_iter < 1:
        raise ValueError(f"max_iter 必须 >= 1，得到 {max_iter}")

    pass_k = int(config.get("pass_k", _PASS_K))
    shortcut_k = int(config.get("shortcut_k", _PASS_K))
    passk_enabled = bool(config.get("passk_enabled", _PASSK_ENABLED_DEFAULT))
    answerability_enabled = bool(config.get("answerability_enabled", _ANSWERABILITY_ENABLED_DEFAULT))
    shortcut_enabled = bool(config.get("shortcut_enabled", _SHORTCUT_ENABLED))
    repair_enabled = bool(config.get("repair_enabled", True))
    open_f1_threshold = float(config.get("open_f1_threshold", _OPEN_F1_THRESHOLD))

    split_stem = split_file.stem
    split_root = _split_dir(config["output_root"], dataset, split_stem)

    logger.info(f"\n{'='*60}")
    logger.info(f"📂 [{dataset}] split={split_stem}")
    logger.info(f"{'='*60}")

    # 加载并采样，结果持久化到 sampled_input.parquet
    input_df = load_split_df(split_file, split_root, config)
    if input_df.empty:
        logger.warning(f"[{split_stem}] 输入为空，跳过")
        return {"split": split_stem, "iters_run": 0, "max_iter": max_iter,
                "label_counts_by_iter": [], "total_keep_pool": 0}

    iters_run = 0
    label_counts_by_iter: List[Dict[str, Any]] = []
    total_keep = 0
    last_labels_df: Optional[pd.DataFrame] = None
    last_out_dir: Optional[Path] = None
    current_input_df: Optional[pd.DataFrame] = input_df

    for iter_n in range(1, max_iter + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"🔄 [{dataset}/{split_stem}] iter={iter_n}/{max_iter}")
        logger.info(f"{'='*60}")

        out_dir = _iter_dir(split_root, iter_n)
        summary_path = out_dir / "summary.json"

        # iter 级断点：仅当 summary.json 存在且 iter_meta 指纹与当前输入/配置一致时跳过
        if current_input_df is not None and not current_input_df.empty and summary_path.exists():
            expected_fp = _compute_iter_fingerprint(
                dataset,
                iter_n,
                current_input_df,
                pass_k=pass_k,
                shortcut_k=shortcut_k,
                passk_enabled=passk_enabled,
                answerability_enabled=answerability_enabled,
                shortcut_enabled=shortcut_enabled,
                repair_enabled=repair_enabled,
                open_f1_threshold=open_f1_threshold,
                clients=clients,
            )
            if _is_iter_cache_compatible(out_dir, expected_fp, len(current_input_df)):
                with open(summary_path, encoding="utf-8") as _f:
                    cached_summary = json.load(_f)
                iters_run += 1
                label_counts_by_iter.append({
                    "iter": iter_n,
                    "total": cached_summary.get("total", 0),
                    "label_counts": cached_summary.get("label_counts", {}),
                    "bad_reason_counts": cached_summary.get("bad_reason_counts", {}),
                })
                total_keep += int(cached_summary.get("keep_pool_count", 0))
                labels_path = out_dir / "labels.parquet"
                last_labels_df = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame()
                last_out_dir = out_dir
                repaired_path = out_dir / "repaired.parquet"
                if repaired_path.exists():
                    _rep = normalize_df(pd.read_parquet(repaired_path))
                    current_input_df = _rep if not _rep.empty else None
                else:
                    current_input_df = None
                if current_input_df is None:
                    logger.info(f"⏭️  [loop] iter={iter_n} 已完成（无修复产出），提前终止")
                    break
                logger.info(f"⏭️  [loop] iter={iter_n} 已完成，跳过，传递 {len(current_input_df)} 条修复样本")
                continue

        if current_input_df is None or current_input_df.empty:
            logger.info(f"⚠️  [loop] iter={iter_n} 无输入，提前终止")
            break

        # repair_enabled=False（全局关闭修复）时：iter1 不产出 repaired_df → 下方
        # break 逻辑自然终止于单轮纯评估；额外纯评估轮因 current_input_df 为 None 跳过。
        labels_df, keep_df, repaired_df = run_single_iteration(
            dataset, iter_n, current_input_df, out_dir, clients,
            repair_enabled=repair_enabled, pass_k=pass_k, shortcut_k=shortcut_k,
            passk_enabled=passk_enabled, answerability_enabled=answerability_enabled,
            shortcut_enabled=shortcut_enabled, open_f1_threshold=open_f1_threshold,
        )
        iters_run += 1
        label_counts_by_iter.append({
            "iter": iter_n,
            "total": int(len(labels_df)),
            "label_counts": labels_df["label"].value_counts(dropna=False).to_dict() if len(labels_df) else {},
            "bad_reason_counts": count_bad_reasons(labels_df) if len(labels_df) else {},
        })
        total_keep += int(len(keep_df))
        last_labels_df = labels_df
        last_out_dir = out_dir

        if repaired_df.empty:
            logger.info(f"✅ [loop] iter={iter_n} 无修复产出，提前终止")
            current_input_df = None
            break

        current_input_df = repaired_df
        logger.info(f"[iter{iter_n}] ➡️  传递 {len(repaired_df)} 条修复样本到下一轮")

    # 最后一轮仍需修复的 → unfixable（仅在开启修复时；关闭修复走单轮纯评估，不标 unfixable）
    if repair_enabled and last_labels_df is not None and last_out_dir is not None and iters_run >= max_iter:
        last_labels_df = _mark_unfixable(last_out_dir, last_labels_df, iters_run)

    # 对最后一轮修复产出做额外纯评估（不修复）
    if current_input_df is not None and not current_input_df.empty:
        extra_iter = iters_run + 1
        logger.info(f"\n{'='*60}")
        logger.info(f"🔍 [{dataset}/{split_stem}] 额外纯评估轮 iter={extra_iter}（最后一轮修复产出）")
        logger.info(f"{'='*60}")
        out_dir = _iter_dir(split_root, extra_iter)
        labels_df, keep_df, _ = run_single_iteration(
            dataset, extra_iter, current_input_df, out_dir, clients,
            repair_enabled=False, pass_k=pass_k, shortcut_k=shortcut_k,
            passk_enabled=passk_enabled, answerability_enabled=answerability_enabled,
            shortcut_enabled=shortcut_enabled, open_f1_threshold=open_f1_threshold,
        )
        iters_run += 1
        label_counts_by_iter.append({
            "iter": extra_iter,
            "total": int(len(labels_df)),
            "label_counts": labels_df["label"].value_counts(dropna=False).to_dict() if len(labels_df) else {},
            "bad_reason_counts": count_bad_reasons(labels_df) if len(labels_df) else {},
        })
        total_keep += int(len(keep_df))

    # 清理本次未运行到的尾部陈旧 eval_iter* 目录（防止上一次更长迭代的残留被 finalize 静默混入）
    for stale_iter_dir in split_root.glob("eval_iter*"):
        if not stale_iter_dir.is_dir():
            continue
        suffix = stale_iter_dir.name.replace("eval_iter", "")
        if suffix.isdigit() and int(suffix) > iters_run:
            shutil.rmtree(stale_iter_dir, ignore_errors=True)
            logger.info(f"[{dataset}/{split_stem}] 清理过期轮次目录: {stale_iter_dir.name}")

    summary = {
        "split": split_stem,
        "split_fingerprint": _compute_split_fingerprint(split_file, max_iter, config, clients=clients),
        "iters_run": iters_run,
        "max_iter": max_iter,
        "label_counts_by_iter": label_counts_by_iter,
        "total_keep_pool": total_keep,
    }
    _write_json(summary, split_root / "filter_summary.json")
    logger.info(f"🎉 [{dataset}/{split_stem}] 完成! iters_run={iters_run} total_keep={total_keep}")
    return summary


def run_filter_loop_all_splits(
    dataset: str,
    max_iter: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """遍历数据集所有 split 文件，逐个运行 run_filter_loop。

    Returns:
        汇总 dict {dataset, splits_run, failed_splits, total_splits, total_keep_pool, split_summaries}
    """
    dataset_dir = Path(config["input_root"]) / dataset
    split_files = sorted(dataset_dir.glob("*.parquet")) if dataset_dir.exists() else []
    if not split_files:
        raise FileNotFoundError(f"未找到 parquet 文件: {dataset_dir}")

    clients = _build_clients()
    splits_run = 0
    failed_splits = 0
    failed_split_names: List[str] = []
    total_keep = 0
    split_summaries: List[Dict[str, Any]] = []

    for split_file in split_files:
        split_root = _split_dir(config["output_root"], dataset, split_file.stem)
        split_summary_path = split_root / "filter_summary.json"
        expected_split_fp = _compute_split_fingerprint(split_file, max_iter, config, clients=clients)
        # split 级断点：仅当输入与配置指纹一致时跳过
        if split_summary_path.exists():
            try:
                with open(split_summary_path, encoding="utf-8") as _f:
                    cached_split = json.load(_f)
                if cached_split.get("split_fingerprint") == expected_split_fp:
                    splits_run += 1
                    total_keep += cached_split.get("total_keep_pool", 0)
                    split_summaries.append(cached_split)
                    logger.info(f"⏭️  [{split_file.stem}] 已完成且指纹一致，跳过")
                    continue
                logger.warning(f"[{split_file.stem}] split 缓存指纹变化或为旧格式，重新运行")
            except Exception:
                pass  # 读取失败则重新跑该 split
        try:
            split_summary = run_filter_loop(dataset, split_file, max_iter, config, clients)
            splits_run += 1
            total_keep += split_summary.get("total_keep_pool", 0)
            split_summaries.append(split_summary)
        except Exception as e:
            import traceback
            failed_splits += 1
            failed_split_names.append(split_file.stem)
            logger.error(f"[{dataset}/{split_file.stem}] 处理失败: {e}")
            logger.error(traceback.format_exc())

    summary = {
        "dataset": dataset,
        "splits_run": splits_run,
        "failed_splits": failed_splits,
        "failed_split_names": failed_split_names,
        "total_splits": len(split_files),
        "total_keep_pool": total_keep,
        "split_summaries": split_summaries,
    }
    overall_path = Path(config["output_root"]) / "_intermediate" / dataset / "filter_summary.json"
    _write_json(summary, overall_path)
    logger.info(f"\n{'='*60}")
    logger.info(
        f"🎉 [{dataset}] 全部完成! splits={splits_run}/{len(split_files)} "
        f"failed={failed_splits} total_keep={total_keep}"
    )
    logger.info(f"{'='*60}\n")
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Finalize：合并所有轮 hard+medium → train_set.parquet
# ──────────────────────────────────────────────────────────────────────────────


def run_finalize(dataset: str, config: Dict[str, Any]) -> Path:
    """跨所有 split、所有轮次收集 hard+medium 样本 → datasets/<dataset>_filtered.parquet。

    每个 split 的每一轮：
    - iter=1 的原始数据从 split_root/sampled_input.parquet 读取
    - iter>1 的原始数据从 split_root/eval_iter{N-1}/repaired.parquet 读取
    同一 sample_id 跨轮出现时保留最后一次（最新修复版本）。
    """
    ds_root = Path(config["output_root"]) / "_intermediate" / dataset
    if not ds_root.exists():
        raise FileNotFoundError(f"未找到评估输出目录: {ds_root}")

    # 若本轮已写出数据集级 filter_summary.json，仅汇总当前有效 split（忽略已被移出输入目录的旧 split_* 残留）。
    overall_summary_path = ds_root / "filter_summary.json"
    allowed_split_names: Optional[set] = None
    if overall_summary_path.exists():
        try:
            overall = json.loads(overall_summary_path.read_text(encoding="utf-8"))
            if isinstance(overall.get("split_summaries"), list):
                allowed_split_names = {
                    f"split_{entry['split']}"
                    for entry in overall["split_summaries"]
                    if isinstance(entry, dict) and entry.get("split")
                }
        except Exception:
            allowed_split_names = None

    split_dirs = sorted([
        p for p in ds_root.glob("split_*")
        if p.is_dir() and (allowed_split_names is None or p.name in allowed_split_names)
    ])
    if not split_dirs:
        raise FileNotFoundError(f"{ds_root} 下未找到有效的 split_* 目录")

    keep_frames: List[pd.DataFrame] = []

    for split_root in split_dirs:
        max_valid_iter: Optional[int] = None
        split_sum_path = split_root / "filter_summary.json"
        if split_sum_path.exists():
            try:
                ss = json.loads(split_sum_path.read_text(encoding="utf-8"))
                if isinstance(ss.get("iters_run"), int):
                    max_valid_iter = int(ss["iters_run"])
            except Exception:
                max_valid_iter = None

        iter_dirs = sorted(
            [p for p in split_root.glob("eval_iter*") if p.is_dir()],
            key=lambda p: int(p.name.replace("eval_iter", "") or 0),
        )
        for iter_dir in iter_dirs:
            suffix = iter_dir.name.replace("eval_iter", "")
            if not suffix.isdigit():
                continue
            iter_n = int(suffix)
            if max_valid_iter is not None and (iter_n < 1 or iter_n > max_valid_iter):
                continue
            labels_path = iter_dir / "labels.parquet"
            if not labels_path.exists():
                continue
            labels_df = pd.read_parquet(labels_path)
            if labels_df.empty:
                continue

            # 加载对应的原始输入（不重新采样）
            if iter_n == 1:
                input_path = split_root / "sampled_input.parquet"
            else:
                input_path = split_root / f"eval_iter{iter_n - 1}" / "repaired.parquet"

            if not input_path.exists():
                logger.warning(f"[finalize] 找不到输入文件，跳过: {input_path}")
                continue

            input_df = pd.read_parquet(input_path)
            input_df = normalize_df(input_df)  # 规范化数据
            if len(input_df) != len(labels_df):
                logger.warning(
                    f"[finalize] {iter_dir.name} input/labels 行数不一致，跳过: "
                    f"input={len(input_df)} labels={len(labels_df)}"
                )
                continue

            labels_df = labels_df.reset_index(drop=True)
            input_df = input_df.reset_index(drop=True)
            keep_mask = labels_df["label"].isin(_KEEP_LABELS)
            if not keep_mask.any():
                continue

            keep_rows = input_df.loc[keep_mask.values].copy()
            keep_rows["__sample_id"] = labels_df.loc[keep_mask, "sample_id"].values
            keep_rows["__split"] = split_root.name
            keep_rows["__iter"] = iter_n
            keep_rows["__content_hash"] = [
                hashlib.sha1(
                    json.dumps(
                        {
                            "story": row.get("story", ""),
                            "question": row.get("question", ""),
                            "answer": row.get("answer", {}),
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                        default=str,
                    ).encode("utf-8")
                ).hexdigest()
                for _, row in keep_rows.iterrows()
            ]
            keep_frames.append(keep_rows)

    # 最终数据集保存到显眼的 datasets/ 目录
    datasets_root = Path(config["output_root"]) / "datasets"
    datasets_root.mkdir(parents=True, exist_ok=True)
    out_path = datasets_root / f"{dataset}_filtered.parquet"

    if not keep_frames:
        pd.DataFrame().to_parquet(out_path, index=False)
        logger.warning(f"[finalize] {dataset} 无 hard/medium 样本，写空 parquet → {out_path}")
        return out_path

    merged = pd.concat(keep_frames, ignore_index=True)
    # 按 (split, sample_id, content_hash) 去重，既过滤精确重复又避免碰撞 ID 误删不同样本
    merged = merged.drop_duplicates(subset=["__split", "__sample_id", "__content_hash"], keep="last")
    merged = merged.drop(
        columns=["__sample_id", "__iter", "__split", "__content_hash"], errors="ignore"
    ).reset_index(drop=True)
    merged.to_parquet(out_path, index=False)
    logger.info(f"[finalize] {dataset} → {out_path} rows={len(merged)}")
    return out_path


__all__ = [
    "load_filter_config",
    "normalize_df",
    "load_split_df",
    "assign_labels",
    "build_summary",
    "count_bad_reasons",
    "run_single_iteration",
    "run_filter_loop",
    "run_filter_loop_all_splits",
    "run_finalize",
]
