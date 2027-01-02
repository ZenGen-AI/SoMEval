"""Open QA 判分模式(open_judge)注册表 —— 类比 protocols.py 的可插拔设计。

open 题(无干扰项、唯一正确答案)有三种判分模式,按数据集在 tasks/<DS>/config.yaml
的 `open_judge` 字段选择(默认 llm_simple,保持历史行为):

| mode       | 需要 judge model | 需要 rubric | 判定方式                                          |
|------------|------------------|-------------|---------------------------------------------------|
| f1         | 否               | 否          | token/char 级 F1 对比 correct_answers,阈值二值化  |
| llm_simple | 是 (judge1)      | 否          | 二元 LLM judge(参照式对比,输出 is_correct)        |
| rubric     | 是 (judge1[+2])  | 是          | 数据集 rubric prompt 打总分,多 judge 取平均,过阈值 |

设计要点:
- 配置位置在数据集 config.yaml —— 判分方式是数据集答案格式的内在属性
  (短答案→f1、社会认知长答案→rubric)。
- 上下文 OpenJudgeContext 由 build_open_ctx() 一次性构建并校验,judge.py /
  voting.py / pipeline.py 都只认这个上下文,不再硬编码任一模式。
- f1/rubric 的阈值各用独立 key(f1_threshold / open_threshold),量纲不同不混用。
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import string
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator

from .judge_schema import QAJudgeResult
from .lang import get_sample_lang
from .prompts import extract_final_answer
from .protocols import LEGACY_SCORING_VERSION, record_scoring_version
from .storage import is_empty_content, pred_content

logger = logging.getLogger(__name__)

OPEN_JUDGE_MODES = ("f1", "llm_simple", "rubric")
DEFAULT_OPEN_JUDGE = "llm_simple"

# Versioned Q4 rubric judge presets:
# - v2 (default): claude-opus-5-5 + deepseek-v4.1-flash, pass threshold = avg >= 7.5
#   (building on story-aware rubric prompts; validated on an 8-model x 100-item
#   stratified Q4 validation). Both judges default to max_tokens=32768 and
#   timeout=420s to avoid reasoning-token truncation (deepseek-v4.1-flash uses
#   ~10k-14k reasoning tokens; claude-opus-5-5 can exceed 4k-8k on hard items).
# - v1 (legacy):  gpt-6-astra + claude-opus-5-5, pass threshold = avg >= 7.0
#   (preserved for historical reproducibility; max_tokens raised to 32768 to
#   prevent reasoning truncation while keeping models and threshold unchanged).
RUBRIC_JUDGE_VERSIONS = ("v1", "v2")
DEFAULT_RUBRIC_JUDGE_VERSION = "v2"

_DEFAULT_RUBRIC_JUDGE_MAX_TOKENS = 32768
_DEFAULT_RUBRIC_JUDGE_TIMEOUT = 420.0
_DEEPSEEK_REASONING_SAFE_FLOOR_TOKENS = 20000
_DEEPSEEK_REASONING_MIN_MAX_TOKENS = _DEFAULT_RUBRIC_JUDGE_MAX_TOKENS
_DEEPSEEK_REASONING_MIN_TIMEOUT = _DEFAULT_RUBRIC_JUDGE_TIMEOUT

RUBRIC_JUDGE_PRESETS: Dict[str, Dict[str, Any]] = {
    "v1": {
        "version": "v1",
        "threshold": 7.0,
        "judges": [
            {
                "model_name": "gpt-6-astra",
                "temperature": 0.0,
                "max_tokens": _DEFAULT_RUBRIC_JUDGE_MAX_TOKENS,
                "timeout": _DEFAULT_RUBRIC_JUDGE_TIMEOUT,
                "top_k": None,
                "presence_penalty": None,
                "enable_thinking": True,
                "max_workers": 8,
            },
            {
                "model_name": "claude-opus-5-5",
                "temperature": 0.0,
                "max_tokens": _DEFAULT_RUBRIC_JUDGE_MAX_TOKENS,
                "timeout": _DEFAULT_RUBRIC_JUDGE_TIMEOUT,
                "top_k": None,
                "presence_penalty": None,
                "enable_thinking": True,
                "max_workers": 8,
            },
        ],
    },
    "v2": {
        "version": "v2",
        "threshold": 7.5,
        "judges": [
            {
                "model_name": "claude-opus-5-5",
                "temperature": 0.0,
                "max_tokens": _DEFAULT_RUBRIC_JUDGE_MAX_TOKENS,
                "timeout": _DEFAULT_RUBRIC_JUDGE_TIMEOUT,
                "top_k": None,
                "presence_penalty": None,
                "enable_thinking": True,
                "max_workers": 8,
            },
            {
                "model_name": "deepseek-v4.1-flash",
                "temperature": 0.0,
                "max_tokens": _DEEPSEEK_REASONING_MIN_MAX_TOKENS,
                "timeout": _DEEPSEEK_REASONING_MIN_TIMEOUT,
                "top_k": None,
                "presence_penalty": None,
                "enable_thinking": True,
                "max_workers": 8,
            },
        ],
    },
}

# 各模式的默认阈值。
_DEFAULT_F1_THRESHOLD = 0.5
_DEFAULT_RUBRIC_THRESHOLD = RUBRIC_JUDGE_PRESETS[DEFAULT_RUBRIC_JUDGE_VERSION]["threshold"]
_DEFAULT_RUBRIC_MAX_SCORE = 10

# Default and upper bound for rubric inputs, including historical records.
_OPEN_ANSWER_MAX_CHARS = 2000


def needs_judge_model(mode: str) -> bool:
    return mode in ("llm_simple", "rubric")


def needs_rubric(mode: str) -> bool:
    return mode == "rubric"


def _check_mode(mode: str) -> None:
    if mode not in OPEN_JUDGE_MODES:
        raise ValueError(f"Unknown open_judge mode: {mode!r}; expected one of {OPEN_JUDGE_MODES}")


class RubricResult(BaseModel):
    """通用 rubric 打分输出:单一总分 + 理由(D1-D5 等细则写在 prompt 正文里)。"""
    score: Union[int, float] = Field(description="总分(0 到 max_score)")
    reason: str = Field(default="", description="打分依据")

    @field_validator("score", mode="before")
    @classmethod
    def _validate_score(cls, value: Any) -> Union[int, float]:
        if value is None or isinstance(value, bool):
            raise ValueError(f"score must be numeric, got {value!r}")
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"score must be numeric, got {value!r}") from exc
        if not math.isfinite(num) or num < 0:
            raise ValueError(f"score must be finite and >= 0, got {value!r}")
        return int(num) if num.is_integer() and not isinstance(value, float) else num


@dataclass
class OpenJudgeContext:
    """open 判分上下文:承载模式 + judge 客户端 + 阈值 + rubric 配置。"""
    mode: str
    judge_clients: List[Any] = field(default_factory=list)
    threshold: Optional[float] = None
    rubric: Optional[Dict[str, Any]] = None  # {prompts, key_field, max_score, fallback}
    judge_version: Optional[str] = None
    judge_models: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.judge_models and self.judge_clients:
            derived = [
                str(getattr(client, "model", None) or getattr(client, "model_name", ""))
                for client in self.judge_clients
            ]
            self.judge_models = [name for name in derived if name]

    def metadata(self) -> Dict[str, Any]:
        """返回可写入 metrics.json / 日志的 judge 追溯元信息（不含密钥）。"""
        info: Dict[str, Any] = {
            "open_judge_mode": self.mode,
            "judge_models": list(self.judge_models),
        }
        if self.judge_version is not None:
            info["judge_version"] = self.judge_version
        if self.threshold is not None:
            info["pass_threshold"] = float(self.threshold)
        return info


# --------------------------------------------------------------------------- #
# Rubric 版本预设与凭证/覆盖解析                                                #
# --------------------------------------------------------------------------- #
def get_rubric_judge_preset(version: Optional[str] = None) -> Dict[str, Any]:
    """返回指定版本（默认 v2）的 Q4 rubric 裁判预设深拷贝。"""
    ver = DEFAULT_RUBRIC_JUDGE_VERSION if version is None else str(version).strip().lower()
    if ver not in RUBRIC_JUDGE_PRESETS:
        raise ValueError(
            f"Unknown rubric judge_version: {version!r}; expected one of {RUBRIC_JUDGE_VERSIONS}"
        )
    return copy.deepcopy(RUBRIC_JUDGE_PRESETS[ver])


_UNRESOLVED_ENV_RE = re.compile(r"\$\{[^}]+\}|\$[A-Za-z_]\w*")
_ENV_TOKEN_RE = re.compile(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)")


def _expand_env_value(value: Any) -> Optional[str]:
    """单次展开配置里的环境变量占位符；含未解析 ${VAR}/$VAR 时返回 None 以便回退。"""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    missing = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal missing
        name = match.group(1) or match.group(2)
        env_val = os.environ.get(name)
        if env_val is None:
            missing = True
            return match.group(0)
        return env_val

    expanded = _ENV_TOKEN_RE.sub(_replace, raw).strip()
    if missing or not expanded:
        return None
    return expanded


def _read_env_raw(var_name: str) -> Optional[str]:
    """直接读取环境变量原值，不再做二次 expandvars（防止含 $ 的密钥被破坏）。"""
    val = os.environ.get(var_name)
    if val is None:
        return None
    stripped = val.strip()
    return stripped or None


def _find_preset_judge_defaults(
    model_name: str,
    preset_judges: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """按 model_name 查找对应预设裁判的默认参数（优先当前版本预设，再查其余预设）。"""
    target = (model_name or "").strip().lower()
    if not target:
        return None
    for entry in preset_judges:
        if str(entry.get("model_name") or "").strip().lower() == target:
            return copy.deepcopy(entry)
    for preset_cfg in RUBRIC_JUDGE_PRESETS.values():
        for entry in preset_cfg.get("judges", []):
            if str(entry.get("model_name") or "").strip().lower() == target:
                return copy.deepcopy(entry)
    return None


def _is_deepseek_reasoning_model(model_name: str) -> bool:
    name = (model_name or "").strip().lower()
    if "deepseek" not in name:
        return False
    return any(token in name for token in ("v4.1-flash", "v4", "flash", "reasoner", "r1"))


def _apply_model_safeguards(judge_cfg: Dict[str, Any], explicit_keys: set[str]) -> Dict[str, Any]:
    """为长推理 judge 模型兜底 max_tokens / timeout，避免推理阶段截断或过早超时。"""
    model_name = str(judge_cfg.get("model_name") or "")
    if _is_deepseek_reasoning_model(model_name):
        explicit_max_tokens = "max_tokens" in explicit_keys and judge_cfg.get("max_tokens") is not None
        if not explicit_max_tokens:
            cur_tokens = int(judge_cfg.get("max_tokens") or 0)
            if cur_tokens < _DEEPSEEK_REASONING_MIN_MAX_TOKENS:
                judge_cfg["max_tokens"] = _DEEPSEEK_REASONING_MIN_MAX_TOKENS
        elif int(judge_cfg["max_tokens"]) < _DEEPSEEK_REASONING_SAFE_FLOOR_TOKENS:
            logger.warning(
                "Judge model %s uses ~10k-14k reasoning tokens on Q4; explicit max_tokens=%s "
                "may truncate outputs (recommended >= %d).",
                model_name,
                judge_cfg["max_tokens"],
                _DEEPSEEK_REASONING_SAFE_FLOOR_TOKENS,
            )
        explicit_timeout = "timeout" in explicit_keys and judge_cfg.get("timeout") is not None
        if not explicit_timeout:
            cur_timeout = float(judge_cfg.get("timeout") or 0.0)
            if cur_timeout < _DEEPSEEK_REASONING_MIN_TIMEOUT:
                judge_cfg["timeout"] = _DEEPSEEK_REASONING_MIN_TIMEOUT
        if "enable_thinking" not in explicit_keys or judge_cfg.get("enable_thinking") is None:
            judge_cfg["enable_thinking"] = True
    return judge_cfg


def _read_config_value(mapping: Any, key: str) -> Optional[str]:
    """读取配置字段：若 mapping 已是 _ExpandedDict 则禁止二次展开，未解析键返回 None 以便回退。"""
    if not isinstance(mapping, dict):
        return None
    raw = mapping.get(key)
    if raw is None:
        return None
    from src.config import _ExpandedDict

    if isinstance(mapping, _ExpandedDict):
        if key in getattr(mapping, "_unresolved_keys", ()):
            return None
        val = str(raw).strip()
        return val or None
    return _expand_env_value(raw)


def _resolve_judge_credentials(
    entry_cfg: Dict[str, Any],
    shared_cfg: Dict[str, Any],
    slot: int,
) -> tuple[Optional[str], Optional[str]]:
    """按优先级解析第 slot 个 judge（1-based）的 api_key 与 api_url。

    优先级：
    1. 当前 judge 配置块自身的 api_key / api_url（兼容 base_url）
    2. 分 judge 环境变量 SOMBENCH_JUDGE{slot}_API_KEY / SOMBENCH_JUDGE{slot}_API_URL(_BASE_URL)
    3. 共享 judge 配置块（task_config.judge）
    4. 统一环境变量 SOMBENCH_JUDGE_API_KEY / SOMBENCH_JUDGE_API_URL(_BASE_URL)
    5. 标准 OpenAI 环境变量 OPENAI_API_KEY / OPENAI_BASE_URL
    """
    api_key = (
        _read_config_value(entry_cfg, "api_key")
        or _read_env_raw(f"SOMBENCH_JUDGE{slot}_API_KEY")
        or _read_config_value(shared_cfg, "api_key")
        or _read_env_raw("SOMBENCH_JUDGE_API_KEY")
        or _read_env_raw("OPENAI_API_KEY")
    )
    api_url = (
        _read_config_value(entry_cfg, "api_url")
        or _read_config_value(entry_cfg, "base_url")
        or _read_env_raw(f"SOMBENCH_JUDGE{slot}_API_URL")
        or _read_env_raw(f"SOMBENCH_JUDGE{slot}_BASE_URL")
        or _read_config_value(shared_cfg, "api_url")
        or _read_config_value(shared_cfg, "base_url")
        or _read_env_raw("SOMBENCH_JUDGE_API_URL")
        or _read_env_raw("SOMBENCH_JUDGE_BASE_URL")
        or _read_env_raw("OPENAI_BASE_URL")
    )
    return api_key, api_url


def resolve_rubric_judge_config(
    task_config: Dict[str, Any],
    judge_version: Optional[str] = None,
) -> Dict[str, Any]:
    """解析 rubric 模式的完整裁判配置（版本预设 + 显式手动覆盖 + 凭证/安全参数）。

    - 未指定 judge_version 时默认采用 v2（claude-opus-5-5 + deepseek-v4.1-flash, >= 7.5）。
    - 指定 v1 时采用历史预设（gpt-6-astra + claude-opus-5-5, >= 7.0）。
    - 显式配置 open_threshold / pass_threshold 或 judge1 / judge2 / judges / judge_models
      时保留手动覆盖，确保向后兼容与自定义扩展。
    """
    raw_version = judge_version if judge_version is not None else task_config.get("judge_version")
    preset = get_rubric_judge_preset(raw_version)
    version = preset["version"]

    if task_config.get("open_threshold") is not None:
        threshold = float(task_config["open_threshold"])
    elif task_config.get("pass_threshold") is not None:
        threshold = float(task_config["pass_threshold"])
    else:
        threshold = float(preset["threshold"])

    from src.config import _ExpandedDict

    raw_shared = task_config.get("judge")
    shared_cfg: Dict[str, Any] = raw_shared if isinstance(raw_shared, dict) else {}
    preset_judges: List[Dict[str, Any]] = preset["judges"]

    # 判断是否存在显式手动 judge 列表覆盖：
    # - judges / judge_models 列表
    # - judge1 / judge2 中任一显式指定了 model_name（单 judge 配置不偷偷追加 preset 的第二 judge）
    # 若 judge1 / judge2 仅提供凭证或并发参数（不含 model_name），则按槽位叠加到当前预设上。
    raw_judges = task_config.get("judges")
    raw_judge_models = task_config.get("judge_models")
    judge1_cfg = task_config.get("judge1")
    judge2_cfg = task_config.get("judge2")

    def _clone_preserving_expanded(src: Any) -> Dict[str, Any]:
        if isinstance(src, _ExpandedDict):
            return _ExpandedDict(src, unresolved_keys=getattr(src, "_unresolved_keys", ()))
        return dict(src) if isinstance(src, dict) else {}

    def _expand_model_name(raw_name: Any, slot: int, source_cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
        if raw_name is None:
            return None
        text = str(raw_name).strip()
        if not text:
            return None
        if isinstance(source_cfg, _ExpandedDict):
            if "model_name" in getattr(source_cfg, "_unresolved_keys", ()):
                raise ValueError(f"Unresolved environment variable in judge{slot}.model_name: {text!r}")
            return text
        if _UNRESOLVED_ENV_RE.search(text):
            expanded = _expand_env_value(text)
            if expanded is None:
                raise ValueError(f"Unresolved environment variable in judge{slot}.model_name: {text!r}")
            return expanded
        return text

    entries: List[tuple[Optional[Dict[str, Any]], Dict[str, Any], int]] = []
    if isinstance(raw_judges, list) and raw_judges:
        for slot_idx, item in enumerate(raw_judges, start=1):
            override = {"model_name": item} if isinstance(item, str) else _clone_preserving_expanded(item)
            resolved_name = _expand_model_name(override.get("model_name"), slot_idx, override)
            if resolved_name is not None:
                override["model_name"] = resolved_name
            base_preset = _find_preset_judge_defaults(resolved_name, preset_judges) if resolved_name else None
            entries.append((base_preset, override, slot_idx))
    elif isinstance(raw_judge_models, list) and raw_judge_models:
        for slot_idx, model_name in enumerate(raw_judge_models, start=1):
            resolved_name = _expand_model_name(model_name, slot_idx, task_config if isinstance(task_config, _ExpandedDict) else None) or ""
            entries.append((_find_preset_judge_defaults(resolved_name, preset_judges), {"model_name": resolved_name}, slot_idx))
    elif (isinstance(judge1_cfg, dict) and judge1_cfg.get("model_name")) or (
        isinstance(judge2_cfg, dict) and judge2_cfg.get("model_name")
    ):
        for slot_idx, raw_entry in enumerate((judge1_cfg, judge2_cfg), start=1):
            # 显式手动覆盖模式下，只纳入同样指定了 model_name 的槽位，避免偷偷追加预设第二裁判。
            if not isinstance(raw_entry, dict) or not raw_entry.get("model_name"):
                continue
            override = _clone_preserving_expanded(raw_entry)
            resolved_name = _expand_model_name(override.get("model_name"), slot_idx, override)
            if resolved_name is not None:
                override["model_name"] = resolved_name
            base_preset = _find_preset_judge_defaults(resolved_name, preset_judges) if resolved_name else None
            entries.append((base_preset, override, slot_idx))
    else:
        slot_overrides = [
            _clone_preserving_expanded(judge1_cfg) if isinstance(judge1_cfg, dict) else {},
            _clone_preserving_expanded(judge2_cfg) if isinstance(judge2_cfg, dict) else {},
        ]
        for slot_idx, preset_entry in enumerate(preset_judges):
            override = slot_overrides[slot_idx] if slot_idx < len(slot_overrides) else {}
            entries.append((preset_entry, override, slot_idx + 1))

    resolved_judges: List[Dict[str, Any]] = []
    for preset_entry, override_cfg, slot in entries:
        merged: Dict[str, Any] = {}
        # 1. 共享非凭证配置打底（如 max_workers 等）
        for key, value in shared_cfg.items():
            if key not in ("api_key", "api_url", "base_url"):
                merged[key] = value
        # 2. 预设模型参数覆盖共享默认值（但保留共享 max_workers，方便全局调并发）
        if preset_entry is not None:
            for key, value in preset_entry.items():
                if key == "max_workers" and "max_workers" in shared_cfg:
                    continue
                merged[key] = value
        # 3. 显式 per-judge 字段优先级最高
        for key, value in override_cfg.items():
            if key not in ("api_key", "api_url", "base_url"):
                merged[key] = value

        model_source = override_cfg if "model_name" in override_cfg else (shared_cfg if "model_name" in shared_cfg else None)
        resolved_name = _expand_model_name(merged.get("model_name"), slot, model_source)
        if resolved_name is not None:
            merged["model_name"] = resolved_name

        explicit_keys = set(override_cfg.keys())
        _apply_model_safeguards(merged, explicit_keys)

        api_key, api_url = _resolve_judge_credentials(override_cfg, shared_cfg, slot)
        if api_key is not None:
            merged["api_key"] = api_key
        if api_url is not None:
            merged["api_url"] = api_url

        resolved_judges.append(merged)

    return {
        "judge_version": version,
        "pass_threshold": threshold,
        "judges": resolved_judges,
        "judge_models": [str(cfg.get("model_name") or "") for cfg in resolved_judges],
    }


# --------------------------------------------------------------------------- #
# 上下文构建 + 校验                                                             #
# --------------------------------------------------------------------------- #
def build_open_ctx(
    task_config: Dict[str, Any],
    mode: str,
    task_dir: Optional[Path] = None,
    judge_version: Optional[str] = None,
) -> OpenJudgeContext:
    """按数据集 config 构建 open 判分上下文,并集中做配置校验。

    task_dir:数据集任务目录(tasks/<DS>),用于解析 rubric.prompts_file 相对路径。
    judge_version:可选覆盖 rubric 模式的裁判预设版本（"v1" 或 "v2"，缺省按配置/默认 v2）。
    """
    _check_mode(mode)
    dataset = task_config.get("dataset", "?")

    if mode == "f1":
        threshold = float(task_config.get("f1_threshold", _DEFAULT_F1_THRESHOLD))
        return OpenJudgeContext(mode=mode, judge_clients=[], threshold=threshold)

    from src import runner

    if mode == "llm_simple":
        judge1_cfg = task_config.get("judge1")
        if not judge1_cfg:
            raise ValueError(
                f"数据集 {dataset} 的 open_judge={mode} 需在 tasks/{dataset}/config.yaml 配置 judge1"
                f"(至少 model_name/api_key/api_url)。"
            )
        if task_config.get("judge2"):
            logger.warning(
                "数据集 %s 的 open_judge=llm_simple 仅使用 judge1，已忽略未参与判分的 judge2 配置。",
                dataset,
            )
        from src.config import _ExpandedDict
        if isinstance(judge1_cfg, _ExpandedDict):
            judge_cfgs = [_ExpandedDict(judge1_cfg, unresolved_keys=getattr(judge1_cfg, "_unresolved_keys", ()))]
        else:
            judge_cfgs = [dict(judge1_cfg)]
        clients = [runner.create_llm_client(cfg) for cfg in judge_cfgs]
        return OpenJudgeContext(
            mode=mode,
            judge_clients=clients,
            threshold=None,
            judge_models=[
                str(getattr(client, "model", None) or cfg.get("model_name") or "")
                for client, cfg in zip(clients, judge_cfgs)
            ],
        )

    # rubric: 解析版本预设 + 手动覆盖，并加载 rubric prompts_file。
    spec = resolve_rubric_judge_config(task_config, judge_version=judge_version)
    judge_cfgs = spec["judges"]
    if not judge_cfgs:
        raise ValueError(
            f"数据集 {dataset} 的 open_judge=rubric 未解析出可用的 judge 模型配置。"
        )
    for idx, cfg in enumerate(judge_cfgs, start=1):
        if not cfg.get("model_name"):
            raise ValueError(f"数据集 {dataset} 的第 {idx} 个 judge 缺少 model_name。")
        if not cfg.get("api_key") or not cfg.get("api_url"):
            raise ValueError(
                f"数据集 {dataset} 的 judge{idx} ({cfg['model_name']}) 缺少 api_key 或 api_url；"
                f"请设置 SOMBENCH_JUDGE_API_KEY/SOMBENCH_JUDGE_API_URL（或分模型 SOMBENCH_JUDGE{idx}_*、"
                f"OPENAI_API_KEY/OPENAI_BASE_URL），或在 tasks/{dataset}/config.yaml 中显式配置。"
            )
    from src.config import _ExpandedDict
    clients = [runner.create_llm_client(_ExpandedDict(cfg)) for cfg in judge_cfgs]

    rubric_cfg = task_config.get("rubric")
    if not isinstance(rubric_cfg, dict):
        raise ValueError(
            f"数据集 {dataset} 的 open_judge=rubric 需在 config.yaml 配置 rubric 块"
            f"(prompts_file/key_field/max_score)。"
        )
    prompts: Dict[str, Any] = {}
    prompts_file = rubric_cfg.get("prompts_file")
    if prompts_file:
        base = Path(task_dir) if task_dir else Path(f"tasks/{dataset}")
        prompts_path = base / prompts_file
        if not prompts_path.exists():
            raise FileNotFoundError(f"rubric prompts 文件不存在: {prompts_path}")
        prompts = json.loads(prompts_path.read_text(encoding="utf-8"))

    rubric = {
        "prompts": prompts,
        "key_field": rubric_cfg.get("key_field", ""),
        "max_score": int(rubric_cfg.get("max_score", _DEFAULT_RUBRIC_MAX_SCORE)),
        "fallback": rubric_cfg.get("fallback_prompt", ""),
    }
    return OpenJudgeContext(
        mode=mode,
        judge_clients=clients,
        threshold=spec["pass_threshold"],
        rubric=rubric,
        judge_version=spec["judge_version"],
        judge_models=spec["judge_models"],
    )


def ctx_from_judge_client(judge_client: Any) -> OpenJudgeContext:
    """向后兼容:旧调用方只给 judge_client 时,按 llm_simple 构造上下文。"""
    clients = [judge_client] if judge_client is not None else []
    return OpenJudgeContext(mode="llm_simple", judge_clients=clients, threshold=None)


# --------------------------------------------------------------------------- #
# 分派入口                                                                      #
# --------------------------------------------------------------------------- #
def judge_open(
    open_records: List[Dict[str, Any]],
    ctx: OpenJudgeContext,
    *,
    scoring_version: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """对 open 记录按模式判分,返回与 open_records 等长、对齐的 per_sample_results。

    每条结果至少含 is_correct/error_reason;f1/rubric 额外含 judge_score 等。
    sample_id / repeat 的回填由上层 judge_repeat 统一处理。
    """
    _check_mode(ctx.mode)
    if not open_records:
        return []
    if ctx.mode == "f1":
        return _judge_f1(open_records, ctx.threshold, scoring_version=scoring_version)
    if ctx.mode == "llm_simple":
        return _judge_llm_simple(open_records, ctx.judge_clients, scoring_version=scoring_version)
    return _judge_rubric(open_records, ctx, scoring_version=scoring_version)


# --------------------------------------------------------------------------- #
# 模式 1:F1(免 judge model)                                                   #
# --------------------------------------------------------------------------- #
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalize_en(text: str, *, scoring_version: int = LEGACY_SCORING_VERSION) -> List[str]:
    """SQuAD 式归一化:小写、去标点、去冠词,按空白切 token。

    v2 先去标点再去冠词（修复 U.S.A. -> ['us']、A.I. -> ['i'] 等缩写误删）；v1 保留历史顺序。
    """
    text = text.lower()
    if scoring_version >= 2:
        text = text.translate(_PUNCT_TABLE)
        text = _ARTICLES_RE.sub(" ", text)
    else:
        text = _ARTICLES_RE.sub(" ", text)
        text = text.translate(_PUNCT_TABLE)
    return text.split()


def _normalize_zh(text: str, *, scoring_version: int = LEGACY_SCORING_VERSION) -> List[str]:
    """中文 char 级:去空白与标点后逐字。

    v2 执行 NFKC + 小写并剥离全部 Unicode 标点/符号（含中文引号、句号等）；v1 仅剥离 ASCII 标点。
    """
    if scoring_version >= 2:
        normalized = unicodedata.normalize("NFKC", text).lower()
        return [
            ch
            for ch in normalized
            if not ch.isspace() and unicodedata.category(ch)[0] not in ("P", "S")
        ]
    text = re.sub(r"\s+", "", text)
    text = text.translate(_PUNCT_TABLE)
    return [c for c in text if c.strip()]


def _f1_score(
    pred: str,
    gold: str,
    lang: str,
    *,
    scoring_version: int = LEGACY_SCORING_VERSION,
) -> float:
    if lang == "zh":
        pred_tokens = _normalize_zh(pred, scoring_version=scoring_version)
        gold_tokens = _normalize_zh(gold, scoring_version=scoring_version)
    else:
        pred_tokens = _normalize_en(pred, scoring_version=scoring_version)
        gold_tokens = _normalize_en(gold, scoring_version=scoring_version)
    if not pred_tokens and not gold_tokens:
        if scoring_version >= 2:
            return 1.0 if pred.strip().lower() == gold.strip().lower() else 0.0
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def max_f1(
    pred: str,
    golds: List[str],
    lang: str,
    *,
    scoring_version: int = LEGACY_SCORING_VERSION,
) -> float:
    """对所有可接受答案取最大 F1。"""
    if not golds:
        return 0.0
    return max(_f1_score(pred, gold, lang, scoring_version=scoring_version) for gold in golds)


def _judge_f1(
    records: List[Dict[str, Any]],
    threshold: Optional[float],
    *,
    scoring_version: Optional[int] = None,
) -> List[Dict[str, Any]]:
    thr = _DEFAULT_F1_THRESHOLD if threshold is None else float(threshold)
    results: List[Dict[str, Any]] = []
    for record in records:
        ver = record_scoring_version(record, scoring_version)
        content = pred_content(record)
        if ver >= 2 and (record.get("pred") or {}).get("finish_reason") == "length":
            results.append({"is_correct": False, "error_reason": "truncated", "judge_score": 0.0})
            continue
        if is_empty_content(content):
            results.append({"is_correct": False, "error_reason": "content_none", "judge_score": 0.0})
            continue
        # agent 契约约定 open prediction 原样进入判分，不二次抽取 \boxed{}。
        if ver >= 2 and record.get("extractor") == "agent":
            final_text = str(content).strip()
        else:
            # 只用最终答案算 F1:reasoning 协议(cot)下整段推理都在 content 里,直接拿全文比对
            # 会被推理文字稀释到接近 0。extract_final_answer 优先抽 \boxed{},抽不到回退全文。
            final_text = extract_final_answer(content, scoring_version=ver)
        if ver >= 2 and not final_text.strip():
            results.append({"is_correct": False, "error_reason": "extraction_failed", "judge_score": 0.0})
            continue
        lang = get_sample_lang(record.get("meta"))
        score = max_f1(final_text, record.get("correct_answers") or [], lang, scoring_version=ver)
        is_correct = score >= thr
        results.append({
            "is_correct": is_correct,
            "error_reason": None if is_correct else "below_threshold",
            "judge_score": score,
        })
    return results


# --------------------------------------------------------------------------- #
# 模式 2:llm_simple(二元 LLM judge,即历史行为)                               #
# --------------------------------------------------------------------------- #
def _judge_llm_simple(
    records: List[Dict[str, Any]],
    judge_clients: List[Any],
    *,
    scoring_version: Optional[int] = None,
) -> List[Dict[str, Any]]:
    from .judge import judge_prompt  # 复用现有 storyless 参照式 prompt

    if not judge_clients:
        raise ValueError("open_judge=llm_simple 但没有可用的 judge client。")
    judge_client = judge_clients[0]

    results: List[Dict[str, Any]] = [
        {"is_correct": False, "error_reason": "content_none"} for _ in records
    ]
    prompts: List[str] = []
    prompt_indices: List[int] = []
    for index, record in enumerate(records):
        ver = record_scoring_version(record, scoring_version)
        content = pred_content(record)
        if ver >= 2 and (record.get("pred") or {}).get("finish_reason") == "length":
            results[index] = {"is_correct": False, "error_reason": "truncated"}
            continue
        if is_empty_content(content):
            continue
        if ver >= 2 and record.get("extractor") != "agent":
            if not extract_final_answer(content, scoring_version=ver).strip():
                results[index] = {"is_correct": False, "error_reason": "extraction_failed"}
                continue
        prompts.append(judge_prompt(record, scoring_version=ver))
        prompt_indices.append(index)

    if prompts:
        # create 模式才能正确传入 extra_body(含 enable_thinking: false);parse 模式会覆盖
        # vLLM chat template 导致 thinking 被意外开启、token 耗尽。
        responses = judge_client.batch_generate_structure(prompts, QAJudgeResult, mode="create", desc="Judging")
        for index, response in zip(prompt_indices, responses):
            content = response.content
            if content is None:
                results[index] = {"is_correct": False, "error_reason": "judge_error"}
                continue
            results[index] = {
                "is_correct": bool(content.is_correct),
                "error_reason": None if content.is_correct else "wrong_answer",
            }
    return results


# --------------------------------------------------------------------------- #
# 模式 3:rubric(数据集 rubric prompt + judge model,多 judge 取平均)          #
# --------------------------------------------------------------------------- #
# 跨维度通用的额外校准规则，优先级高于各 per-dim 细则；插在 rubric 正文与题面之间。
# 与评测模型生成 prompt 的约束(≤2000字符 / 单要点 / 不复制参考答案 / 反堆砌)一一对应，
# 用判分侧惩罚兜住生成侧没遵守约束的情况(罗列碰答案、堆砌、复述参考答案)。
_RUBRIC_EXTRA_CALIBRATION = """## 额外校准规则（优先级高于各维度细则）
- 参考答案要点只用于判分校准，不是逐字匹配模板；不得因被测答案贴近参考答案措辞而自动给高分。
- 若被测答案主要是在复述、改写或堆砌参考答案/题干信息，但缺少自主的情境证据链与机制解释，总分最高6分。
- 若被测答案明显依靠罗列覆盖大量可能点来碰答案，总分最高7分；严重堆砌且缺乏取舍时最高6分。
- 若一句话同时塞入多个独立判断点，导致语义边界模糊或无法判断每个点是否成立，相关维度最高1分。
- 给高分必须基于清晰、可核验、情境特异的单点论证；泛泛术语、概念堆叠、模糊归纳不能替代具体分析。"""


def _resolve_rubric_head(record: Dict[str, Any], rubric: Dict[str, Any]) -> tuple[str, str]:
    key_field = rubric.get("key_field") or ""
    key = ""
    if key_field:
        meta = record.get("meta") or {}
        key = str(meta.get(key_field) or "")
    prompts_map = rubric.get("prompts") or {}
    entry = prompts_map.get(key) if key else None
    head = (entry.get("prompt") if isinstance(entry, dict) else None) or rubric.get("fallback") or ""
    return key, head


def _build_rubric_prompt(record: Dict[str, Any], rubric: Dict[str, Any]) -> str:
    key, head = _resolve_rubric_head(record, rubric)
    # 只要配置了 prompts 映射或维度键 key_field，未命中且无 fallback 时一律拒绝无细则发评。
    if (rubric.get("prompts") is not None or rubric.get("key_field")) and not str(head).strip():
        raise ValueError(
            f"Missing rubric prompt for {rubric.get('key_field') or 'key'}={key!r} and no fallback_prompt configured."
        )

    max_score = rubric.get("max_score", _DEFAULT_RUBRIC_MAX_SCORE)
    reference = "\n".join(record.get("correct_answers") or [])
    # Only trim the judge's view. Old predictions have no per-question limit.
    limit = (record.get("meta") or {}).get("rubric_answer_max_chars")
    if type(limit) is not int or not 0 < limit <= _OPEN_ANSWER_MAX_CHARS:
        limit = _OPEN_ANSWER_MAX_CHARS
    model_output = (pred_content(record) or "")[:limit]
    story = (record.get("story") or "").strip()
    story_block = f"【故事背景】\n{story}\n\n" if story else ""
    return (
        f"{head}\n\n"
        f"{_RUBRIC_EXTRA_CALIBRATION}\n\n"
        f"{story_block}"
        f"【问题】{record.get('question', '')}\n\n"
        f"【参考答案要点】\n{reference}\n\n"
        f"【被测答案】\n{model_output}\n\n"
        f"## 输出格式\n"
        f'只输出一个 JSON 对象:{{"score": 总分(0-{max_score}), "reason": "打分依据"}}'
    )


def _judge_rubric(
    records: List[Dict[str, Any]],
    ctx: OpenJudgeContext,
    *,
    scoring_version: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rubric = ctx.rubric or {}
    max_score = float(rubric.get("max_score", _DEFAULT_RUBRIC_MAX_SCORE))
    threshold = _DEFAULT_RUBRIC_THRESHOLD if ctx.threshold is None else float(ctx.threshold)
    judges = ctx.judge_clients
    if not judges:
        raise ValueError("open_judge=rubric 但没有可用的 judge client。")
    judge_models = list(ctx.judge_models) or [
        str(getattr(client, "model", None) or getattr(client, "model_name", ""))
        for client in judges
    ]

    def _base_result(error_reason: Optional[str]) -> Dict[str, Any]:
        res: Dict[str, Any] = {
            "judge_score": None,
            "judge_models": list(judge_models),
            "pass_threshold": threshold,
            "is_correct": False,
            "error_reason": error_reason,
        }
        if ctx.judge_version is not None:
            res["judge_version"] = ctx.judge_version
        for j in range(len(judges)):
            res[f"judge{j + 1}_score"] = None
        return res

    results: List[Dict[str, Any]] = [_base_result("content_none") for _ in records]
    prompts: List[str] = []
    prompt_indices: List[int] = []
    for index, record in enumerate(records):
        ver = record_scoring_version(record, scoring_version)
        content = pred_content(record)
        if ver >= 2 and (record.get("pred") or {}).get("finish_reason") == "length":
            results[index] = _base_result("truncated")
            continue
        if is_empty_content(content):
            continue
        try:
            prompt = _build_rubric_prompt(record, rubric)
        except ValueError as exc:
            logger.warning("Skipping rubric judge for sample %s: %s", record.get("sample_id"), exc)
            results[index] = _base_result("missing_rubric")
            continue
        prompts.append(prompt)
        prompt_indices.append(index)

    if not prompts:
        return results

    # 每个 judge 仅跑非空且命中 rubric 的样本,逐样本取平均。
    per_judge: List[List[Optional[RubricResult]]] = []
    for judge_idx, judge_client in enumerate(judges):
        model_label = judge_models[judge_idx] if judge_idx < len(judge_models) else f"judge{judge_idx + 1}"
        responses = judge_client.batch_generate_structure(
            prompts, RubricResult, mode="create", desc=f"Judging (rubric: {model_label})"
        )
        per_judge.append([r.content for r in responses])

    partial_failures = 0
    for pos, record_index in enumerate(prompt_indices):
        objs = [per_judge[j][pos] for j in range(len(judges))]
        vals: List[float] = []
        any_out_of_range = False
        result: Dict[str, Any] = {
            "judge_score": None,
            "judge_models": list(judge_models),
            "pass_threshold": threshold,
        }
        if ctx.judge_version is not None:
            result["judge_version"] = ctx.judge_version

        for j, obj in enumerate(objs):
            if obj is None:
                result[f"judge{j + 1}_score"] = None
                continue
            raw_val = obj.score
            if isinstance(raw_val, bool) or not math.isfinite(float(raw_val)):
                any_out_of_range = True
                result[f"judge{j + 1}_score"] = None
                continue
            score_f = float(raw_val)
            if not (0.0 <= score_f <= max_score):
                any_out_of_range = True
                logger.warning(
                    "Rubric judge %s returned out-of-range score %s (expected 0..%s) on sample %s",
                    judge_models[j] if j < len(judge_models) else f"judge{j + 1}",
                    score_f,
                    max_score,
                    records[record_index].get("sample_id"),
                )
                result[f"judge{j + 1}_score"] = None
                continue
            result[f"judge{j + 1}_score"] = score_f
            result[f"judge{j + 1}_reason"] = obj.reason
            vals.append(score_f)

        first = next((o for o in objs if o is not None), None)
        if first is not None:
            result["judge_reason"] = first.reason

        if not vals:
            result["is_correct"] = False
            result["error_reason"] = "invalid_judge_score" if any_out_of_range else "judge_error"
        elif len(judges) > 1 and len(vals) < len(judges):
            # 多裁判配置下部分裁判失败/越界：不得静默降级用单裁判整数分去碰双裁判半整数阈值。
            partial_failures += 1
            result["partial_judge_error"] = True
            result["judges_succeeded"] = len(vals)
            result["judges_expected"] = len(judges)
            result["is_correct"] = False
            result["error_reason"] = "invalid_judge_score" if any_out_of_range else "incomplete_judgment"
        else:
            avg = sum(vals) / len(vals)
            result["judge_score"] = avg
            result["is_correct"] = avg >= threshold
            result["error_reason"] = None if result["is_correct"] else "below_threshold"
        results[record_index] = result

    if partial_failures:
        logger.warning(
            "Rubric judging had %d/%d items with incomplete multi-judge results (marked incomplete_judgment).",
            partial_failures,
            len(prompt_indices),
        )
    return results


__all__ = [
    "OPEN_JUDGE_MODES",
    "DEFAULT_OPEN_JUDGE",
    "RUBRIC_JUDGE_VERSIONS",
    "DEFAULT_RUBRIC_JUDGE_VERSION",
    "RUBRIC_JUDGE_PRESETS",
    "get_rubric_judge_preset",
    "resolve_rubric_judge_config",
    "OpenJudgeContext",
    "RubricResult",
    "needs_judge_model",
    "needs_rubric",
    "build_open_ctx",
    "ctx_from_judge_client",
    "judge_open",
    "max_f1",
]
