"""评测协议(protocol)定义:采样参数、system prompt 风格、答案 extractor。

四个协议(采样参数以下表为权威,等价于历史的 sampling_params_for_v4):

| protocol     | temperature | top_p | max_tokens | enable_thinking | n_samples |
|--------------|-------------|-------|------------|-----------------|-----------|
| direct       | 0.0         | 0.95  | 32768      | False           | 1         |
| direct_think | 0.6         | 0.95  | 32768      | True            | 1         |
| cot          | 0.6         | 0.95  | 32768      | True            | 1         |
| del_tom      | 0.6         | 0.95  | 32768      | True            | 8         |

协议还决定:
- system prompt 风格:direct/direct_think 走"裸答"(直接输出最终答案、不解释);
  cot/del_tom 走"step by step"(逐步推理、最终 \\boxed{} 放最后一行)。
- extractor:direct 用 extract_direct(第一个 \\boxed{});其余用 extract_cot(最后一个 \\boxed{})。
- del_tom 复用 repeats 跑 n_samples=8 次 + 多数投票,且不 shuffle。

本模块为纯函数,不做任何 I/O,且不依赖 prompts.py(extract_* 在此定义,由 prompts.py 反向导入)。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .types import PromptType

PROTOCOLS = ("direct", "direct_think", "cot", "del_tom")

# 评分/抽取契约版本：
# - 1 (legacy): 历史 prediction.jsonl（缺失 scoring_version 时默认按 1 兼容重判）
# - 2 (current): 嵌套 LaTeX 平衡括号抽取、全 MCQ 选项感知防乱猜、finish_reason=length 截断拦截、
#                中英文 F1 归一化修复、Agent open 原样直通、del_tom 按样本确定性洗牌
SCORING_VERSIONS = (1, 2)
LEGACY_SCORING_VERSION = 1
DEFAULT_SCORING_VERSION = 2

# predictor(区别于采样协议 protocol):agent 走黑盒 HTTP 后端,由参赛方内部决定怎么调 model,
# 我们不设采样参数、不注入 system prompt、不做投票。答案提取用专门的 "agent" extractor(直通归一化)。
AGENT_PREDICTOR = "agent"
AGENT_EXTRACTOR = "agent"

# 与 docs/protocols.md 对齐的权威采样参数表。
_SAMPLING: Dict[str, Dict[str, Any]] = {
    "direct": dict(temperature=0.0, top_p=0.95, max_tokens=32768, n_samples=1, enable_thinking=False),
    "direct_think": dict(temperature=0.6, top_p=0.95, max_tokens=32768, n_samples=1, enable_thinking=True),
    "cot": dict(temperature=0.6, top_p=0.95, max_tokens=32768, n_samples=1, enable_thinking=True),
    "del_tom": dict(temperature=0.6, top_p=0.95, max_tokens=32768, n_samples=8, enable_thinking=True),
}

# 复用与 prompts.extract_boxed 相同的正则(用于 scoring_version=1 历史兼容)。
_BOXED_RE = r"\\box(?:ed)?\s*\{([^{}]*)\}"
_BOXED_CMD_RE = re.compile(r"\\(?:boxed|box|bbox)\s*\{|<\s*boxed\s*>", re.I)
_LATEX_WRAP_RE = re.compile(
    r"\\(?:text|mathrm|mathbf|mathsf|textbf|boldsymbol|bm|textit|mathit|textnormal|operatorname|rm|bf)\s*\{([^{}]*)\}"
)


def normalize_scoring_version(version: Optional[int]) -> Optional[int]:
    if version is None:
        return None
    if isinstance(version, bool):
        raise ValueError(f"Unknown scoring_version: {version!r}; expected one of {SCORING_VERSIONS}")
    if isinstance(version, int):
        ver = version
    elif isinstance(version, str) and version.strip().isdigit():
        ver = int(version.strip())
    else:
        raise ValueError(f"Unknown scoring_version: {version!r}; expected one of {SCORING_VERSIONS}")
    if ver not in SCORING_VERSIONS:
        raise ValueError(f"Unknown scoring_version: {version!r}; expected one of {SCORING_VERSIONS}")
    return ver


def record_scoring_version(
    record: Optional[Dict[str, Any]],
    override: Optional[int] = None,
) -> int:
    """解析单条记录生效的评分版本：显式 override > 记录内 scoring_version > 历史默认 1。"""
    if override is not None:
        return normalize_scoring_version(override)  # type: ignore[return-value]
    if isinstance(record, dict) and record.get("scoring_version") is not None:
        return normalize_scoring_version(record["scoring_version"])  # type: ignore[return-value]
    return LEGACY_SCORING_VERSION


def strip_think_blocks(text: str) -> str:
    """剥离内联 <think>...</think> 或残余孤立 </think> 前的思考草稿。"""
    if not text:
        return ""
    # 成对 <think>...</think>
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # 孤立 </think>（例如 prompt 已前置 <think>）：取最后一个 </think> 之后的正文
    if "</think>" in cleaned:
        _, _, cleaned = cleaned.rpartition("</think>")
    # 未闭合的 <think>（截断在思考段内）：丢弃思考段
    if "<think>" in cleaned:
        cleaned, _, _ = cleaned.partition("<think>")
    return cleaned


def unwrap_latex_wrappers(text: str) -> str:
    """展开常见 LaTeX 样式命令与多余外层花括号（支持多层嵌套）。"""
    out = text
    for _ in range(6):
        out, n1 = _LATEX_WRAP_RE.subn(r"\1", out)
        # 剥离如 {{A}} 的多余外层花括号
        stripped = out.strip()
        n2 = 0
        if len(stripped) >= 2 and stripped[0] == "{" and stripped[-1] == "}":
            depth = 0
            balanced_outer = True
            for idx, ch in enumerate(stripped):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and idx < len(stripped) - 1:
                        balanced_outer = False
                        break
            if balanced_outer and depth == 0:
                out = stripped[1:-1]
                n2 = 1
        if n1 == 0 and n2 == 0:
            break
    return out


def find_all_boxed(text: str, *, strip_think: bool = True) -> List[str]:
    """平衡大括号扫描全部 \\boxed{...} / \\box{...} / \\bbox{...} / <boxed>...</boxed> 内容。"""
    src = strip_think_blocks(text) if strip_think else (text or "")
    results: List[str] = []
    pos = 0
    n = len(src)
    while pos < n:
        match = _BOXED_CMD_RE.search(src, pos)
        if not match:
            break
        token = match.group(0)
        if token.startswith("<"):
            close = re.search(r"<\s*/\s*boxed\s*>", src[match.end() :], re.I)
            if not close:
                pos = match.end()
                continue
            inner = src[match.end() : match.end() + close.start()]
            results.append(unwrap_latex_wrappers(inner).strip())
            pos = match.end() + close.end()
            continue

        # 平衡大括号：match.end() 紧跟在左花括号之后
        depth = 1
        idx = match.end()
        while idx < n and depth > 0:
            ch = src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        if depth == 0:
            inner = src[match.end() : idx - 1]
            results.append(unwrap_latex_wrappers(inner).strip())
            pos = idx
        else:
            pos = match.end()
    return results


def _check(protocol: str) -> None:
    if protocol not in _SAMPLING:
        raise ValueError(f"Unknown protocol: {protocol!r}; expected one of {PROTOCOLS}")


def sampling_params_for_v4(protocol: str) -> Dict[str, Any]:
    """返回协议的完整采样参数(副本)。"""
    _check(protocol)
    return dict(_SAMPLING[protocol])


def llm_overrides_for(protocol: str) -> Dict[str, Any]:
    """返回要覆盖到 llm_config 上的采样参数(不含 n_samples)。"""
    params = sampling_params_for_v4(protocol)
    return {
        "temperature": params["temperature"],
        "top_p": params["top_p"],
        "max_tokens": params["max_tokens"],
        "enable_thinking": params["enable_thinking"],
    }


def repeats_for(protocol: Optional[str], config_repeats: int) -> int:
    """设了协议→repeats=协议的 n_samples;未设→沿用 config 的 repeats。"""
    if protocol is None:
        return config_repeats
    return sampling_params_for_v4(protocol)["n_samples"]


def shuffle_for(protocol: Optional[str]) -> bool:
    """所有协议均洗牌选项，避免正确答案固定在选项前缀 A/A,B。

    del_tom 仍需 8 次 repeat 选项顺序一致，由 shuffle_repeat_for("del_tom", repeat) 固定种子实现。
    """
    return True


def shuffle_repeat_for(protocol: Optional[str], repeat: int) -> int:
    """返回参与选项洗牌种子的 repeat 编号：del_tom 固定为 0 以保证 8 次投票映射一致。"""
    return 0 if protocol == "del_tom" else repeat


def is_voting_protocol(protocol: Optional[str]) -> bool:
    return protocol == "del_tom"


def reasoning_for(protocol: Optional[str]) -> bool:
    """cot / del_tom 为推理型(可先逐步推理再给答案);direct / direct_think 为直答型。

    供 per-dataset 的 build_system_prompt 决定答题指令是否带“先推理”措辞。
    """
    return protocol in ("cot", "del_tom")


def _style(protocol: str) -> str:
    """direct/direct_think → 'bare';cot/del_tom → 'reason'。"""
    return "bare" if protocol in ("direct", "direct_think") else "reason"


def extractor_name_for(protocol: Optional[str]) -> str:
    """direct→'direct';direct_think/cot/del_tom→'cot';未设协议→'legacy'。"""
    if protocol is None:
        return "legacy"
    return "direct" if protocol == "direct" else "cot"


# system prompt:按 (风格 style, 语言 lang, 题型 ptype) 给出完整文案。
# 字母格式措辞与 prompts.ANSWER_INSTRUCTIONS 保持一致,保证下游 \boxed{} 解析通用。
_SYSTEM_PROMPTS: Dict[tuple, str] = {
    # ---------- bare(direct / direct_think):给出最终答案即可 ----------
    # 不再硬性禁止解释/推理：direct_think 开启了 thinking，禁推理会与之打架；
    # direct(不思考、temp=0)在此指令下也会稳定直接给出 \boxed 答案。
    ("bare", "en", "mcq_single"): (
        "You are a careful reader answering a multiple-choice theory-of-mind question. "
        "Read the story and the question carefully, then give your final answer in the "
        "format \\boxed{X} where X is the letter of the single best option."
    ),
    ("bare", "en", "mcq_multi"): (
        "You are a careful reader answering a multiple-choice theory-of-mind question. "
        "Read the story and the question carefully, then give your final answer as one "
        "\\boxed{} containing every correct option letter, comma-separated, e.g. \\boxed{A,C}."
    ),
    ("bare", "en", "open"): (
        "You are a careful reader answering a question about a story. "
        "Read the story and the question carefully, then give your final answer text."
    ),
    ("bare", "zh", "mcq_single"): (
        "你是一个认真阅读的人,正在回答一道关于心理状态(theory-of-mind)的单选题。"
        "请仔细阅读故事和问题,然后给出最终答案,格式为 \\boxed{X},其中 X 是唯一最合适选项的字母。"
    ),
    ("bare", "zh", "mcq_multi"): (
        "你是一个认真阅读的人,正在回答一道关于心理状态(theory-of-mind)的多选题。"
        "请仔细阅读故事和问题,然后给出最终答案:把所有正确选项的字母放进同一个 \\boxed{} 中,"
        "用英文逗号分隔,例如 \\boxed{A,C}。"
    ),
    ("bare", "zh", "open"): (
        "你是一个认真阅读的人,正在回答一道关于故事的问题。"
        "请仔细阅读故事和问题,然后给出最终的答案文本。"
    ),
    # ---------- reason(cot / del_tom):逐步推理,最终答案放最后一行 ----------
    ("reason", "en", "mcq_single"): (
        "You are a careful reader answering a multiple-choice theory-of-mind question. "
        "Think step by step about the mental states of the characters, then output your final "
        "answer in the format \\boxed{X} where X is the letter of the single best option. "
        "Put your final \\boxed{X} on the last line."
    ),
    ("reason", "en", "mcq_multi"): (
        "You are a careful reader answering a multiple-choice theory-of-mind question. "
        "Think step by step about the mental states of the characters, then output your final "
        "answer as one \\boxed{} containing every correct option letter, comma-separated, "
        "e.g. \\boxed{A,C}. Put your final \\boxed{} on the last line."
    ),
    ("reason", "en", "open"): (
        "You are a careful reader answering a question about a story. "
        "Think step by step about the mental states of the characters, then give your final answer. "
        "Put your final answer on the last line."
    ),
    ("reason", "zh", "mcq_single"): (
        "你是一个认真阅读的人,正在回答一道关于心理状态(theory-of-mind)的单选题。"
        "请一步步推理角色的心理状态,然后输出最终答案,格式为 \\boxed{X},其中 X 是唯一最合适选项的字母。"
        "把最终的 \\boxed{X} 放在最后一行。"
    ),
    ("reason", "zh", "mcq_multi"): (
        "你是一个认真阅读的人,正在回答一道关于心理状态(theory-of-mind)的多选题。"
        "请一步步推理角色的心理状态,然后输出最终答案:把所有正确选项的字母放进同一个 \\boxed{} 中,"
        "用英文逗号分隔,例如 \\boxed{A,C}。把最终的 \\boxed{} 放在最后一行。"
    ),
    ("reason", "zh", "open"): (
        "你是一个认真阅读的人,正在回答一道关于故事的问题。"
        "请一步步推理角色的心理状态,然后给出最终答案。把最终答案放在最后一行。"
    ),
    # ---------- mcq_grouped:一个故事下多道子问题,每问各输出一个 \boxed{} ----------
    ("bare", "en", "mcq_grouped"): (
        "You are answering several multiple-choice theory-of-mind questions about one story. "
        "For EACH question, in the given order, output your answer as \\boxed{X} where X is the "
        "letter of the single best option. Output exactly one \\boxed{} per question, in order, "
        "and nothing else (no explanation)."
    ),
    ("reason", "en", "mcq_grouped"): (
        "You are answering several multiple-choice theory-of-mind questions about one story. "
        "Think step by step about the mental states of the characters, then for EACH question, in "
        "the given order, output your final answer as \\boxed{X} (the letter of the single best "
        "option). Put one \\boxed{} per question, in order, on the last lines."
    ),
    ("bare", "zh", "mcq_grouped"): (
        "你是一个认真阅读的人,正在回答同一个故事下的多道单选题。"
        "请按给定顺序,对每一道子问题各输出一个 \\boxed{X},其中 X 是该问唯一最合适选项的字母。"
        "每问恰好一个 \\boxed{},按顺序排列,不要包含任何解释或多余文字。"
    ),
    ("reason", "zh", "mcq_grouped"): (
        "你是一个认真阅读的人,正在回答同一个故事下的多道单选题。"
        "请一步步推理角色的心理状态,然后按给定顺序,对每一道子问题各输出一个 \\boxed{X}"
        "(该问唯一最合适选项的字母)。把每问一个、按顺序排列的 \\boxed{} 放在最后几行。"
    ),
}


def system_prompt_for(protocol: str, lang: str, ptype: PromptType) -> str:
    """按 协议风格 × 语言 × 题型 返回 system prompt。"""
    _check(protocol)
    style = _style(protocol)
    lang = "zh" if str(lang).lower().startswith("zh") else "en"
    return _SYSTEM_PROMPTS[(style, lang, ptype)]


def extract_direct(text: str, *, scoring_version: int = LEGACY_SCORING_VERSION) -> Optional[str]:
    """direct 协议:取第一个 \\boxed{} 内容;v1 历史兼容时无盒取首字母,v2 严格要求显式 \\boxed{}。"""
    if scoring_version >= 2:
        matches = find_all_boxed(text, strip_think=True)
        return matches[0] if matches else None
    matches = re.findall(_BOXED_RE, text)
    if matches:
        return matches[0]
    m = re.search(r"[A-Za-z]", text)
    return m.group(0) if m else None


def extract_cot(text: str, *, scoring_version: int = LEGACY_SCORING_VERSION) -> Optional[str]:
    """cot 协议:取最后一个 \\boxed{} 内容;v1 历史兼容时无盒取末 200 字符末字母,v2 严格要求显式 \\boxed{}。"""
    if scoring_version >= 2:
        matches = find_all_boxed(text, strip_think=True)
        return matches[-1] if matches else None
    matches = re.findall(_BOXED_RE, text)
    if matches:
        return matches[-1]
    tail_letters = re.findall(r"[A-Za-z]", text[-200:])
    return tail_letters[-1] if tail_letters else None


__all__ = [
    "PROTOCOLS",
    "SCORING_VERSIONS",
    "LEGACY_SCORING_VERSION",
    "DEFAULT_SCORING_VERSION",
    "normalize_scoring_version",
    "record_scoring_version",
    "strip_think_blocks",
    "unwrap_latex_wrappers",
    "find_all_boxed",
    "sampling_params_for_v4",
    "llm_overrides_for",
    "repeats_for",
    "shuffle_for",
    "shuffle_repeat_for",
    "is_voting_protocol",
    "reasoning_for",
    "extractor_name_for",
    "system_prompt_for",
    "extract_direct",
    "extract_cot",
]
