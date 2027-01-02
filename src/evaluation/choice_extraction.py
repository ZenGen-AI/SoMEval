"""Conservative final-answer extraction using displayed options only."""

from __future__ import annotations

import re
import unicodedata

from .protocols import strip_think_blocks

_BOX = re.compile(
    r"\\(?:boxed|box|bbox)\s*\{([^{}]*)\}|<\s*boxed\s*>([^<>]*)<\s*/\s*boxed\s*>",
    re.I,
)
_WRAP_V1 = re.compile(
    r"\\(?:text|mathrm|mathbf|mathsf|textbf|textnormal|operatorname)\s*\{([^{}]*)\}"
)
_WRAP = re.compile(
    r"\\(?:text|mathrm|mathbf|mathsf|textbf|boldsymbol|bm|textit|mathit|textnormal|operatorname|rm|bf)\s*\{([^{}]*)\}"
)
_LABEL = re.compile(
    r"(?:(?:所以|因此|故|综上(?:所述)?)[, ]*)?"
    r"(?:(?:最终|最后|正确)?(?:答案|选项|选择|输出)(?:格式)?(?:应?是|应?为)?|应?选择?|我选"
    r"|(?:the\s+)?(?:final\s+)?answer(?:\s+is)?)\s*:?\s*",
    re.I,
)
_NEG_PREFIX_V1 = re.compile(
    r"(?:^|[\s,.;:!?，。；！？(（])(?:排除|不选|不是|并非|勿选|不要选|cannot\s+be|not|exclude|except)\s*$",
    re.I,
)
_NEG_PREFIX = re.compile(
    r"(?:(?:排除|不选|不是|并非|勿选|不要选)"
    r"|(?:^|[\s,.;:!?，。；！？(（])(?:cannot\s+be|not|exclude|except))\s*[:：]?\s*$",
    re.I,
)
_REFUSAL_V1 = re.compile(
    r"(?:i\s+decline|cannot\s+answer|can't\s+answer|unable\s+to\s+answer|无法回答|拒绝回答)",
    re.I,
)
_REFUSAL = re.compile(
    r"(?:i\s+decline|cannot\s+answer|can't\s+answer|unable\s+to\s+answer|\bno\s+answer\b|无法回答|拒绝回答)",
    re.I,
)
# 跨行前导句（lines[-2]）仅在整行本身就是短否定提示或独立拒答时才拦截紧随其后的独立 \boxed{}，
# 避免误伤长推理段落中对故事人物的描述（如"无法回答林指导的问题"、"拒绝回答战术问题"或选项 E 排除结论"→ 不是"）。
_PREV_NEG_LINE = re.compile(
    r"^(?:(?:所以|因此|故|综上(?:所述)?)[,，\s]*)?"
    r"(?:(?:最终|最后|正确)?(?:答案|选项|选择)?(?:绝对|肯定|一定)?)?"
    r"(?:排除|不选|不是|并非|勿选|不要选"
    r"|(?:the\s+)?(?:final\s+)?answer\s+is\s+not|cannot\s+be|not|exclude|except)\s*[:：]?\s*$",
    re.I,
)
_PREV_REFUSAL_LINE = re.compile(
    r"^(?:(?:抱歉|对不起|很抱歉|sorry|apologies)[,，!！\s]*)?"
    r"(?:我|本模型|i\s+)?"
    r"(?:无法回答|拒绝回答|不能回答|decline(?:\s+to\s+answer)?|cannot\s+answer|can't\s+answer|unable\s+to\s+answer|no\s+answer)"
    r"(?:此问题|该问题|这个问题|本题|\s+this\s+question|\s+the\s+question)?\s*[:：。.!！]*$",
    re.I,
)
_TOKEN = re.compile(
    r"[A-Za-z](?:[A-Za-z]|\s*(?:[,、;和及与&/]|以及)\s*[A-Za-z]|\s+[A-Za-z])*"
)
_SEP_BETWEEN_BOXES_V1 = re.compile(r"(?:[\s,、;和及与&/]|以及)*")
_SEP_BETWEEN_BOXES = re.compile(
    r"(?:[\s,、;和及与&/*$\x60]|以及|\band\b|\\[()\[\]&])*",
    re.I,
)
_TRAIL = re.compile(r"(?:[。.!\s*$\x60]|\\[\])])+$")
_OPEN = re.compile(r"(?:[ \t*$\x60>]|\\[([])+$")
_TAIL_WRAP = re.compile(r"^(?:[\s*$\x60]|\\[\])])*")
_LEAD = re.compile(r"^(?:[ *$\x60>#\-]|\\[([])+")
_DOUBLE_BRACE_BOX = re.compile(r"(\\(?:boxed|box|bbox)\s*\{)\s*\{([^{}]*)\}\s*(\})", re.I)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def _unwrap_latex_v1(text: str) -> str:
    for _ in range(5):
        text, count = _WRAP_V1.subn(r"\1", text)
        if not count:
            break
    return text


def _unwrap_latex(text: str) -> str:
    """Unwrap common nested LaTeX formatting without treating command names as answers."""
    for _ in range(6):
        text, c1 = _WRAP.subn(r"\1", text)
        text, c2 = _DOUBLE_BRACE_BOX.subn(r"\1\2\3", text)
        if not c1 and not c2:
            break
    return text


def _clean_bold_colon(text: str) -> str:
    return re.sub(r"\*+\s*:", ":", text)


def _has_box_prefix_v1(line: str) -> bool:
    cleaned = _LEAD.sub("", _TRAIL.sub("", _unwrap_latex_v1(line)).strip()).strip()
    match = _BOX.search(cleaned)
    if not match:
        return False
    return bool(_OPEN.sub("", cleaned[: match.start()]).strip())


def _has_box_prefix(line: str) -> bool:
    cleaned = _LEAD.sub("", _TRAIL.sub("", _unwrap_latex(line)).strip()).strip()
    match = _BOX.search(cleaned)
    if not match:
        return False
    return bool(_OPEN.sub("", cleaned[: match.start()]).strip())


def _parse_line_v1(
    line: str,
    options: dict[str, str],
    allow_text: bool,
    *,
    require_label_prefix: bool = False,
) -> list[str] | None:
    """Frozen 07d5950 v1 line parser for exact historical scoring reproducibility."""
    line = _TRAIL.sub("", _unwrap_latex_v1(line)).strip()
    line = _LEAD.sub("", line).strip()
    boxes = list(_BOX.finditer(line))
    if boxes:
        prefix = _OPEN.sub("", line[: boxes[0].start()]).strip()
        if prefix:
            if _NEG_PREFIX_V1.search(prefix):
                return None
            if require_label_prefix and not _LABEL.fullmatch(_clean_bold_colon(prefix)):
                return None
        for first, second in zip(boxes, boxes[1:]):
            if not _SEP_BETWEEN_BOXES_V1.fullmatch(line[first.end() : second.start()]):
                return None
        parts = [(box[1] if box[1] is not None else box[2]).strip() for box in boxes]
        tail = line[boxes[-1].end() :].strip()
    else:
        cleaned = _clean_bold_colon(line)
        label = _LABEL.match(cleaned)
        parts = [cleaned[label.end() :].strip() if label else cleaned]
        tail = ""

    letters: list[str] = []
    for part in parts:
        part = re.sub(r"\\(?:,|;|quad\b|qquad\b)", " ", part).strip()
        if not part:
            return None
        if allow_text:
            matches = [key for key, value in options.items() if _norm(value) == part]
            if len(matches) == 1:
                letters.append(matches[0])
                continue
        if not _TOKEN.fullmatch(part):
            return None
        if re.search("[a-z][a-z]", part) or (not boxes and re.search("[A-Za-z]{2}", part)):
            return None
        letters.extend(re.findall("[A-Z]", part.upper()))
    if not letters or not set(letters).issubset(options):
        return None
    if tail:
        clean_tail = re.sub(r"^\(([^()]+)\)$", r"\1", tail).strip()
        if len(letters) != 1 or _norm(options[letters[0]]) != clean_tail:
            return None
    return letters


def _extract_choices_v1(
    text: str,
    options: dict[str, str],
    *,
    multiple: bool,
    allow_text: bool = False,
    prefer_first: bool = False,
) -> str | list[str] | None:
    """Frozen 07d5950 v1 extractor for historical scoring_version=1 regrading."""
    normalized = _unwrap_latex_v1(_norm(text))
    normalized = _BOX.sub(lambda match: " ".join(match[0].splitlines()), normalized)
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    while lines and lines[-1] in (r"\]", r"\)", "$$", "$", "\x60" * 3, "---", "***"):
        lines.pop()
    if not lines or not options:
        return None

    if prefer_first:
        boxed_indices = [idx for idx, line in enumerate(lines) if _BOX.search(line)]
        if boxed_indices:
            first_idx = boxed_indices[0]
            if first_idx < len(lines) - 1 and _REFUSAL_V1.search(lines[-1]):
                return None
            letters = _parse_line_v1(lines[first_idx], options, allow_text)
            if first_idx > 0 and letters and not _has_box_prefix_v1(lines[first_idx]):
                prior = _parse_line_v1(lines[first_idx - 1], options, allow_text)
                if prior and set(prior) != set(letters):
                    return None
            return _finalize(letters, multiple)

    last = lines[-1]
    if _BOX.search(last):
        letters = _parse_line_v1(last, options, allow_text)
        if len(lines) > 1 and letters and not _has_box_prefix_v1(last):
            prior = _parse_line_v1(lines[-2], options, allow_text)
            if prior and set(prior) != set(letters):
                return None
        return _finalize(letters, multiple)

    if _REFUSAL_V1.search(last):
        return None

    last_letters = _parse_line_v1(last, options, allow_text)

    if len(lines) > 1 and _BOX.search(lines[0]) and not any(_BOX.search(line) for line in lines[1:]):
        first_letters = _parse_line_v1(lines[0], options, allow_text, require_label_prefix=True)
        if first_letters:
            if last_letters and set(last_letters) != set(first_letters):
                return None
            return _finalize(first_letters, multiple)

    if not last_letters:
        return None
    if len(lines) > 1 and not _LABEL.match(_clean_bold_colon(_LEAD.sub("", last))):
        prior = _parse_line_v1(lines[-2], options, allow_text)
        if prior and set(prior) != set(last_letters):
            return None
    return _finalize(last_letters, multiple)


def _parse_line(
    line: str,
    options: dict[str, str],
    allow_text: bool,
    *,
    require_label_prefix: bool = False,
) -> list[str] | None:
    line = _TRAIL.sub("", _unwrap_latex(line)).strip()
    line = _LEAD.sub("", line).strip()
    boxes = list(_BOX.finditer(line))
    if boxes:
        prefix = _OPEN.sub("", line[: boxes[0].start()]).strip()
        if prefix:
            if _NEG_PREFIX.search(prefix) or _REFUSAL.search(prefix):
                return None
            if require_label_prefix and not _LABEL.fullmatch(_clean_bold_colon(prefix)):
                return None
        for first, second in zip(boxes, boxes[1:]):
            if not _SEP_BETWEEN_BOXES.fullmatch(line[first.end() : second.start()]):
                return None
        parts = [(box[1] if box[1] is not None else box[2]).strip() for box in boxes]
        tail = _TAIL_WRAP.sub("", line[boxes[-1].end() :]).strip()
    else:
        if _REFUSAL.search(line):
            return None
        cleaned = _clean_bold_colon(line)
        label = _LABEL.match(cleaned)
        raw_part = cleaned[label.end() :].strip() if label else cleaned
        raw_part = _TRAIL.sub("", _LEAD.sub("", raw_part)).strip()
        parts = [raw_part]
        tail = ""

    letters: list[str] = []
    for part in parts:
        part = part.replace(r"\&", "&")
        part = re.sub(r"\\(?:,|;|quad\b|qquad\b)", " ", part).strip()
        if boxes:
            # 去除盒内良性外括号/尾句点（如 \boxed{(A)}、\boxed{A.}）并支持 "A and E"
            part = re.sub(r"^\(\s*([^()]+?)\s*\)$", r"\1", part).strip()
            part = re.sub(r"[.。]+$", "", part).strip()
            part = re.sub(r"\s+\band\b\s+", ", ", part, flags=re.I)
        if not part:
            return None
        if allow_text:
            # The yes/no/unknown labels are shuffled. Match only a unique option.
            matches = [key for key, value in options.items() if _norm(value) == part]
            if len(matches) == 1:
                letters.append(matches[0])
                continue
        if not _TOKEN.fullmatch(part):
            return None
        # Do not collect letters from prose (including 2-letter words like "Be"/"Ad").
        # Only allow compact all-uppercase "AC" inside a box.
        if re.search(r"[A-Za-z][a-z]|[a-z][A-Za-z]", part) or (not boxes and re.search("[A-Za-z]{2}", part)):
            return None
        letters.extend(re.findall("[A-Z]", part.upper()))
    if not letters or not set(letters).issubset(options):
        return None
    if tail:
        clean_tail = re.sub(r"^\(([^()]+)\)$", r"\1", tail).strip()
        if len(letters) != 1 or _norm(options[letters[0]]) != clean_tail:
            return None
    return letters


def _is_prev_line_neg_or_refusal(prev_line: str) -> bool:
    cleaned = _LEAD.sub("", _TRAIL.sub("", _unwrap_latex(prev_line)).strip()).strip()
    cleaned = _clean_bold_colon(cleaned)
    return bool(_PREV_NEG_LINE.fullmatch(cleaned) or _PREV_REFUSAL_LINE.fullmatch(cleaned))


def _finalize(letters: list[str] | None, multiple: bool) -> str | list[str] | None:
    if not letters or (not multiple and len(letters) != 1):
        return None
    return sorted(set(letters)) if multiple else letters[0]


def extract_choices(
    text: str,
    options: dict[str, str],
    *,
    multiple: bool,
    allow_text: bool = False,
    prefer_first: bool = False,
    scoring_version: int = 2,
) -> str | list[str] | None:
    """Accept an explicit final answer, rejecting ambiguous or out-of-range choices.

    scoring_version=1 freezes the exact 07d5950 extraction behavior for historical regrading;
    scoring_version=2 applies hardened think-stripping, refusal/negation checks, and wrapper support.
    """
    if scoring_version < 2:
        return _extract_choices_v1(
            text,
            options,
            multiple=multiple,
            allow_text=allow_text,
            prefer_first=prefer_first,
        )

    # Strip any unstripped <think>...</think> reasoning blocks before inspecting boxes/lines.
    stripped = strip_think_blocks(text or "")
    # Unwrap nested LaTeX before collapsing multiline boxes so \boxed{\n\text{A}\n} stays intact.
    normalized = _unwrap_latex(_norm(stripped))
    normalized = _BOX.sub(lambda match: " ".join(match[0].splitlines()), normalized)
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    while lines and lines[-1] in (r"\]", r"\)", "$$", "$", "\x60" * 3, "---", "***"):
        lines.pop()
    if not lines or not options:
        return None

    if prefer_first:
        boxed_indices = [idx for idx, line in enumerate(lines) if _BOX.search(line)]
        if boxed_indices:
            first_idx = boxed_indices[0]
            if first_idx < len(lines) - 1 and _REFUSAL.search(lines[-1]):
                return None
            letters = _parse_line(lines[first_idx], options, allow_text)
            if first_idx > 0 and letters and not _has_box_prefix(lines[first_idx]):
                prev_line = lines[first_idx - 1]
                if _is_prev_line_neg_or_refusal(prev_line):
                    return None
                prior = _parse_line(prev_line, options, allow_text)
                if prior and set(prior) != set(letters):
                    return None
            return _finalize(letters, multiple)

    last = lines[-1]
    if _BOX.search(last):
        letters = _parse_line(last, options, allow_text)
        if len(lines) > 1 and letters and not _has_box_prefix(last):
            prev_line = lines[-2]
            if _is_prev_line_neg_or_refusal(prev_line):
                return None
            prior = _parse_line(prev_line, options, allow_text)
            if prior and set(prior) != set(letters):
                return None
        return _finalize(letters, multiple)

    if _REFUSAL.search(last):
        return None

    last_letters = _parse_line(last, options, allow_text)

    # Support answer-first responses where line 0 is a standalone/labelled box and no later box exists.
    if len(lines) > 1 and _BOX.search(lines[0]) and not any(_BOX.search(line) for line in lines[1:]):
        first_letters = _parse_line(lines[0], options, allow_text, require_label_prefix=True)
        if first_letters:
            if last_letters and set(last_letters) != set(first_letters):
                return None
            return _finalize(first_letters, multiple)

    if not last_letters:
        return None
    if len(lines) > 1 and not _LABEL.match(_clean_bold_colon(_LEAD.sub("", last))):
        prior = _parse_line(lines[-2], options, allow_text)
        if prior and set(prior) != set(last_letters):
            return None
    return _finalize(last_letters, multiple)
