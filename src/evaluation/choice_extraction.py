"""Conservative final-answer extraction using displayed options only."""

from __future__ import annotations

import re
import unicodedata

_BOX = re.compile(
    r"\\(?:boxed|box|bbox)\s*\{([^{}]*)\}|<\s*boxed\s*>([^<>]*)<\s*/\s*boxed\s*>",
    re.I,
)
_WRAP = re.compile(
    r"\\(?:text|mathrm|mathbf|mathsf|textbf|textnormal|operatorname)\s*\{([^{}]*)\}"
)
_LABEL = re.compile(
    r"(?:(?:所以|因此|故|综上(?:所述)?)[, ]*)?"
    r"(?:(?:最终|最后|正确)?(?:答案|选项|选择|输出)(?:格式)?(?:应?是|应?为)?|应?选择?|我选"
    r"|(?:the\s+)?(?:final\s+)?answer(?:\s+is)?)\s*:?\s*",
    re.I,
)
_NEG_PREFIX = re.compile(
    r"(?:^|[\s,.;:!?，。；！？(（])(?:排除|不选|不是|并非|勿选|不要选|cannot\s+be|not|exclude|except)\s*$",
    re.I,
)
_REFUSAL = re.compile(
    r"(?:i\s+decline|cannot\s+answer|can't\s+answer|unable\s+to\s+answer|无法回答|拒绝回答)",
    re.I,
)
_TOKEN = re.compile(
    r"[A-Za-z](?:[A-Za-z]|\s*(?:[,、;和及与&/]|以及)\s*[A-Za-z]|\s+[A-Za-z])*"
)
_SEP_BETWEEN_BOXES = re.compile(r"(?:[\s,、;和及与&/]|以及)*")
_TRAIL = re.compile(r"(?:[。.!\s*$\x60]|\\[\])])+$")
_OPEN = re.compile(r"(?:[ \t*$\x60>]|\\[([])+$")
_LEAD = re.compile(r"^(?:[ *$\x60>#\-]|\\[([])+")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def _unwrap_latex(text: str) -> str:
    """Unwrap common nested LaTeX formatting without treating command names as answers."""
    for _ in range(5):
        text, count = _WRAP.subn(r"\1", text)
        if not count:
            break
    return text


def _clean_bold_colon(text: str) -> str:
    return re.sub(r"\*+\s*:", ":", text)


def _has_box_prefix(line: str) -> bool:
    cleaned = _LEAD.sub("", _TRAIL.sub("", _unwrap_latex(line)).strip()).strip()
    match = _BOX.search(cleaned)
    if not match:
        return False
    return bool(_OPEN.sub("", cleaned[: match.start()]).strip())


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
            if _NEG_PREFIX.search(prefix):
                return None
            if require_label_prefix and not _LABEL.fullmatch(_clean_bold_colon(prefix)):
                return None
        for first, second in zip(boxes, boxes[1:]):
            if not _SEP_BETWEEN_BOXES.fullmatch(line[first.end() : second.start()]):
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
            # The yes/no/unknown labels are shuffled. Match only a unique option.
            matches = [key for key, value in options.items() if _norm(value) == part]
            if len(matches) == 1:
                letters.append(matches[0])
                continue
        if not _TOKEN.fullmatch(part):
            return None
        # Do not collect letters from prose. Only allow compact "AC" inside a box.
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
) -> str | list[str] | None:
    """Accept an explicit final answer, rejecting ambiguous or out-of-range choices."""
    # Unwrap nested LaTeX before collapsing multiline boxes so \boxed{\n\text{A}\n} stays intact.
    normalized = _unwrap_latex(_norm(text))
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
                prior = _parse_line(lines[first_idx - 1], options, allow_text)
                if prior and set(prior) != set(letters):
                    return None
            return _finalize(letters, multiple)

    last = lines[-1]
    if _BOX.search(last):
        letters = _parse_line(last, options, allow_text)
        if len(lines) > 1 and letters and not _has_box_prefix(last):
            prior = _parse_line(lines[-2], options, allow_text)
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
