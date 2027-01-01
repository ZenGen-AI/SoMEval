"""Conservative final-answer extraction using displayed options only."""

from __future__ import annotations

import re
import unicodedata

_BOX = re.compile(r"\\(?:boxed|box|bbox)\s*\{([^{}]*)\}|<\s*boxed\s*>([^<>]*)<\s*/\s*boxed\s*>", re.I)
_WRAP = re.compile(r"\\(?:text|mathrm|mathbf|mathsf|textbf|textnormal|operatorname)\s*\{([^{}]*)\}")
_LABEL = re.compile(
    r"(?:(?:所以|因此|故)[, ]*)?(?:(?:最终|最后)?答案(?:是|为)?|应选|我选|选择"
    r"|(?:final\s+)?answer(?:\s+is)?)\s*:?\s*",
    re.I,
)
_TOKEN = re.compile(r"[A-Za-z](?:[A-Za-z]|\s*[,、;和及&]\s*[A-Za-z]|\s+[A-Za-z])*")
_TRAIL = re.compile(r"(?:[。.!\s*$\x60]|\\[\])])+$")
_OPEN = re.compile(r"(?:[ \t*$\x60]|\\[([])+$")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def _parse_line(line: str, options: dict[str, str], allow_text: bool) -> list[str] | None:
    # Unwrap common nested LaTeX formatting without treating command names as answers.
    for _ in range(5):
        line, count = _WRAP.subn(r"\1", line)
        if not count:
            break
    line = _TRAIL.sub("", line).strip()
    line = re.sub(r"^(?:[ *$\x60]|\\[([])+", "", line)
    boxes = list(_BOX.finditer(line))
    if boxes:
        prefix = _OPEN.sub("", line[:boxes[0].start()]).strip()
        if prefix and not (_LABEL.fullmatch(prefix) or
                           re.search(r"(?:[。!?]|(?:最终答案|是|为|一行):)$", prefix)):
            return None
        for first, second in zip(boxes, boxes[1:]):
            if not re.fullmatch(r"[\s,、;和及&]*", line[first.end():second.start()]):
                return None
        parts = [(box[1] if box[1] is not None else box[2]).strip() for box in boxes]
        tail = line[boxes[-1].end():].strip()
    else:
        label = _LABEL.match(line)
        parts = [line[label.end():].strip() if label else line]
        tail = ""

    letters = []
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
    if tail and (len(letters) != 1 or _norm(options[letters[0]]) != tail):
        return None
    return letters


def extract_choices(
    text: str, options: dict[str, str], *, multiple: bool, allow_text: bool = False
) -> str | list[str] | None:
    """Accept an explicit final answer, rejecting ambiguous or out-of-range choices."""
    normalized = _norm(text)
    # Keep line boundaries outside boxes, including consecutive conflicting answers.
    normalized = _BOX.sub(lambda match: " ".join(match[0].splitlines()), normalized)
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    while lines and lines[-1] in (r"\]", r"\)", "$$", "$", "\x60" * 3):
        lines.pop()
    if not lines or not options:
        return None
    last = lines.pop()
    letters = _parse_line(last, options, allow_text)
    if not letters or (not multiple and len(letters) != 1):
        return None
    if lines and not _LABEL.match(last):
        prior = _parse_line(lines[-1], options, allow_text)
        if prior and set(prior) != set(letters):
            return None
    return sorted(set(letters)) if multiple else letters[0]
