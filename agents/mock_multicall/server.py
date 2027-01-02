"""
多轮参考 agent —— 每样本调 2 次模型(模拟"先分析、再定答案"的两步智能体)。

与 agents/mock 的唯一区别:predict() 内部调 2 次模型。契约与 agents/mock 完全一致
(POST /predict),参赛方可任意语言重写。

模型访问:调 model 的连接信息(api_url/api_key/model_name,我们部署的统一后端)由框架随
每条 /predict 请求体的 `model` 字段下发;本服务只需监听 PORT。
"""

from __future__ import annotations

import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from openai import OpenAI

PORT = int(os.environ.get("PORT", "8100"))


def _model_client(model: Optional[Dict[str, Any]]) -> "OpenAI":
    """按请求体 `model` 字段构造 OpenAI 客户端(api_url/api_key 我们部署的统一后端)。"""
    model = model or {}
    return OpenAI(api_key=model.get("api_key", ""), base_url=model.get("api_url", ""), timeout=600.0)


def _render(sample: dict) -> str:
    """把结构化样本排成纯文本。选项字母由评测框架给定,必须原样使用。"""
    lines = [sample.get("story", ""), "", sample.get("question", "")]
    if sample.get("prompt_type") == "mcq_grouped":
        for i, sub in enumerate(sample.get("sub_questions") or [], start=1):
            lines.append("")
            lines.append(f"[Q{i}] {sub.get('question', '')}")
            for letter, text in (sub.get("options") or {}).items():
                lines.append(f"{letter}. {text}")
        return "\n".join(lines)
    options = sample.get("options")
    if options:
        lines.append("")
        lines.append("Options:")
        for letter, text in options.items():
            lines.append(f"{letter}. {text}")
    return "\n".join(lines)


def _extract_valid_letters(text: str, valid_set: set[str]) -> List[str]:
    upper_tokens = [
        ch for ch in re.findall(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", text)
        if not valid_set or ch in valid_set
    ]
    if upper_tokens:
        return upper_tokens
    return [
        ch.upper() for ch in re.findall(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", text)
        if not valid_set or ch.upper() in valid_set
    ]


def _postprocess(
    prediction: str,
    prompt_type: str,
    options: Optional[Dict[str, str]] = None,
    sub_questions: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """把模型自由文本收敛成契约要求的严格形态(单选 str / 多选与 grouped list[str] / open 非空 str)。"""
    text = (prediction or "").strip()
    if prompt_type == "open":
        return text or "(no answer)"

    if prompt_type == "mcq_grouped":
        parts = [p for p in re.split(r"[,;\s]+", text) if p]
        picked_grouped: List[str] = []
        for i, sub in enumerate(sub_questions or []):
            valid = list((sub.get("options") or {}).keys())
            valid_set = set(valid)
            letter = None
            if i < len(parts):
                part_letters = _extract_valid_letters(parts[i], valid_set)
                if part_letters:
                    letter = part_letters[0]
            if letter is None:
                seg_letters = _extract_valid_letters(text, valid_set)
                if i < len(seg_letters):
                    letter = seg_letters[i]
                elif seg_letters:
                    letter = seg_letters[0]
            picked_grouped.append(letter or (valid[0] if valid else "A"))
        if picked_grouped:
            return picked_grouped
        fallback = _extract_valid_letters(text, set())
        return fallback or ["A"]

    valid = list((options or {}).keys())
    valid_set = set(valid)
    letters: List[str] = []
    seen = set()
    for token in _extract_valid_letters(text, valid_set):
        if token not in seen:
            seen.add(token)
            letters.append(token)

    if prompt_type == "mcq_single":
        return letters[0] if letters else (valid[0] if valid else "A")

    if prompt_type == "mcq_multi":
        if not letters:
            letters = [valid[0]] if valid else ["A"]
        return sorted(set(letters))

    return text or "(no answer)"


def _error_response(sample_id: Any, code: str, retryable: bool, message: str = "") -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "retryable": retryable}
    if message:
        err["message"] = message[:200]
    return {"sample_id": sample_id, "error": err}


def predict(sample: dict) -> Any:
    """两步智能体:第 1 次调模型做分析,第 2 次带着分析定最终答案。

    这里每样本调 2 次模型,用于验证代理的 model_calls 累加(应为样本数 × 2)。
    """
    body = _render(sample)
    ptype = sample.get("prompt_type", "open")
    model = sample.get("model") or {}
    model_name = model.get("model_name", "")

    with _model_client(model) as client:
        # 第 1 次:让模型先分析角色心理状态(不下结论)。
        analysis = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": f"{body}\n\nBriefly analyze the characters' mental states. Do NOT give the final answer yet."},
            ],
            temperature=0.0,
            max_tokens=512,
            extra_body={"enable_thinking": False},
        ).choices[0].message.content or ""

        # 第 2 次:带着分析给最终答案。
        if ptype == "mcq_single":
            directive = "Now answer with only the letter of the single best option."
        elif ptype == "mcq_multi":
            directive = "Now answer with every correct option letter, comma-separated (e.g. A,C)."
        elif ptype == "mcq_grouped":
            directive = "Now for each question in order, answer with its option letter, comma-separated (e.g. A,B)."
        else:
            directive = "Now answer the question directly."

        final = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": body},
                {"role": "assistant", "content": analysis},
                {"role": "user", "content": directive},
            ],
            temperature=0.0,
            max_tokens=2048,
            extra_body={"enable_thinking": False},
        ).choices[0].message.content or ""

    return _postprocess(final, ptype, sample.get("options"), sample.get("sub_questions"))


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, obj: dict) -> None:
        payload = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, _error_response(None, "INVALID_REQUEST", False, "not found"))

    def do_POST(self):  # noqa: N802
        if self.path != "/predict":
            self._send_json(404, _error_response(None, "INVALID_REQUEST", False, "not found"))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0:
                raise ValueError("negative Content-Length")
        except ValueError:
            self._send_json(400, _error_response(None, "INVALID_REQUEST", False, "bad Content-Length"))
            return
        try:
            sample = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:  # noqa: BLE001
            self._send_json(400, _error_response(None, "INVALID_REQUEST", False, "bad json"))
            return
        if not isinstance(sample, dict) or not isinstance(sample.get("model"), (dict, type(None))):
            self._send_json(400, _error_response(None, "INVALID_REQUEST", False, "body must be a JSON object"))
            return
        sample_id = sample.get("sample_id")
        try:
            prediction = predict(sample)
        except Exception as error:  # noqa: BLE001 —— 调模型失败:MODEL_ERROR(可重试)
            self._send_json(502, _error_response(sample_id, "MODEL_ERROR", True, str(error)))
            return
        self._send_json(200, {"sample_id": sample_id, "prediction": prediction})

    def log_message(self, *args):  # 静音默认访问日志
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[mock-multicall-agent] listening on 0.0.0.0:{PORT} (model 凭证随每条请求下发)")
    server.serve_forever()
