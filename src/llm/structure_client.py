"""
Structure Client - 负责结构化对象生成
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel
from tqdm import tqdm


class _ProbeSchema(BaseModel):
    ok: bool


from .client import LLMClient, LLMResponse  # noqa: E402
from .llm_utils import build_extra_body, extract_json, format_schema_for_prompt  # noqa: E402

_VALID_MODES = ("auto", "parse", "create")


def _schema_has_open_dict(schema_node: Any) -> bool:
    """检测 JSON Schema 是否包含开放 Dict（additionalProperties 非 false），OpenAI strict parse 会拒绝。"""
    if isinstance(schema_node, dict):
        if "additionalProperties" in schema_node and schema_node["additionalProperties"] is not False:
            return True
        if schema_node.get("type") == "object" and "properties" not in schema_node:
            return True
        return any(_schema_has_open_dict(v) for v in schema_node.values())
    if isinstance(schema_node, list):
        return any(_schema_has_open_dict(item) for item in schema_node)
    return False


class StructureClient(LLMClient):
    """
    负责结构化对象生成的 LLM 客户端

    提供:
    - generate_structure(): 单次结构化输出
    - batch_generate_structure(): 批量并行结构化输出

    支持两种模式：
    1. parse 模式：chat.completions.parse() - 直接返回 Pydantic 对象
    2. create 模式：chat.completions.create() + prompt schema 引导 + JSON 提取验证
    """

    def __init__(
        self,
        model_name: str,
        api_key: str,
        api_url: str,
        temperature: Optional[float] = 0.6,
        max_tokens: Optional[int] = 32768,
        top_p: Optional[float] = 0.95,
        top_k: Optional[int] = 20,
        presence_penalty: Optional[float] = 2,
        enable_thinking: Optional[bool] = True,
        max_workers: int = 32,
        system_prompt: str = "",
        timeout: float = 1200.0,
    ):
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            api_url=api_url,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            enable_thinking=enable_thinking,
            max_workers=max_workers,
            system_prompt=system_prompt,
            timeout=timeout,
        )
        self._use_parse_mode: Optional[bool] = None  # None: 未检测, True: parse, False: create
        self._parse_mode_by_schema: Dict[Type[BaseModel], bool] = {}

    def _build_request_kwargs(
        self,
        messages: list,
        extra_body: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": self.timeout if timeout is None else timeout,
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.presence_penalty is not None:
            kwargs["presence_penalty"] = self.presence_penalty
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    def _generate_with_parse_with_status(
        self,
        prompt: str,
        response_object: Type[BaseModel],
        max_retry: int = 5,
        timeout: Optional[float] = None,
    ) -> tuple[LLMResponse, bool]:
        """使用 parse API 的原生结构化输出，同时返回是否命中明确的 schema/端点不支持错误。"""
        extra_body = build_extra_body(self.top_k, self.enable_thinking)
        messages = self._build_messages(prompt)
        request_kwargs = self._build_request_kwargs(messages, extra_body, timeout=timeout)

        attempt = 0
        saw_unsupported = False
        while attempt < max_retry:
            try:
                start = time.time()
                response = self.client.chat.completions.parse(
                    response_format=response_object,
                    **request_kwargs,
                )
                latency = time.time() - start
                choice = response.choices[0]
                message = choice.message
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason == "length":
                    raise ValueError("Structured parse output truncated (finish_reason='length')")
                result = message.parsed
                if result is None:
                    raise ValueError("Structured parse returned None (refusal or unparsed output)")
                reasoning = self._extract_reasoning(message)
                self._record_usage(response, latency, success=True)
                return LLMResponse(content=result, reasoning=reasoning, finish_reason=finish_reason), False

            except Exception as e:
                if self._is_http_400_max_tokens_error(e):
                    next_tokens = self._next_fallback_max_tokens(request_kwargs.get("max_tokens"))
                    if next_tokens is not None:
                        logging.warning(
                            f"[StructureClient] parse mode HTTP 400 max_tokens error; "
                            f"stepping down max_tokens {request_kwargs.get('max_tokens')} -> {next_tokens}: {e}"
                        )
                        request_kwargs["max_tokens"] = next_tokens
                        continue
                if self._is_parse_unsupported_error(e):
                    saw_unsupported = True
                attempt += 1
                logging.warning(f"[StructureClient] parse mode attempt {attempt}/{max_retry} failed: {type(e).__name__}: {e}")

        logging.error(f"[StructureClient] parse mode all {max_retry} attempts exhausted")
        self._track_usage(success=False)
        return LLMResponse(content=None, reasoning=""), saw_unsupported

    def _generate_with_parse(
        self,
        prompt: str,
        response_object: Type[BaseModel],
        max_retry: int = 5,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        """使用 parse API 的原生结构化输出。"""
        res, _ = self._generate_with_parse_with_status(
            prompt, response_object, max_retry=max_retry, timeout=timeout
        )
        return res

    def _generate_with_create(
        self,
        prompt: str,
        response_object: Type[BaseModel],
        max_retry: int = 5,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        """降级模式：prompt schema 引导 + JSON 提取 + Pydantic 验证。"""
        schema_desc = format_schema_for_prompt(response_object)
        enhanced_prompt = f"""{prompt}

---
Response Format:
{schema_desc}

IMPORTANT: Respond with a valid JSON object that matches the schema above.
Output ONLY the JSON object, no additional text or markdown formatting."""

        extra_body = build_extra_body(self.top_k, self.enable_thinking)
        messages = self._build_messages(enhanced_prompt)
        request_kwargs = self._build_request_kwargs(messages, extra_body, timeout=timeout)

        attempt = 0
        while attempt < max_retry:
            try:
                start = time.time()
                response = self.client.chat.completions.create(**request_kwargs)

                latency = time.time() - start
                choice = response.choices[0]
                message = choice.message
                content = message.content or ""
                reasoning = self._extract_reasoning(message)
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason == "length":
                    raise ValueError("Structured create output truncated (finish_reason='length')")
                # thinking 未显式关闭时，先把内联 <think> 思考剥离为 reasoning，
                # 同时避免思考文本里的花括号污染后续 JSON 提取
                if self.enable_thinking is not False:
                    content, reasoning = self._split_think_content(content, reasoning)
                json_data = extract_json(content)
                if json_data is None:
                    raise ValueError("Failed to extract valid JSON")

                result = response_object.model_validate(json_data)
                self._record_usage(response, latency, success=True)
                return LLMResponse(content=result, reasoning=reasoning, finish_reason=finish_reason)

            except Exception as e:
                if self._is_http_400_max_tokens_error(e):
                    next_tokens = self._next_fallback_max_tokens(request_kwargs.get("max_tokens"))
                    if next_tokens is not None:
                        logging.warning(
                            f"[StructureClient] create mode HTTP 400 max_tokens error; "
                            f"stepping down max_tokens {request_kwargs.get('max_tokens')} -> {next_tokens}: {e}"
                        )
                        request_kwargs["max_tokens"] = next_tokens
                        continue
                attempt += 1
                logging.warning(f"[StructureClient] create mode attempt {attempt}/{max_retry} failed: {type(e).__name__}: {e}")

        logging.error(f"[StructureClient] create mode all {max_retry} attempts exhausted")
        self._track_usage(success=False)
        return LLMResponse(content=None, reasoning="")

    @staticmethod
    def _is_parse_unsupported_error(exc: Exception) -> bool:
        """区分明确的 schema/端点不支持错误与瞬时网络/限流故障，避免瞬时错误永久降级。"""
        status = getattr(exc, "status_code", None)
        if status in (400, 404, 422, 501):
            return True
        if isinstance(exc, NotImplementedError):
            return True
        msg = str(exc).lower()
        return any(
            kw in msg
            for kw in (
                "response_format",
                "json_schema",
                "structured output",
                "additionalproperties",
                "not supported",
                "unsupported",
                "strict",
            )
        )

    def _can_use_parse_for_schema(self, response_object: Type[BaseModel]) -> Optional[bool]:
        with self._lock:
            if response_object in self._parse_mode_by_schema:
                return self._parse_mode_by_schema[response_object]
            if _schema_has_open_dict(response_object.model_json_schema()):
                self._parse_mode_by_schema[response_object] = False
                return False
            return self._use_parse_mode

    def generate_structure(
        self,
        prompt: str,
        response_object: Type[BaseModel],
        max_retry: int = 5,
        mode: str = "auto",
    ) -> LLMResponse:
        """调用 LLM，返回 Pydantic 对象（自动适配不同模型与 schema）。"""
        if mode not in _VALID_MODES:
            raise ValueError(f"Unknown structure mode: {mode!r}; expected one of {_VALID_MODES}")
        if mode == "create":
            return self._generate_with_create(prompt, response_object, max_retry)
        if mode == "parse":
            return self._generate_with_parse(prompt, response_object, max_retry)

        use_parse = self._can_use_parse_for_schema(response_object)
        if use_parse is False:
            return self._generate_with_create(prompt, response_object, max_retry)

        # 未检测或曾成功过：尝试 parse，失败则自动回退 create；
        # 仅在明确命中 schema/端点不支持错误时缓存当前 schema 为 False，避免瞬时网络错误导致永久降级。
        probe_retries = 1 if use_parse is None else max_retry
        res, saw_unsupported = self._generate_with_parse_with_status(
            prompt, response_object, max_retry=probe_retries
        )
        if res.content is not None:
            with self._lock:
                self._parse_mode_by_schema[response_object] = True
                if self._use_parse_mode is None:
                    self._use_parse_mode = True
            return res

        if saw_unsupported:
            logging.warning(
                "[StructureClient] parse mode unsupported for %s in auto mode; caching create fallback.",
                response_object.__name__,
            )
            with self._lock:
                self._parse_mode_by_schema[response_object] = False
        else:
            logging.warning(
                "[StructureClient] parse mode failed transiently for %s in auto mode; "
                "falling back to create mode for this call without caching.",
                response_object.__name__,
            )
        return self._generate_with_create(prompt, response_object, max_retry)

    def batch_generate_structure(
        self,
        prompts: List[str],
        response_object: Type[BaseModel],
        mode: str = "auto",
        desc: str = "Judging",
    ) -> List[Any]:
        """批量调用 LLM，返回 Pydantic 对象列表。"""
        if mode not in _VALID_MODES:
            raise ValueError(f"Unknown structure mode: {mode!r}; expected one of {_VALID_MODES}")
        if not prompts:
            return []

        if mode == "auto":
            cached = self._can_use_parse_for_schema(response_object)
            if cached is None:
                logging.info("[StructureClient] Testing parse mode for %s...", response_object.__name__)
                probe_prompt = 'Reply with {"ok": true}.'
                probe_result, saw_unsupported = self._generate_with_parse_with_status(
                    probe_prompt, _ProbeSchema, max_retry=1, timeout=self.timeout
                )
                with self._lock:
                    if probe_result.content is not None:
                        self._use_parse_mode = True
                        self._parse_mode_by_schema[response_object] = True
                        logging.info("[StructureClient] Parse mode works, using it for %s", response_object.__name__)
                    elif saw_unsupported:
                        self._use_parse_mode = False
                        self._parse_mode_by_schema[response_object] = False
                        logging.warning(
                            "[StructureClient] Parse mode unsupported, switching to create mode for all requests"
                        )
                    else:
                        logging.warning(
                            "[StructureClient] Parse probe failed transiently; keeping auto detection for requests"
                        )

        results = []
        with ThreadPoolExecutor(self.max_workers) as executor:
            futures = [
                executor.submit(self.generate_structure, p, response_object, 5, mode)
                for p in prompts
            ]

            for future in tqdm(
                futures,
                total=len(futures),
                desc=desc,
            ):
                results.append(future.result())
        return results
