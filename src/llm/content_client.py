"""
Content Client - 负责文本生成
"""

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from .client import LLMClient, LLMResponse
from .llm_utils import build_extra_body

# 日志已由基类 client.py 在模块导入时统一 basicConfig，这里不再重复配置。

_UNRESOLVED_ENV_RE = re.compile(r"\$\{[^}]+\}|\$[A-Za-z_]\w*")


def _validate_reasoning_effort(
    effort: Any,
    enable_thinking: Optional[bool],
) -> Optional[str]:
    if effort is None:
        return None
    if not isinstance(effort, str) or not effort.strip():
        raise ValueError("llm.reasoning_effort must be a non-empty string or null")
    normalized = effort.strip()
    if _UNRESOLVED_ENV_RE.search(normalized):
        raise ValueError(
            f"llm.reasoning_effort contains unresolved environment variable placeholder: {normalized!r}"
        )
    if enable_thinking is False and normalized.lower() != "none":
        raise ValueError("reasoning_effort conflicts with enable_thinking=false")
    return normalized


class ContentClient(LLMClient):
    """
    负责文本生成的 LLM 客户端

    提供:
    - generate(): 单次文本生成
    - batch_generate(): 批量并行文本生成
    """

    reasoning_effort: Optional[str] = None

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
        enable_thinking: Optional[bool] = False,
        max_workers: int = 32,
        system_prompt: str = "",
        timeout: float = 1200.0,
        reasoning_effort: Optional[str] = None,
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
        self.reasoning_effort = _validate_reasoning_effort(
            reasoning_effort, self.enable_thinking
        )

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ContentClient":
        client = super().from_config(config)
        client.reasoning_effort = _validate_reasoning_effort(
            config.get("reasoning_effort"), client.enable_thinking
        )
        return client

    def generate(
        self,
        prompt: str,
        max_retry: int = 5,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """Generate text from a single prompt with retry.

        Args:
            prompt: User prompt content
            max_retry: Maximum retry attempts
            system_prompt: 本次调用使用的 system prompt；为 None 时回退到 self.system_prompt
                （协议评测下按样本传不同的 system prompt）。

        Returns:
            LLMResponse with generated content, reasoning, and finish_reason
        """
        extra_body = build_extra_body(self.top_k, self.enable_thinking)

        if self.reasoning_effort is not None:
            # extra_body is merged into the JSON root even on older OpenAI SDKs.
            extra_body["reasoning_effort"] = self.reasoning_effort

        # 构建消息列表，如果配置了 system_prompt 则添加到开头
        messages = self._build_messages(prompt, system_prompt)

        request_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": self.timeout,
        }
        if self.max_tokens is not None:
            request_kwargs["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            request_kwargs["top_p"] = self.top_p
        if self.temperature is not None:
            request_kwargs["temperature"] = self.temperature
        if self.presence_penalty is not None:
            request_kwargs["presence_penalty"] = self.presence_penalty
        if extra_body:
            request_kwargs["extra_body"] = extra_body

        attempt = 0
        last_finish_reason: Optional[str] = None
        last_reasoning: str = ""
        while attempt < max_retry:
            try:
                start = time.time()

                response = self.client.chat.completions.create(**request_kwargs)

                latency = time.time() - start
                choice = response.choices[0]
                message = choice.message
                finish_reason = getattr(choice, "finish_reason", None)
                text = message.content or ""
                reasoning = self._extract_reasoning(message)
                # thinking 未显式关闭时，剥离内联 <think> 思考为 reasoning（与 StructureClient 对齐）
                if self.enable_thinking is not False:
                    text, reasoning = self._split_think_content(text, reasoning)
                last_finish_reason = finish_reason
                last_reasoning = reasoning
                if text.strip():
                    self._record_usage(response, latency, success=True)
                    return LLMResponse(
                        content=text,
                        reasoning=reasoning,
                        finish_reason=finish_reason,
                    )
                if finish_reason == "length":
                    # 推理耗尽 max_tokens 导致的空正文：保留 finish_reason="length" 直接返回，避免无意义重试
                    self._record_usage(response, latency, success=True)
                    return LLMResponse(
                        content=None,
                        reasoning=reasoning,
                        finish_reason=finish_reason,
                    )
                attempt += 1
                logging.warning(f"[ContentClient] generate attempt {attempt}/{max_retry} returned empty content")

            except Exception as e:
                if self._is_http_400_max_tokens_error(e):
                    next_tokens = self._next_fallback_max_tokens(request_kwargs.get("max_tokens"))
                    if next_tokens is not None:
                        logging.warning(
                            f"[ContentClient] HTTP 400 max_tokens error; "
                            f"stepping down max_tokens {request_kwargs.get('max_tokens')} -> {next_tokens}: {e}"
                        )
                        request_kwargs["max_tokens"] = next_tokens
                        continue
                attempt += 1
                logging.warning(f"[ContentClient] generate attempt {attempt}/{max_retry} failed: {e}")

        logging.error(f"[ContentClient] generate all {max_retry} attempts exhausted, returning None.")
        self._track_usage(success=False)
        return LLMResponse(content=None, reasoning=last_reasoning, finish_reason=last_finish_reason)

    def batch_generate(
        self,
        prompts: List[str],
        desc: str = "Generating",
        system_prompts: Optional[List[str]] = None,
    ) -> List[LLMResponse]:
        """Generate text from multiple prompts in parallel.

        Args:
            prompts: List of user prompts
            desc: Description for progress bar
            system_prompts: 与 prompts 等长、一一对应的 system prompt 列表；为 None 时
                所有调用回退到 self.system_prompt（协议评测下按样本传不同 system prompt）。

        Returns:
            List of LLMResponse
        """
        if system_prompts is not None and len(system_prompts) != len(prompts):
            raise ValueError(
                f"system_prompts length ({len(system_prompts)}) must match prompts length ({len(prompts)})"
            )

        with ThreadPoolExecutor(self.max_workers) as executor:
            if system_prompts is None:
                futures = [executor.submit(self.generate, p) for p in prompts]
            else:
                futures = [
                    executor.submit(self.generate, p, system_prompt=sp)
                    for p, sp in zip(prompts, system_prompts)
                ]

            results = []
            for future in tqdm(
                futures,
                total=len(futures),
                desc=desc,
                miniters=100,
            ):
                results.append(future.result())

            return results
