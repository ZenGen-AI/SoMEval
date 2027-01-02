"""
Agent Client - 黑盒智能体评测后端

参赛方托管一个远程 HTTP 服务(内部代码自写、可多轮/多次调 model),我们逐条把结构化样本
POST 到其 /predict,收回一条预测。调用 model 用的凭证(api_url/api_key/model_name,均为我们
部署的统一后端)随每条请求体的 `model` 字段下发,agent 直接拿去调模型 —— 不再有本地代理中转。

契约(权威定义在 src/evaluation/agent_contract.py + docs/agent_schema/*.json,说明见
docs/agent_eval.md):
- 请求:{sample_id, prompt_type, lang, story, question, options?/sub_questions?, model}
  · options 由 build_option_bundle 生成(带 shuffle);correct_letters 绝不下发。
  · model:{api_url, api_key, model_name},我们部署的统一后端,供 agent 调模型。
  · 调用 agent 端点本身用 Authorization: Bearer <agent.api_key>(配了才带)。
- 响应:{sample_id, prediction} 或 {sample_id, error}
  · prediction 严格单一格式:mcq_single→"A";mcq_multi→["A","C"](升序去重);
    mcq_grouped→["A","B"];open→非空字符串。违约按答错处理并计入 format_violation。
  · error:{code, retryable, message?}。retryable=true 的错误 + 网络层错误 → 退避重试;
    重试耗尽 / 不可重试 → content=None(judge 判 content_none)。

签名对齐 ContentClient.batch_generate(prompts, desc, system_prompts),额外接一个与 prompts
等长的 payloads(结构化样本);agent 只吃 payloads,prompts(渲染文本)仅作兜底/调试。
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from src.evaluation import agent_contract as contract

from .client import LLMResponse, LLMUsage


class AgentClient:
    """把评测样本 POST 给参赛 agent 的 HTTP 服务,收回预测。"""

    def __init__(
        self,
        base_url: str,
        predict_path: str = "/predict",
        api_key: str = "",
        model_credentials: Optional[Dict[str, Any]] = None,
        timeout: float = 60.0,
        max_workers: int = 16,
        max_retries: int = contract.MAX_RETRIES,
        per_sample_timeout: float = contract.PER_SAMPLE_TIMEOUT_SECONDS,
    ):
        # base_url 形如 https://参赛方端点;predict_path 拼在其后。
        self.base_url = str(base_url).rstrip("/")
        path = "/predict" if not predict_path else str(predict_path)
        self.predict_path = path if path.startswith("/") else f"/{path}"
        self.predict_url = f"{self.base_url}{self.predict_path}"
        # api_key:调 agent 端点的鉴权(空则不带 Authorization 头)。
        self.api_key = api_key or ""
        # model_credentials:我们部署的统一后端 {api_url, api_key, model_name},随每条请求下发。
        self.model_credentials = model_credentials or {}
        # timeout:单次 HTTP 请求超时;per_sample_timeout:含所有重试的单样本总超时。
        self.timeout = float(timeout)
        self.per_sample_timeout = float(per_sample_timeout)
        self.max_retries = int(max_retries)
        self.max_workers = int(max_workers)
        # 与 LLMClient 接口对齐:记录样本级调用数 + 底层 HTTP 尝试/重试数 + 格式违约数。
        self.usage: LLMUsage = LLMUsage()
        self.http_attempts: int = 0
        self.http_retries: int = 0
        self.format_violations: int = 0   # prediction 违反严格格式的样本数
        self._lock = threading.Lock()
        self.model = "agent"

    # -----------------------------------------------------------------------
    # 单样本预测(含重试)
    # -----------------------------------------------------------------------

    @staticmethod
    def _read_with_deadline(
        stream: Any,
        *,
        deadline: Optional[float],
        fallback_timeout: float,
    ) -> Optional[bytes]:
        """用 read1 + 动态 socket timeout 分块读取响应体，防止慢速逐字节滴流绕过 per_sample_timeout。"""
        resp_obj = getattr(stream, "fp", None) if isinstance(stream, urllib.error.HTTPError) else stream
        if resp_obj is None:
            return b""
        reader = getattr(resp_obj, "read1", None) or getattr(resp_obj, "read")
        raw_sock = getattr(getattr(resp_obj, "fp", None), "raw", None)
        sock = getattr(raw_sock, "_sock", None)
        chunks: List[bytes] = []
        while True:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                if sock is not None and hasattr(sock, "settimeout"):
                    try:
                        sock.settimeout(max(0.001, min(fallback_timeout, rem)))
                    except Exception:  # noqa: BLE001
                        pass
            chunk = reader(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if deadline is not None and time.monotonic() > deadline:
                return None
        return b"".join(chunks)

    def _post_once(
        self,
        request_body: Dict[str, Any],
        *,
        timeout: Optional[float] = None,
        deadline: Optional[float] = None,
    ) -> Tuple[int, Any]:
        """发一次 HTTP POST。返回 (status, parsed_body_or_None)。

        status:HTTP 状态码;网络层失败/超时用 -1 表示(拿不到响应)。
        parsed_body:解析后的 JSON(dict)或 None(解析失败/网络失败)。
        """
        data = json.dumps(request_body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.predict_url,
            data=data,
            headers=headers,
            method="POST",
        )
        effective_timeout = self.timeout if timeout is None else max(0.05, float(timeout))
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return -1, None
            effective_timeout = min(effective_timeout, rem)
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as response:
                raw_bytes = self._read_with_deadline(
                    response, deadline=deadline, fallback_timeout=effective_timeout
                )
                if raw_bytes is None:
                    return -1, None
                status = response.status
            try:
                body = raw_bytes.decode("utf-8")
                return status, json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return status, None
        except urllib.error.HTTPError as error:
            # agent 返回了非 2xx:限时读取并尽量解析结构化 error，同时显式关闭响应流。
            timed_out = False
            try:
                raw_err = self._read_with_deadline(
                    error, deadline=deadline, fallback_timeout=effective_timeout
                )
                if raw_err is None:
                    timed_out = True
                    detail = None
                else:
                    detail = json.loads(raw_err.decode("utf-8"))
            except (TimeoutError, socket.timeout):
                timed_out = True
                detail = None
            except Exception:  # noqa: BLE001
                detail = None
            finally:
                try:
                    error.close()
                except Exception:  # noqa: BLE001
                    pass
            if timed_out:
                return -1, None
            return error.code, detail
        except Exception:  # noqa: BLE001 —— 连接失败/读超时等网络层错误
            return -1, None

    def _predict_one(self, payload: Dict[str, Any]) -> LLMResponse:
        """对一条样本作答(含退避重试),归一化成 LLMResponse。

        payload:predict_records 构造的语义样本,直接作为请求体发给 agent。
        content 归一化:合法 prediction → 判分层形态;非法/错误/超时 → None。
        """
        prompt_type = payload.get("prompt_type", "open")
        sample_id = payload.get("sample_id")
        options = payload.get("options")
        sub_questions = payload.get("sub_questions")
        request_body = dict(payload)
        # 随请求下发我们部署的统一 model 凭证,供 agent 调模型。
        if self.model_credentials:
            request_body["model"] = self.model_credentials

        deadline = time.monotonic() + self.per_sample_timeout
        attempt = 0
        last_reason = "unknown"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                last_reason = "per_sample_timeout"
                break
            req_timeout = min(self.timeout, remaining)
            with self._lock:
                self.http_attempts += 1
                if attempt > 0:
                    self.http_retries += 1
            status, body = self._post_once(request_body, timeout=req_timeout, deadline=deadline)
            if time.monotonic() > deadline:
                last_reason = "per_sample_timeout"
                break
            try:
                content, reason, retryable = self._interpret(
                    prompt_type,
                    status,
                    body,
                    sample_id,
                    options=options,
                    sub_questions=sub_questions,
                )
            except Exception as exc:  # noqa: BLE001 —— 单条响应异常绝不中断整批评测
                logging.warning(f"[AgentClient] sample_id={sample_id} 响应解析异常: {exc}")
                content, reason, retryable = None, f"interpret_error:{type(exc).__name__}", False
            if content is not None:
                with self._lock:
                    self.usage.total_calls += 1
                    self.usage.successful_calls += 1
                return LLMResponse(content=content, reasoning="")

            last_reason = reason
            remaining_after = deadline - time.monotonic()
            # 不可重试,或重试次数/总时间耗尽 → 放弃,判错。
            if not retryable or attempt >= self.max_retries or remaining_after <= 0:
                break
            attempt += 1
            backoff = contract.backoff_seconds(attempt)
            if backoff >= remaining_after:
                last_reason = f"{reason}:deadline_exceeded"
                break
            logging.warning(
                f"[AgentClient] sample_id={sample_id} 第{attempt}次重试(原因={reason}),退避 {backoff:.1f}s"
            )
            time.sleep(backoff)

        logging.warning(f"[AgentClient] sample_id={sample_id} 最终失败(原因={last_reason}),判错。")
        with self._lock:
            self.usage.total_calls += 1
            self.usage.failed_calls += 1
        return LLMResponse(content=None, reasoning="")

    def _interpret(
        self,
        prompt_type: str,
        status: int,
        body: Any,
        sample_id: Any,
        *,
        options: Optional[Dict[str, Any]] = None,
        sub_questions: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Optional[str], str, bool]:
        """把一次 HTTP 结果翻译成 (content, reason, retryable)。

        content:合法预测归一化后的字符串(判分层用);无法得到有效预测时为 None。
        reason :诊断串(重试/最终失败日志用)。
        retryable:是否可重试(仅在 content 为 None 时有意义)。
        """
        # 网络层失败:拿不到响应,按可重试超时处理。
        if status == -1:
            return None, "network_error", True

        # 非 2xx:优先用 body 里的结构化 error.code 判断可重试性；仅当 retryable 为合法 bool 时采纳显式声明。
        if not (200 <= status < 300):
            code: Any = None
            explicit_retryable: Optional[bool] = None
            if isinstance(body, dict) and isinstance(body.get("error"), dict):
                err = body["error"]
                code = err.get("code")
                raw_retryable = err.get("retryable")
                if isinstance(raw_retryable, bool):
                    explicit_retryable = raw_retryable
            if code is None:
                code = contract.code_for_http_status(status)
            can_retry = explicit_retryable if explicit_retryable is not None else contract.is_retryable(code)
            return None, f"http_{status}:{code}", can_retry

        # 2xx 但 body 解析失败或不是对象:协议破坏,不可重试,判错。
        if not isinstance(body, dict):
            return None, "bad_response_body", False

        # sample_id 必须回带且与请求一致，防止并发场景错位归属。
        if sample_id is not None and body.get("sample_id") != sample_id:
            logging.warning(
                f"[AgentClient] 响应 sample_id={body.get('sample_id')!r} 与请求 {sample_id!r} 不一致，拒绝采纳。"
            )
            return None, "sample_id_mismatch", False

        # 2xx 里也可能带 error(agent 明确表示这条答不出):仅接受合法 bool retryable。
        if isinstance(body.get("error"), dict):
            err = body["error"]
            code = err.get("code")
            raw_retryable = err.get("retryable")
            can_retry = raw_retryable if isinstance(raw_retryable, bool) else contract.is_retryable(code)
            return None, f"error:{code}", can_retry

        # 正常路径:严格校验 prediction（含选项范围与 mcq_grouped 子问长度）。
        prediction = body.get("prediction")
        if prediction is None:
            return None, "no_prediction", False
        ok, why = contract.validate_prediction(
            prompt_type,
            prediction,
            options=options,
            sub_questions=sub_questions,
        )
        if not ok:
            # 格式违约:按答错处理(content=None → content_none),单列计数,不重试。
            with self._lock:
                self.format_violations += 1
            logging.warning(f"[AgentClient] sample_id={sample_id} prediction 违约: {why}")
            return None, f"format_violation:{why}", False

        normalized = contract.normalize_prediction(
            prompt_type,
            prediction,
            options=options,
            sub_questions=sub_questions,
        )
        # 归一后交给判分层:mcq_multi/grouped 是列表,序列化成字符串由 extractor='agent' 再解析。
        if isinstance(normalized, list):
            return ",".join(str(x) for x in normalized), "ok", False
        return str(normalized), "ok", False

    # -----------------------------------------------------------------------
    # 批量预测(签名对齐 ContentClient.batch_generate)
    # -----------------------------------------------------------------------

    def batch_generate(
        self,
        prompts: List[str],
        desc: str = "Generating",
        system_prompts: Optional[List[str]] = None,
        payloads: Optional[List[Dict[str, Any]]] = None,
    ) -> List[LLMResponse]:
        """并发把 payloads 逐条 POST 给 agent。

        payloads 与 prompts 等长、一一对应,是发给 agent 的结构化样本;为 None 时报错
        (agent 模式必须由 predict_records 传入结构化样本)。system_prompts 在 agent 模式无意义。
        """
        if payloads is None:
            raise ValueError("AgentClient.batch_generate requires structured `payloads` (agent 模式).")
        if len(payloads) != len(prompts):
            raise ValueError(
                f"payloads length ({len(payloads)}) must match prompts length ({len(prompts)})"
            )

        with ThreadPoolExecutor(self.max_workers) as executor:
            futures = [executor.submit(self._predict_one, payload) for payload in payloads]
            results: List[LLMResponse] = []
            for future in tqdm(futures, total=len(futures), desc=desc, miniters=100):
                results.append(future.result())
            return results

    @classmethod
    def from_config(
        cls,
        agent_config: Dict[str, Any],
        llm_config: Optional[Dict[str, Any]] = None,
    ) -> "AgentClient":
        """从 agent 段(本地 server 地址)+ llm 段(我们部署的统一 model)组装客户端。

        agent_config:api_url(本地 server 监听地址,端口据此解析)、predict_path、
                     request_timeout/predict_timeout/max_retry/max_workers。
        llm_config  :api_url/api_key/model_name,作为 model 凭证随请求体下发给 agent。
        """
        from src.config import _ExpandedDict, _ENV_TOKEN_RE

        def _check_unresolved(cfg: Dict[str, Any], keys: Tuple[str, ...], section: str) -> None:
            if not isinstance(cfg, dict):
                return
            if isinstance(cfg, _ExpandedDict):
                unresolved = set(getattr(cfg, "_unresolved_keys", ()))
                for k in keys:
                    if k in unresolved:
                        raise ValueError(f"{section}.{k} 包含未解析的环境变量占位符")
            else:
                for k in keys:
                    val = cfg.get(k)
                    if isinstance(val, str) and _ENV_TOKEN_RE.search(val):
                        raise ValueError(f"{section}.{k} 包含未解析的环境变量占位符")

        llm_config = llm_config or {}
        _check_unresolved(agent_config, ("api_url", "base_url", "api_key"), "agent")
        _check_unresolved(llm_config, ("api_url", "base_url", "api_key", "model_name"), "llm")

        base_url = agent_config.get("api_url") or agent_config.get("base_url") or ""
        if not base_url:
            raise ValueError("agent 配置缺少 api_url(本地 server 监听地址,如 http://127.0.0.1:8100)。")
        model_credentials = {
            "api_url": llm_config.get("api_url") or llm_config.get("base_url") or "",
            "api_key": llm_config.get("api_key", ""),
            "model_name": llm_config.get("model_name", ""),
        }
        req_timeout = agent_config.get("request_timeout")
        max_workers = agent_config.get("max_workers")
        max_retry = agent_config.get("max_retry")
        predict_timeout = agent_config.get("predict_timeout")
        return cls(
            base_url=base_url,
            predict_path=agent_config.get("predict_path") or "/predict",
            api_key=agent_config.get("api_key") or "",
            model_credentials=model_credentials,
            timeout=60.0 if req_timeout is None else float(req_timeout),
            max_workers=16 if max_workers is None else int(max_workers),
            max_retries=contract.MAX_RETRIES if max_retry is None else int(max_retry),
            per_sample_timeout=(
                contract.PER_SAMPLE_TIMEOUT_SECONDS
                if predict_timeout is None
                else float(predict_timeout)
            ),
        )

    # -----------------------------------------------------------------------
    # 健康探活 —— 仅本地自测(solution_dir 模式)拉起 server 后等就绪时用。
    # -----------------------------------------------------------------------

    def health_ok(
        self,
        health_path: str = "/health",
        expected_instance_id: Optional[str] = None,
    ) -> bool:
        url = f"{self.base_url}{health_path if health_path.startswith('/') else '/' + health_path}"
        try:
            with urllib.request.urlopen(url, timeout=5.0) as response:
                if not (200 <= response.status < 300):
                    return False
                if expected_instance_id is None:
                    return True
                raw = response.read().decode("utf-8")
                data = json.loads(raw)
                return isinstance(data, dict) and data.get("instance_id") == expected_instance_id
        except Exception:  # noqa: BLE001
            return False

    def wait_healthy(self, timeout: float = 120.0, interval: float = 1.0, health_path: str = "/health") -> bool:
        """轮询 /health 直到就绪或超时。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.health_ok(health_path):
                return True
            time.sleep(interval)
        return False

    def get_usage(self) -> LLMUsage:
        return self.usage

    def __repr__(self) -> str:
        return f"AgentClient(base_url='{self.base_url}')"
