"""
LLM 客户端 - 封装模型调用
支持流式和非流式输出
"""
import asyncio
import hashlib
import inspect
import json
import sys
import os
import time
from datetime import datetime
from typing import List, Dict, Optional, AsyncGenerator

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import safety_check
from core.logging_config import get_logger
from core.request_context import current_request_context, get_request_log_prefix, get_request_model
from core.llm_response_dump import (
    build_synthetic_stream_raw,
    completion_to_dict,
    schedule_llm_response_dump,
)

logger = get_logger("llm_client")


class _FirstSemanticChunkDeadlineExceeded(TimeoutError):
    pass


def _iso_now() -> str:
    return datetime.now().isoformat()


def _elapsed_ms(started_at: float, ended_at: Optional[float] = None) -> int:
    return int(((ended_at if ended_at is not None else time.monotonic()) - started_at) * 1000)


def _empty_timing() -> Dict:
    return {"started_at": None, "ended_at": None, "elapsed_ms": 0}


def _mark_timing_span(span: Dict, *, now_iso: str, elapsed_ms: int) -> None:
    if not span.get("started_at"):
        span["started_at"] = now_iso
        span["_started_elapsed_ms"] = elapsed_ms
    span["ended_at"] = now_iso
    span["elapsed_ms"] = max(0, int(elapsed_ms or 0) - int(span.get("_started_elapsed_ms") or 0))


def _public_timing_span(span: Dict) -> Dict:
    return {
        "started_at": span.get("started_at"),
        "ended_at": span.get("ended_at"),
        "elapsed_ms": max(0, int(span.get("elapsed_ms") or 0)),
    }


def _span_elapsed_interval(span: Dict):
    if not isinstance(span, dict) or not span.get("started_at") or not span.get("ended_at"):
        return None
    started_elapsed = span.get("_started_elapsed_ms")
    if started_elapsed is None:
        return None
    started_elapsed = max(0, int(started_elapsed or 0))
    ended_elapsed = started_elapsed + max(0, int(span.get("elapsed_ms") or 0))
    return started_elapsed, ended_elapsed


def _merged_elapsed_ms(intervals: List[tuple]) -> int:
    intervals = [
        (max(0, int(start)), max(0, int(end)))
        for start, end in intervals or []
        if end >= start
    ]
    if not intervals:
        return 0
    intervals.sort(key=lambda item: item[0])
    merged = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    return sum(end - start for start, end in merged)


def _stream_timing_breakdown(
    *,
    total_elapsed_ms: int,
    first_chunk_elapsed_ms: Optional[int],
    thinking_span: Dict,
    content_span: Dict,
    tool_call_delta_span: Dict,
    response_headers_elapsed_ms: Optional[int] = None,
    first_raw_chunk_elapsed_ms: Optional[int] = None,
    sdk_retry_count: int = 0,
    raw_chunks_before_first_semantic_count: int = 0,
    app_retry_count: int = 0,
    attempt_count: int = 1,
    first_semantic_deadline_hit: bool = False,
) -> Dict:
    total_elapsed_ms = max(0, int(total_elapsed_ms or 0))
    if first_chunk_elapsed_ms is None:
        request_to_first_chunk_ms = total_elapsed_ms
        first_chunk_to_complete_ms = 0
    else:
        request_to_first_chunk_ms = max(0, int(first_chunk_elapsed_ms or 0))
        first_chunk_to_complete_ms = max(0, total_elapsed_ms - request_to_first_chunk_ms)
    observable_elapsed_ms = _merged_elapsed_ms([
        interval for interval in (
            _span_elapsed_interval(thinking_span),
            _span_elapsed_interval(content_span),
            _span_elapsed_interval(tool_call_delta_span),
        )
        if interval is not None
    ])
    return {
        "llm_request_ms": total_elapsed_ms,
        "request_to_first_chunk_ms": request_to_first_chunk_ms,
        "first_chunk_to_complete_ms": first_chunk_to_complete_ms,
        "tool_call_delta_elapsed_ms": max(0, int(tool_call_delta_span.get("elapsed_ms") or 0)),
        "silent_elapsed_ms": max(0, total_elapsed_ms - observable_elapsed_ms),
        "request_to_response_headers_ms": max(
            0,
            int(response_headers_elapsed_ms or 0),
        ),
        "response_headers_to_first_raw_chunk_ms": (
            max(0, int(first_raw_chunk_elapsed_ms) - int(response_headers_elapsed_ms))
            if first_raw_chunk_elapsed_ms is not None
            and response_headers_elapsed_ms is not None
            else 0
        ),
        "first_raw_chunk_to_first_semantic_chunk_ms": (
            max(0, int(first_chunk_elapsed_ms) - int(first_raw_chunk_elapsed_ms))
            if first_chunk_elapsed_ms is not None
            and first_raw_chunk_elapsed_ms is not None
            else 0
        ),
        "sdk_retry_count": max(0, int(sdk_retry_count or 0)),
        "raw_chunks_before_first_semantic_count": max(
            0,
            int(raw_chunks_before_first_semantic_count or 0),
        ),
        "app_retry_count": max(0, int(app_retry_count or 0)),
        "attempt_count": max(1, int(attempt_count or 1)),
        "first_semantic_deadline_hit": int(bool(first_semantic_deadline_hit)),
    }


def _positive_timeout(value, fallback: float) -> float:
    try:
        return max(float(value), 0.01)
    except (TypeError, ValueError):
        return max(float(fallback), 0.01)


def _llm_http_timeout(
    *,
    task_type: str = "",
    stream: bool = False,
    read_timeout_seconds: Optional[float] = None,
) -> httpx.Timeout:
    profile = _task_profile(task_type)
    prefix = "LLM_STREAM" if stream else "LLM"
    default_read = getattr(
        config,
        f"{prefix}_READ_TIMEOUT_SECONDS",
        getattr(config, "LLM_TIMEOUT_SECONDS", 90),
    )
    legacy_profile_read = _profile_value(profile, "timeout_seconds", None)
    profile_read = _profile_value(profile, "read_timeout_seconds", legacy_profile_read)
    read_timeout = (
        read_timeout_seconds
        if read_timeout_seconds is not None
        else profile_read if profile_read is not None else default_read
    )
    return httpx.Timeout(
        connect=_positive_timeout(
            _profile_value(
                profile,
                "connect_timeout_seconds",
                getattr(config, f"{prefix}_CONNECT_TIMEOUT_SECONDS", 5),
            ),
            5,
        ),
        pool=_positive_timeout(
            _profile_value(
                profile,
                "pool_timeout_seconds",
                getattr(config, f"{prefix}_POOL_TIMEOUT_SECONDS", 5),
            ),
            5,
        ),
        write=_positive_timeout(
            _profile_value(
                profile,
                "write_timeout_seconds",
                getattr(config, f"{prefix}_WRITE_TIMEOUT_SECONDS", 10),
            ),
            10,
        ),
        read=_positive_timeout(read_timeout, default_read),
    )


def _stream_http_timeout(
    *,
    read_timeout_seconds: Optional[float] = None,
    task_type: str = "",
) -> httpx.Timeout:
    return _llm_http_timeout(
        task_type=task_type,
        stream=True,
        read_timeout_seconds=read_timeout_seconds,
    )


def _stream_retry_reason(exc: Exception) -> str:
    if isinstance(exc, _FirstSemanticChunkDeadlineExceeded):
        return "first_semantic_deadline"
    if isinstance(exc, APITimeoutError):
        return "api_timeout"
    if isinstance(exc, httpx.TimeoutException):
        return f"httpx_{type(exc).__name__.lower()}"
    if isinstance(exc, APIConnectionError):
        return "api_connection_error"
    if isinstance(exc, APIStatusError):
        status_code = int(getattr(exc, "status_code", 0) or 0)
        return f"http_status_{status_code or 'unknown'}"
    return type(exc).__name__


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _stream_retry_delay_seconds(exc: Exception, base_delay: float, retry_index: int) -> float:
    """计算流式重试等待时间；普通异常保持 base_delay，HTTP 429 采用指数退避并尊重 Retry-After。"""
    base = max(0.0, float(base_delay or 0.0))
    if _stream_retry_reason(exc) != "http_status_429":
        return base
    retry_after = _extract_retry_after_seconds(exc)
    if retry_after is not None:
        return min(max(retry_after, base), 10.0)
    if base <= 0:
        return 0.0
    attempt = max(1, int(retry_index or 1))
    return min(max(base * (2 ** attempt), 1.5 * (2 ** (attempt - 1))), 8.0)


def _exception_chain(exc: BaseException, *, max_depth: int = 8) -> List[BaseException]:
    """Return a bounded exception chain without inspecting request payloads."""
    chain: List[BaseException] = []
    seen = set()
    current: Optional[BaseException] = exc
    while current is not None and len(chain) < max(1, int(max_depth or 1)):
        current_id = id(current)
        if current_id in seen:
            break
        seen.add(current_id)
        chain.append(current)
        try:
            next_exc = current.__cause__ or current.__context__
        except Exception:
            next_exc = None
        current = next_exc if isinstance(next_exc, BaseException) else None
    return chain


def _llm_exception_diagnostics(exc: BaseException) -> Dict[str, str]:
    """Build payload-free diagnostics for SDK-wrapped network failures.

    OpenAI's SDK wraps httpx Pool/Connect/Write/ReadTimeout exceptions as the
    same APITimeoutError.  Preserve the type chain so production logs can tell
    whether a request probably never left the client or timed out waiting for
    the provider response.
    """
    chain = _exception_chain(exc)
    type_names = [type(item).__name__ for item in chain]
    timeout_kind = "unknown"
    for type_name in type_names[1:] or type_names:
        normalized = type_name.lower()
        if normalized == "pooltimeout":
            timeout_kind = "pool"
            break
        if normalized == "connecttimeout":
            timeout_kind = "connect"
            break
        if normalized == "writetimeout":
            timeout_kind = "write"
            break
        if normalized == "readtimeout":
            timeout_kind = "read"
            break

    request_delivery_hint = {
        "pool": "not_sent",
        "connect": "not_sent",
        "write": "possibly_partial",
        "read": "likely_sent",
    }.get(timeout_kind, "unknown")
    return {
        "cause_type": type_names[1] if len(type_names) > 1 else "none",
        "root_cause_type": type_names[-1] if len(type_names) > 1 else "none",
        "exception_chain": ">".join(type_names),
        "timeout_kind": timeout_kind,
        "request_delivery_hint": request_delivery_hint,
    }


def _format_llm_exception_diagnostics(exc: BaseException) -> str:
    diagnostics = _llm_exception_diagnostics(exc)
    return " ".join(f"{key}={value}" for key, value in diagnostics.items())


def _format_http_timeout(timeout: httpx.Timeout) -> str:
    return (
        f"connect_timeout={timeout.connect}s pool_timeout={timeout.pool}s "
        f"write_timeout={timeout.write}s read_timeout={timeout.read}s"
    )


def _is_retryable_stream_error(exc: Exception) -> bool:
    if isinstance(exc, _FirstSemanticChunkDeadlineExceeded):
        return False
    if isinstance(exc, (APITimeoutError, APIConnectionError, httpx.TimeoutException)):
        return True
    if isinstance(exc, APIStatusError):
        status_code = int(getattr(exc, "status_code", 0) or 0)
        return status_code in {408, 409, 429} or status_code >= 500
    return False


async def _await_before_first_semantic_deadline(factory, deadline: float):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _FirstSemanticChunkDeadlineExceeded(
            "LLM stream first semantic chunk deadline exceeded"
        )
    try:
        return await asyncio.wait_for(factory(), timeout=remaining)
    except asyncio.TimeoutError as exc:
        raise _FirstSemanticChunkDeadlineExceeded(
            "LLM stream first semantic chunk deadline exceeded"
        ) from exc


async def _close_stream_quietly(stream) -> None:
    if stream is None:
        return
    close = getattr(stream, "close", None)
    if not callable(close):
        response = _safe_getattr(stream, "response")
        close = getattr(response, "aclose", None)
    if not callable(close):
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception:
        pass


def _safe_getattr(obj, attr: str):
    try:
        return getattr(obj, attr, None)
    except (AttributeError, TypeError, ValueError):
        return None


def _safe_header(headers, name: str):
    try:
        if headers is None:
            return None
        return headers.get(name)
    except (AttributeError, TypeError, ValueError):
        return None


def _sdk_stream_response_metadata(source) -> Dict:
    default_metadata = {
        "sdk_retry_count": None,
        "status_code": None,
        "provider_request_id": "",
    }
    try:
        response = _safe_getattr(source, "response")
        if response is None:
            response = source
        request = _safe_getattr(response, "request")
        if request is None:
            request = _safe_getattr(source, "request")
        request_headers = _safe_getattr(request, "headers")
        retry_value = _safe_header(request_headers, "x-stainless-retry-count")
        try:
            retry_count = int(retry_value)
        except (TypeError, ValueError):
            retry_count = None
        if retry_count is not None and retry_count < 0:
            retry_count = None

        response_headers = _safe_getattr(response, "headers")
        status_code = _safe_getattr(response, "status_code")
        request_id = (
            _safe_header(response_headers, "x-request-id")
            or _safe_header(response_headers, "request-id")
        )
        return {
            "sdk_retry_count": retry_count,
            "status_code": status_code,
            "provider_request_id": str(request_id or ""),
        }
    except Exception:
        return default_metadata


def _stream_error_phase(
    response_headers_elapsed_ms: Optional[int],
    first_raw_chunk_elapsed_ms: Optional[int],
    first_semantic_chunk_elapsed_ms: Optional[int],
) -> str:
    if response_headers_elapsed_ms is None:
        return "before_response_headers"
    if first_raw_chunk_elapsed_ms is None:
        return "before_raw_chunk"
    if first_semantic_chunk_elapsed_ms is None:
        return "before_semantic_chunk"
    return "after_semantic_chunk"


def _stream_phase_cn(phase: str) -> str:
    return {
        "before_response_headers": "等待大模型响应头时失败",
        "before_raw_chunk": "等待大模型首个原始数据块时失败",
        "before_semantic_chunk": "等待大模型首个有效内容时失败",
        "after_semantic_chunk": "已收到有效内容后流式响应中断",
    }.get(str(phase or ""), "大模型流式调用失败")


def _extract_reasoning_text(message) -> Optional[str]:
    """从 OpenAI 兼容 message/delta 中提取思考内容，兼容不同供应商字段名。"""
    if message is None:
        return None
    for attr in ("reasoning", "reasoning_content"):
        value = _safe_getattr(message, attr)
        if value:
            return value
    model_extra = _safe_getattr(message, "model_extra")
    if isinstance(model_extra, dict):
        return model_extra.get("reasoning") or model_extra.get("reasoning_content")
    return None


_MISSING = object()


def _task_profile(task_type: str = "") -> Dict:
    getter = getattr(config, "get_llm_task_profile", None)
    if callable(getter):
        return getter(task_type)
    return {}


def _profile_value(profile: Dict, key: str, fallback=None):
    value = profile.get(key, _MISSING) if isinstance(profile, dict) else _MISSING
    return fallback if value is _MISSING else value


def _client_with_task_options(client, task_type: str = "", *, stream: bool = False):
    """按任务应用四阶段 HTTP 超时，以及可选的 SDK 重试覆盖。"""
    profile = _task_profile(task_type)
    options = {"timeout": _llm_http_timeout(task_type=task_type, stream=stream)}
    max_retries = _profile_value(profile, "max_retries", _MISSING)
    if max_retries is not _MISSING:
        try:
            options["max_retries"] = max(0, int(max_retries))
        except (TypeError, ValueError):
            logger.warning(
                f"{get_request_log_prefix()}invalid LLM task max_retries "
                f"task_type={task_type!r}; using client default"
            )
    with_options = getattr(client, "with_options", None)
    return with_options(**options) if callable(with_options) else client


_PROFILE_TOP_LEVEL_KEYS = ("temperature", "top_p", "max_tokens")
_PROFILE_EXTRA_BODY_KEYS = (
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "thinking_token_budget",
)


def _deep_merge(base: Dict, override: Dict) -> Dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _set_thinking_option(kwargs: Dict, key: str, value) -> None:
    """按模型配置里已有的写法放思考开关：顶层 enable_thinking 是百炼格式，否则用 chat_template_kwargs。"""
    extra_body = dict(kwargs.get("extra_body") or {})
    if "enable_thinking" in extra_body:
        extra_body[key] = value
    else:
        extra_body["chat_template_kwargs"] = {
            **(extra_body.get("chat_template_kwargs") or {}),
            key: value,
        }
    if key == "enable_thinking" and value is False:
        extra_body.pop("reasoning_effort", None)
        kwargs.pop("reasoning_effort", None)
    kwargs["extra_body"] = extra_body


def _apply_task_profile(kwargs: Dict, profile: Dict) -> Dict:
    for key in _PROFILE_TOP_LEVEL_KEYS:
        if key in profile:
            kwargs[key] = profile[key]
    extra = {key: profile[key] for key in _PROFILE_EXTRA_BODY_KEYS if key in profile}
    if extra:
        kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), **extra}
    if "preserve_thinking" in profile:
        _set_thinking_option(kwargs, "preserve_thinking", profile["preserve_thinking"])
    return kwargs


def _explicit_enable_thinking(
    task_type: str = "",
    enable_thinking_override: Optional[bool] = None,
):
    profile = _task_profile(task_type)
    if "enable_thinking" in profile:
        return profile.get("enable_thinking")
    ctx = current_request_context.get()
    if ctx is not None and ctx.enable_thinking is not None:
        return bool(ctx.enable_thinking)
    if enable_thinking_override is not None:
        return bool(enable_thinking_override)
    return _MISSING


def _build_chat_kwargs(
    *,
    model: str,
    messages: List[Dict],
    temperature: Optional[float],
    stream: bool = False,
    task_type: str = "",
    enable_thinking_override: Optional[bool] = None,
) -> Dict:
    """请求参数 = llm_models.py 里该模型的配置（含思考/非思考模式参数），再叠加内部任务画像、调用方温度和思考开关。"""
    profile = _task_profile(task_type)
    resolved_model = _profile_value(profile, "model", model)
    kwargs = {
        "model": resolved_model,
        "messages": messages,
        "stream": stream,
    }
    if stream:
        kwargs["stream_options"] = {"include_usage": True}
    kwargs = _deep_merge(kwargs, config.llm_model_request(resolved_model))
    enable_thinking = _explicit_enable_thinking(
        task_type,
        enable_thinking_override=enable_thinking_override,
    )
    effective_thinking = (
        bool(enable_thinking)
        if enable_thinking is not _MISSING
        else config.llm_model_enable_thinking(resolved_model)
    )
    if effective_thinking is not None:
        mode_params = config.llm_model_mode_params(resolved_model, bool(effective_thinking))
        if mode_params:
            kwargs = _deep_merge(kwargs, mode_params)
    kwargs = _apply_task_profile(kwargs, profile)
    if temperature is not None:
        kwargs["temperature"] = temperature
    if enable_thinking is not _MISSING:
        _set_thinking_option(kwargs, "enable_thinking", enable_thinking)
    return kwargs


class AsyncLLMClient:
    """异步 LLM 客户端（用于 SSE 流式输出和异步 Agent）"""

    def __init__(self, api_key: str = None, base_url: str = None, model: str = None):
        self.model = model or config.MODEL
        resolved_key, resolved_url = config.llm_endpoint(self.model)
        self.client = AsyncOpenAI(
            api_key=api_key or resolved_key,
            base_url=base_url or resolved_url,
            timeout=_llm_http_timeout(),
        )
        self._last_thinking: Optional[str] = None

    def _extract_thinking(self, message) -> Optional[str]:
        """从 message 中提取思考内容"""
        return _extract_reasoning_text(message)

    async def _create_completion(
        self,
        *,
        mode: str,
        messages: List[Dict],
        system_prompt: str = None,
        temperature: float = None,
        tools: List[Dict] = None,
        tool_choice="auto",
        task_type: str = "",
        log_lifecycle: bool = False,
        enable_thinking_override: Optional[bool] = None,
    ) -> tuple:
        full_messages = (
            [{"role": "system", "content": system_prompt}] + messages
            if system_prompt
            else messages
        )
        kwargs = _build_chat_kwargs(
            model=self.model,
            messages=full_messages,
            temperature=temperature,
            task_type=task_type,
            enable_thinking_override=enable_thinking_override,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        started_at = time.monotonic()
        if log_lifecycle:
            request_timeout = _llm_http_timeout(task_type=task_type)
            logger.info(
                f"{get_request_log_prefix()}🤖 LLM_START mode={mode} model={self.model} "
                f"messages={len(full_messages)} tools={len(tools or [])} "
                f"{_format_http_timeout(request_timeout)}"
            )
        safety_check.fire_input_safety_check(full_messages)
        request_client = _client_with_task_options(self.client, task_type)
        try:
            response = await request_client.chat.completions.create(**kwargs)
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.error(
                f"{get_request_log_prefix()}🤖 LLM_ERROR mode={mode} model={self.model} "
                f"task_type={task_type or 'none'} elapsed_ms={elapsed_ms} "
                f"{_format_llm_exception_diagnostics(exc)} "
                f"error={type(exc).__name__}: {exc}"
            )
            raise

        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        if log_lifecycle:
            logger.info(
                f"{get_request_log_prefix()}🤖 LLM_END mode={mode} model={self.model} elapsed_ms={elapsed_ms}"
            )
        message = response.choices[0].message
        usage_info = None
        if response.usage:
            usage_info = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        thinking = self._extract_thinking(message)
        safety_check.fire_output_safety_check(message.content)
        dump_mode = "tools" if mode == "tools" else "chat"
        await schedule_llm_response_dump(
            mode=dump_mode,
            stream=False,
            model=self.model,
            task_type=task_type,
            elapsed_ms=elapsed_ms,
            response_ok=True,
            response_raw=completion_to_dict(response),
        )
        return message, response, usage_info, thinking

    async def chat(
        self,
        messages: List[Dict],
        system_prompt: str = None,
        temperature: float = None,
        tools: List[Dict] = None,
        tool_choice="auto",
        task_type: str = "",
    ) -> str:
        """异步聊天（无工具）"""
        message, _response, _usage_info, thinking = await self._create_completion(
            mode="chat",
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            task_type=task_type,
        )
        self._last_thinking = thinking
        return message.content

    async def chat_with_usage(
        self,
        messages: List[Dict],
        system_prompt: str = None,
        temperature: float = None,
        tools: List[Dict] = None,
        tool_choice="auto",
        task_type: str = "",
    ) -> tuple:
        """异步聊天（带 token 统计）"""
        message, _response, usage_info, thinking = await self._create_completion(
            mode="chat_with_usage",
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            task_type=task_type,
        )
        return message.content, usage_info, thinking

    async def chat_with_tools(
        self,
        messages: List[Dict],
        tools: List[Dict],
        system_prompt: str = None,
        temperature: float = None,
        tool_choice="auto",
        task_type: str = "",
        enable_thinking_override: Optional[bool] = None,
    ) -> tuple:
        """异步聊天（带工具调用）"""
        return await self._create_completion(
            mode="tools",
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            task_type=task_type,
            log_lifecycle=True,
            enable_thinking_override=enable_thinking_override,
        )

    async def chat_with_tools_stream(
        self,
        messages: List[Dict],
        tools: List[Dict],
        system_prompt: str = None,
        temperature: float = None,
        tool_choice="auto",
        task_type: str = "",
        enable_thinking_override: Optional[bool] = None,
    ):
        """异步流式聊天（带工具调用 delta 聚合）。

        Yields:
            {"type": "content", "chunk": str}
            {"type": "retry", "attempt": int, "reason": str}
            {"type": "complete", "content": str, "tool_calls": list, "usage_info": dict|None, "thinking": str}
        """
        if system_prompt:
            full_messages = [{"role": "system", "content": system_prompt}] + messages
        else:
            full_messages = messages

        started_at = time.monotonic()
        started_at_iso = _iso_now()
        first_semantic_deadline_seconds = max(
            float(getattr(config, "LLM_STREAM_FIRST_SEMANTIC_DEADLINE_SECONDS", 60)),
            0.01,
        )
        first_semantic_deadline = started_at + first_semantic_deadline_seconds
        sdk_max_retries = max(int(getattr(config, "LLM_STREAM_SDK_MAX_RETRIES", 0)), 0)
        app_max_retries = max(int(getattr(config, "LLM_STREAM_APP_MAX_RETRIES", 1)), 0)
        retry_min_remaining_seconds = max(
            float(getattr(config, "LLM_STREAM_RETRY_MIN_REMAINING_SECONDS", 15)),
            0,
        )
        retry_delay_seconds = max(
            float(getattr(config, "LLM_STREAM_RETRY_DELAY_SECONDS", 0.5)),
            0,
        )
        kwargs = _build_chat_kwargs(
            model=self.model,
            messages=full_messages,
            temperature=temperature,
            stream=True,
            task_type=task_type,
            enable_thinking_override=enable_thinking_override,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        stream_timeout = _stream_http_timeout(task_type=task_type)
        request_client = self.client
        with_options = getattr(self.client, "with_options", None)
        if callable(with_options):
            request_client = with_options(
                max_retries=sdk_max_retries,
                timeout=stream_timeout,
            )

        logger.info(
            f"{get_request_log_prefix()}🤖 LLM_STREAM_START phase_cn=大模型流式调用开始 "
            f"model={self.model} messages={len(full_messages)} "
            f"tools={len(tools or [])} read_timeout={stream_timeout.read}s "
            f"first_semantic_deadline={first_semantic_deadline_seconds}s "
            f"sdk_max_retries={sdk_max_retries} app_max_retries={app_max_retries}"
        )

        safety_check.fire_input_safety_check(full_messages)

        response_headers_elapsed_ms = None
        first_raw_chunk_elapsed_ms = None
        first_semantic_chunk_elapsed_ms = None
        raw_chunks_before_first_semantic_count = 0
        app_retry_count = 0
        attempt_count = 0
        first_semantic_deadline_hit = False
        last_retry_reason = ""
        sdk_metadata = {
            "sdk_retry_count": None,
            "status_code": None,
            "provider_request_id": "",
        }

        def _log_stream_error(
            exc: Exception,
            elapsed_ms: int,
            *,
            attempt_headers_elapsed_ms: Optional[int],
            attempt_first_raw_elapsed_ms: Optional[int],
        ) -> None:
            phase = _stream_error_phase(
                attempt_headers_elapsed_ms,
                attempt_first_raw_elapsed_ms,
                first_semantic_chunk_elapsed_ms,
            )
            retry_count = sdk_metadata.get("sdk_retry_count")
            retry_log_value = retry_count if retry_count is not None else "unknown"
            diagnostics = _format_llm_exception_diagnostics(exc)
            logger.error(
                f"{get_request_log_prefix()}🤖 LLM_STREAM_ERROR phase_cn={_stream_phase_cn(phase)} "
                f"model={self.model} "
                f"task_type={task_type or 'none'} elapsed_ms={elapsed_ms} phase={phase} "
                f"sdk_retry_count={retry_log_value} "
                f"app_retry_count={app_retry_count} attempt_count={attempt_count} "
                f"first_semantic_deadline_hit={str(first_semantic_deadline_hit).lower()} "
                f"headers_seen={str(attempt_headers_elapsed_ms is not None).lower()} "
                f"raw_chunk_seen={str(attempt_first_raw_elapsed_ms is not None).lower()} "
                f"semantic_chunk_seen={str(first_semantic_chunk_elapsed_ms is not None).lower()} "
                f"raw_before_semantic={raw_chunks_before_first_semantic_count} "
                f"{diagnostics} "
                f"error={type(exc).__name__}: {exc}"
            )

        content_chunks = []
        thinking_chunks = []
        stream_timing = {
            "total": {
                "started_at": started_at_iso,
                "ended_at": None,
                "elapsed_ms": 0,
            },
            "thinking": _empty_timing(),
            "content": _empty_timing(),
        }
        tool_call_delta_span = _empty_timing()
        partial_tool_calls = {}
        usage_info = None

        while True:
            attempt_count += 1
            attempt_headers_elapsed_ms = None
            attempt_first_raw_elapsed_ms = None
            stream = None
            should_retry = False
            remaining_ms = max(0, int((first_semantic_deadline - time.monotonic()) * 1000))
            logger.info(
                f"{get_request_log_prefix()}🤖 LLM_STREAM_ATTEMPT_START phase_cn=大模型请求尝试开始 "
                f"model={self.model} "
                f"attempt={attempt_count} remaining_ms={remaining_ms}"
            )
            try:
                stream = await _await_before_first_semantic_deadline(
                    lambda: request_client.chat.completions.create(**kwargs),
                    first_semantic_deadline,
                )
                attempt_headers_elapsed_ms = _elapsed_ms(started_at)
                if response_headers_elapsed_ms is None:
                    response_headers_elapsed_ms = attempt_headers_elapsed_ms
                sdk_metadata = _sdk_stream_response_metadata(stream)
                retry_count = int(sdk_metadata.get("sdk_retry_count") or 0)
                status_code = sdk_metadata.get("status_code")
                provider_request_id = sdk_metadata.get("provider_request_id") or ""
                logger.info(
                    f"{get_request_log_prefix()}🤖 LLM_STREAM_HEADERS phase_cn=已收到大模型响应头 "
                    f"model={self.model} "
                    f"attempt={attempt_count} elapsed_ms={attempt_headers_elapsed_ms} "
                    f"sdk_retry_count={retry_count} "
                    f"status_code={status_code if status_code is not None else 'unknown'} "
                    f"provider_request_id={provider_request_id or 'unknown'}"
                )

                iterator = stream.__aiter__()
                while True:
                    try:
                        if first_semantic_chunk_elapsed_ms is None:
                            chunk = await _await_before_first_semantic_deadline(
                                iterator.__anext__,
                                first_semantic_deadline,
                            )
                        else:
                            chunk = await iterator.__anext__()
                    except StopAsyncIteration:
                        break

                    elapsed_since_start = _elapsed_ms(started_at)
                    has_choices = bool(getattr(chunk, "choices", None))
                    if attempt_first_raw_elapsed_ms is None:
                        attempt_first_raw_elapsed_ms = elapsed_since_start
                    if first_raw_chunk_elapsed_ms is None:
                        first_raw_chunk_elapsed_ms = elapsed_since_start
                        logger.info(
                            f"{get_request_log_prefix()}🤖 LLM_STREAM_FIRST_RAW_CHUNK phase_cn=已收到首个原始数据块 "
                            f"model={self.model} "
                            f"attempt={attempt_count} elapsed_ms={elapsed_since_start} "
                            f"has_choices={str(has_choices).lower()} "
                            f"sdk_retry_count={int(sdk_metadata.get('sdk_retry_count') or 0)}"
                        )

                    if getattr(chunk, "usage", None):
                        usage_info = {
                            "input_tokens": chunk.usage.prompt_tokens,
                            "output_tokens": chunk.usage.completion_tokens,
                            "total_tokens": chunk.usage.total_tokens
                        }

                    if not has_choices:
                        if first_semantic_chunk_elapsed_ms is None:
                            raw_chunks_before_first_semantic_count += 1
                        continue

                    delta = chunk.choices[0].delta
                    reasoning = self._extract_thinking(delta)
                    content = getattr(delta, "content", None)
                    delta_tool_calls = getattr(delta, "tool_calls", None) or []
                    semantic_type = (
                        "thinking" if reasoning
                        else "content" if content
                        else "tool_call" if delta_tool_calls
                        else ""
                    )
                    if first_semantic_chunk_elapsed_ms is None:
                        if semantic_type:
                            first_semantic_chunk_elapsed_ms = elapsed_since_start
                            logger.info(
                                f"{get_request_log_prefix()}🤖 LLM_STREAM_FIRST_SEMANTIC_CHUNK phase_cn=已收到首个有效内容 "
                                f"model={self.model} "
                                f"attempt={attempt_count} elapsed_ms={elapsed_since_start} "
                                f"semantic_type={semantic_type} "
                                f"raw_before_semantic={raw_chunks_before_first_semantic_count} "
                                f"sdk_retry_count={int(sdk_metadata.get('sdk_retry_count') or 0)}"
                            )
                        else:
                            raw_chunks_before_first_semantic_count += 1

                    if reasoning:
                        now_iso = _iso_now()
                        thinking_chunks.append(reasoning)
                        _mark_timing_span(
                            stream_timing["thinking"],
                            now_iso=now_iso,
                            elapsed_ms=elapsed_since_start,
                        )
                        yield {"type": "thinking", "chunk": reasoning}

                    if content:
                        now_iso = _iso_now()
                        content_chunks.append(content)
                        _mark_timing_span(
                            stream_timing["content"],
                            now_iso=now_iso,
                            elapsed_ms=elapsed_since_start,
                        )
                        yield {"type": "content", "chunk": content}

                    if delta_tool_calls:
                        now_iso = _iso_now()
                        _mark_timing_span(
                            tool_call_delta_span,
                            now_iso=now_iso,
                            elapsed_ms=elapsed_since_start,
                        )

                    for tc in delta_tool_calls:
                        index = getattr(tc, "index", 0) or 0
                        current = partial_tool_calls.setdefault(index, {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""}
                        })
                        call_id = getattr(tc, "id", None)
                        if call_id:
                            current["id"] = call_id
                        call_type = getattr(tc, "type", None)
                        if call_type:
                            current["type"] = call_type
                        function = getattr(tc, "function", None)
                        if function:
                            name = getattr(function, "name", None)
                            arguments = getattr(function, "arguments", None)
                            if name:
                                current["function"]["name"] += name
                            if arguments:
                                current["function"]["arguments"] += arguments
                break
            except Exception as exc:
                if isinstance(exc, _FirstSemanticChunkDeadlineExceeded):
                    first_semantic_deadline_hit = True
                exception_metadata = _sdk_stream_response_metadata(exc)
                if exception_metadata.get("sdk_retry_count") is not None:
                    sdk_metadata["sdk_retry_count"] = exception_metadata["sdk_retry_count"]
                retry_reason = _stream_retry_reason(exc)
                remaining_seconds = max(0, first_semantic_deadline - time.monotonic())
                retryable = _is_retryable_stream_error(exc)
                effective_max_retries = (
                    max(app_max_retries, 2)
                    if (retry_reason == "http_status_429" and app_max_retries > 0)
                    else app_max_retries
                )
                current_retry_delay = _stream_retry_delay_seconds(
                    exc,
                    retry_delay_seconds,
                    app_retry_count + 1,
                )
                should_retry = bool(
                    first_semantic_chunk_elapsed_ms is None
                    and retryable
                    and app_retry_count < effective_max_retries
                    and remaining_seconds
                    >= retry_min_remaining_seconds + current_retry_delay
                )
                if should_retry:
                    app_retry_count += 1
                    last_retry_reason = retry_reason
                    diagnostics = _format_llm_exception_diagnostics(exc)
                    logger.warning(
                        f"{get_request_log_prefix()}🤖 LLM_STREAM_ATTEMPT_ERROR model={self.model} "
                        f"attempt={attempt_count} phase={_stream_error_phase(attempt_headers_elapsed_ms, attempt_first_raw_elapsed_ms, first_semantic_chunk_elapsed_ms)} "
                        f"reason={retry_reason} retryable=true "
                        f"{diagnostics} "
                        f"remaining_ms={int(remaining_seconds * 1000)}"
                    )
                    logger.info(
                        f"{get_request_log_prefix()}🤖 LLM_STREAM_RETRY model={self.model} "
                        f"next_attempt={attempt_count + 1} reason={retry_reason} "
                        f"delay_ms={int(current_retry_delay * 1000)} "
                        f"remaining_ms={int(remaining_seconds * 1000)}"
                    )
                    usage_info = None
                    yield {
                        "type": "retry",
                        "attempt": attempt_count + 1,
                        "reason": retry_reason,
                    }
                else:
                    elapsed_ms = _elapsed_ms(started_at)
                    _log_stream_error(
                        exc,
                        elapsed_ms,
                        attempt_headers_elapsed_ms=attempt_headers_elapsed_ms,
                        attempt_first_raw_elapsed_ms=attempt_first_raw_elapsed_ms,
                    )
                    raise
            finally:
                await _close_stream_quietly(stream)

            if should_retry:
                if current_retry_delay > 0:
                    await asyncio.sleep(current_retry_delay)
                continue
            break

        thinking = "".join(thinking_chunks)
        self._last_thinking = thinking or None
        elapsed_ms = _elapsed_ms(started_at)
        tool_call_argument_meta = []
        for index in sorted(partial_tool_calls):
            tool_call = partial_tool_calls[index]
            function = tool_call.get("function") or {}
            raw_arguments = str(function.get("arguments") or "")
            tool_call_argument_meta.append(
                {
                    "index": index,
                    "id": str(tool_call.get("id") or ""),
                    "name": str(function.get("name") or ""),
                    "chars": len(raw_arguments),
                    "sha256": hashlib.sha256(raw_arguments.encode("utf-8")).hexdigest()[:12],
                }
            )
        if tool_call_argument_meta:
            logger.info(
                f"{get_request_log_prefix()}🤖 TOOL_ARGUMENTS_AGGREGATED "
                f"model={self.model} "
                f"calls={json.dumps(tool_call_argument_meta, ensure_ascii=False, separators=(',', ':'))}"
            )
        stream_timing["total"]["ended_at"] = _iso_now()
        stream_timing["total"]["elapsed_ms"] = elapsed_ms
        stream_timing["breakdown"] = _stream_timing_breakdown(
            total_elapsed_ms=elapsed_ms,
            first_chunk_elapsed_ms=first_semantic_chunk_elapsed_ms,
            thinking_span=stream_timing["thinking"],
            content_span=stream_timing["content"],
            tool_call_delta_span=tool_call_delta_span,
            response_headers_elapsed_ms=response_headers_elapsed_ms,
            first_raw_chunk_elapsed_ms=first_raw_chunk_elapsed_ms,
            sdk_retry_count=int(sdk_metadata.get("sdk_retry_count") or 0),
            raw_chunks_before_first_semantic_count=raw_chunks_before_first_semantic_count,
            app_retry_count=app_retry_count,
            attempt_count=attempt_count,
            first_semantic_deadline_hit=first_semantic_deadline_hit,
        )
        stream_timing["thinking"] = _public_timing_span(stream_timing["thinking"])
        stream_timing["content"] = _public_timing_span(stream_timing["content"])
        breakdown = stream_timing["breakdown"]
        logger.info(
            f"{get_request_log_prefix()}🤖 LLM_STREAM_END phase_cn=大模型流式调用完成 "
            f"model={self.model} elapsed_ms={elapsed_ms} "
            f"content_chars={sum(len(c) for c in content_chunks)} tool_calls={len(partial_tool_calls)} "
            f"request_to_headers_ms={breakdown['request_to_response_headers_ms']} "
            f"headers_to_raw_ms={breakdown['response_headers_to_first_raw_chunk_ms']} "
            f"raw_to_semantic_ms={breakdown['first_raw_chunk_to_first_semantic_chunk_ms']} "
            f"sdk_retry_count={breakdown['sdk_retry_count']} "
            f"app_retry_count={breakdown['app_retry_count']} "
            f"attempt_count={breakdown['attempt_count']} "
            f"raw_before_semantic={breakdown['raw_chunks_before_first_semantic_count']} "
            f"last_retry_reason={last_retry_reason or 'none'}"
        )
        full_content = "".join(content_chunks)
        safety_check.fire_output_safety_check(full_content)
        await schedule_llm_response_dump(
            mode="tools_stream",
            stream=True,
            model=self.model,
            task_type=task_type,
            elapsed_ms=elapsed_ms,
            response_ok=True,
            response_raw=build_synthetic_stream_raw(
                content=full_content,
                thinking=thinking or None,
                tool_calls=[partial_tool_calls[i] for i in sorted(partial_tool_calls)],
                usage_info=usage_info,
            ),
        )
        yield {
            "type": "complete",
            "content": full_content,
            "tool_calls": [partial_tool_calls[i] for i in sorted(partial_tool_calls)],
            "usage_info": usage_info,
            "thinking": thinking,
            "timing": stream_timing,
        }

    async def chat_stream(
        self,
        messages: List[Dict],
        system_prompt: str = None,
        temperature: float = None,
        tools: List[Dict] = None,
        tool_choice="auto",
        task_type: str = "",
    ) -> tuple[AsyncGenerator[str, None], dict]:
        """流式输出，返回 (内容生成器, result_dict)

        result_dict 包含: usage_info, thinking
        注意: OpenAI 流式响应可能不包含准确的 usage info，
        如果不可用，会使用字符数估算
        """
        if system_prompt:
            full_messages = [{"role": "system", "content": system_prompt}] + messages
        else:
            full_messages = messages

        kwargs = _build_chat_kwargs(
            model=self.model,
            messages=full_messages,
            temperature=temperature,
            stream=True,
            task_type=task_type,
            enable_thinking_override=enable_thinking_override,
        )

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        safety_check.fire_input_safety_check(full_messages)

        stream_started_at = time.monotonic()
        request_client = _client_with_task_options(self.client, task_type, stream=True)
        stream = await request_client.chat.completions.create(**kwargs)

        # 使用共享对象存储 usage info 和 thinking（避免 closure 问题）
        result = {"usage_info": None, "chunks": [], "thinking": None}

        async def content_generator():
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    usage = getattr(chunk, "usage", None)
                    if usage:
                        result["usage_info"] = {
                            "input_tokens": usage.prompt_tokens,
                            "output_tokens": usage.completion_tokens,
                            "total_tokens": usage.total_tokens,
                        }
                    continue
                content = getattr(getattr(choices[0], "delta", None), "content", None)
                if content:
                    result["chunks"].append(content)
                    yield content

            full_response = ''.join(result["chunks"])
            safety_check.fire_output_safety_check(full_response)

            # 流结束后，尝试获取 usage info
            if hasattr(stream, 'usage') and stream.usage:
                result["usage_info"] = {
                    "input_tokens": stream.usage.prompt_tokens,
                    "output_tokens": stream.usage.completion_tokens,
                    "total_tokens": stream.usage.total_tokens
                }
            else:
                # 流式响应没有 usage info，使用字符数估算
                full_response = ''.join(result["chunks"])
                chinese_chars = sum(1 for c in full_response if '\u4e00' <= c <= '\u9fff')
                total_chars = len(full_response)
                chinese_ratio = chinese_chars / total_chars if total_chars > 0 else 0
                if chinese_ratio < 1:
                    est_output = int(total_chars / (2 * chinese_ratio + 4 * (1 - chinese_ratio)))
                else:
                    est_output = int(total_chars / 2) if total_chars > 0 else 0
                est_input = int(est_output * 1.5)
                result["usage_info"] = {
                    "input_tokens": est_input,
                    "output_tokens": est_output,
                    "total_tokens": est_input + est_output
                }

            elapsed_ms = int((time.monotonic() - stream_started_at) * 1000)
            await schedule_llm_response_dump(
                mode="chat_stream",
                stream=True,
                model=self.model,
                task_type=task_type,
                elapsed_ms=elapsed_ms,
                response_ok=True,
                response_raw=build_synthetic_stream_raw(
                    content=full_response,
                    thinking=result.get("thinking"),
                    tool_calls=[],
                    usage_info=result.get("usage_info"),
                ),
            )

        return content_generator(), result


# 全局客户端实例
_async_client = None
_async_clients_by_model: Dict[str, AsyncLLMClient] = {}


def get_async_llm_client(model: str = None) -> AsyncLLMClient:
    """获取异步客户端。优先使用显式 model，其次跟随当前请求上下文的 model，最后回退默认模型。"""
    global _async_client
    requested = str(model or "").strip() or get_request_model()
    if not requested or requested == config.MODEL:
        if _async_client is None or getattr(_async_client, "model", None) != config.MODEL:
            _async_client = AsyncLLMClient()
        return _async_client
    cached = _async_clients_by_model.get(requested)
    if cached is None:
        cached = AsyncLLMClient(model=requested)
        _async_clients_by_model[requested] = cached
    return cached
