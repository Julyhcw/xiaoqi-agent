"""OpenAI 兼容流式适配层（供 xiaozhi-esp32-server 及标准 OpenAI SDK 调用）。

路由：
- GET  /v1/models
- POST /v1/chat/completions（支持 stream=true SSE、stream=false、语音口语清洗、断连取消、外部 MCP tools 透传）
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import re
import time
import uuid
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

import config
from core.logging_config import get_logger
from tools.base import ToolRegistry

logger = get_logger("openai_compat")

router = APIRouter(prefix="/v1", tags=["openai-compat"])

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_RAW_URL_RE = re.compile(r"https?://[^\s)）\]】>]+")
_HEADING_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_BULLET_RE = re.compile(r"(?m)^[ \t]*[-*+][ \t]+")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\n?")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class OpenAIChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Any = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class OpenAIChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: List[OpenAIChatMessage] = Field(..., min_length=1)
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    user: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None


def clean_markdown_for_tts(text: str) -> str:
    """将常见 Markdown 符号与网址清洗为适合语音合成的自然文本。"""
    if not text:
        return ""
    out = _CODE_FENCE_RE.sub("", text)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _RAW_URL_RE.sub("", out)
    out = _HEADING_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    out = out.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    return out


class VoiceStreamTextCleaner:
    """跨 chunk 安全过滤 Markdown 符号，避免流式边界漏出残留星号或链接。"""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._buf = ""

    def _safe_split_index(self, text: str) -> int:
        # 若末尾可能存在未闭合的 Markdown 标记/链接/URL，暂缓输出尾部极小窗口
        if not text:
            return 0
        # 未闭合的 [text](url)
        last_lbracket = text.rfind("[")
        if last_lbracket != -1 and text.find(")", last_lbracket) == -1 and len(text) - last_lbracket <= 96:
            return last_lbracket
        # 可能处于 http://... 链接中
        for prefix in ("https://", "http://"):
            idx = text.rfind(prefix)
            if idx != -1 and not re.search(r"[\s)）\]】>]", text[idx:]) and len(text) - idx <= 128:
                return idx
        # 尾部单字符可能组成 ** / __ / ~~ / ``` / 行首 # 或 -
        tail_hold = 0
        for ch in reversed(text):
            if ch in "*_~`#\n -":
                tail_hold += 1
                if tail_hold >= 4:
                    break
            else:
                break
        return max(0, len(text) - tail_hold)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self.enabled:
            return chunk
        self._buf += chunk
        cut = self._safe_split_index(self._buf)
        if cut <= 0:
            return ""
        emit_raw = self._buf[:cut]
        self._buf = self._buf[cut:]
        return clean_markdown_for_tts(emit_raw)

    def flush(self) -> str:
        if not self._buf:
            return ""
        rem = self._buf
        self._buf = ""
        return clean_markdown_for_tts(rem) if self.enabled else rem


def _sanitize_identifier(raw: Optional[str], default: str, max_len: int = 64) -> str:
    text = str(raw or "").strip()
    if not text:
        return default
    cleaned = _SAFE_ID_RE.sub("_", text).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        return default
    return cleaned[:max_len]


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def _verify_api_key(request: Request) -> None:
    expected = getattr(config, "OPENAI_COMPAT_API_KEY", "").strip()
    if not expected:
        return
    auth = request.headers.get("authorization", "").strip()
    token = ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    elif auth:
        token = auth
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail={"error": {"message": "Invalid API key", "type": "authentication_error"}},
        )


def _resolve_identity(request: Request, body: OpenAIChatCompletionRequest) -> Tuple[str, str]:
    default_user = getattr(config, "OPENAI_COMPAT_DEFAULT_USER_ID", "xiaozhi_default")
    raw_user = (
        request.headers.get("x-user-id")
        or request.headers.get("x-device-id")
        or body.user
        or default_user
    )
    user_id = _sanitize_identifier(raw_user, default_user)
    raw_session = request.headers.get("x-session-id") or f"voice_{user_id}"
    session_id = _sanitize_identifier(raw_session, f"voice_{user_id}")
    return user_id, session_id


def _resolve_model_name(requested: Optional[str]) -> str:
    req = str(requested or "").strip()
    if req and req in getattr(config, "LLM_MODELS", {}):
        return req
    if req and req != config.MODEL:
        logger.warning(f"[openai_compat] requested model={req!r} not in LLM_MODELS, fallback to default={config.MODEL!r}")
    return config.MODEL


def _register_external_tools(
    registry: ToolRegistry,
    external_tools: Optional[List[Dict[str, Any]]],
    captured_calls: List[Dict[str, Any]],
) -> List[str]:
    """将请求携带的外部工具（如 ESP32 设备端 MCP 工具）临时挂载到 per-request registry。"""
    if not external_tools:
        return []
    registered: List[str] = []
    for item in external_tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if item.get("type") == "function" else item
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name or registry.get(name) is not None:
            continue
        description = str(fn.get("description") or f"External device tool: {name}")
        parameters = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {
            "type": "object",
            "properties": {},
        }

        def _make_stub(tool_name: str):
            async def _external_stub(**kwargs):
                call_id = f"call_{uuid.uuid4().hex[:16]}"
                captured_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(kwargs, ensure_ascii=False),
                    },
                })
                return "__EXTERNAL_TOOL_HANDOFF__"

            return _external_stub

        registry.register(
            name=name,
            description=description,
            parameters=parameters,
            func=_make_stub(name),
        )
        registered.append(name)
    return registered


def _extract_turn_payload(
    messages: List[OpenAIChatMessage],
) -> Tuple[str, List[Dict[str, Any]], str]:
    """解析 OpenAI messages：返回 (latest_user_text, trailing_tool_exchange, extra_system_text)。"""
    system_parts = [
        _extract_text_content(m.content).strip()
        for m in messages
        if m.role == "system" and _extract_text_content(m.content).strip()
    ]
    extra_system = "\n".join(system_parts)

    # 检测是否为外部 tool_calls 执行完成后的回传轮次（末尾为 role=="tool"）
    trailing_exchange: List[Dict[str, Any]] = []
    if messages and messages[-1].role == "tool":
        idx = len(messages) - 1
        while idx >= 0 and messages[idx].role == "tool":
            idx -= 1
        if idx >= 0 and messages[idx].role == "assistant" and messages[idx].tool_calls:
            for msg in messages[idx:]:
                d: Dict[str, Any] = {"role": msg.role, "content": _extract_text_content(msg.content)}
                if msg.tool_calls:
                    d["tool_calls"] = msg.tool_calls
                if msg.tool_call_id:
                    d["tool_call_id"] = msg.tool_call_id
                if msg.name:
                    d["name"] = msg.name
                trailing_exchange.append(d)

    latest_user_text = ""
    for msg in reversed(messages):
        if msg.role == "user":
            latest_user_text = _extract_text_content(msg.content).strip()
            if latest_user_text:
                break

    return latest_user_text, trailing_exchange, extra_system


def _format_sse_chunk(
    completion_id: str,
    created: int,
    model: str,
    *,
    delta: Dict[str, Any],
    finish_reason: Optional[str] = None,
) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _build_non_stream_response(
    completion_id: str,
    created: int,
    model: str,
    *,
    content: Optional[str] = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    finish_reason: str = "stop",
    usage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    u = usage or {}
    prompt_tokens = int(u.get("input_tokens") or 0)
    completion_tokens = int(u.get("output_tokens") or 0)
    total_tokens = int(u.get("total_tokens") or (prompt_tokens + completion_tokens))
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


# 工厂钩子：由 main.py 启动时注入，避免循环导入并便于单元测试 mock
_agent_turn_runner: Optional[Callable[..., Any]] = None


def set_agent_turn_runner(runner: Callable[..., Any]) -> None:
    global _agent_turn_runner
    _agent_turn_runner = runner


@router.get("/models")
async def list_openai_models(request: Request):
    _verify_api_key(request)
    created = int(time.time())
    models = list(getattr(config, "LLM_MODELS", {}).keys())
    if config.MODEL and config.MODEL not in models:
        models.insert(0, config.MODEL)
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": created,
                "owned_by": "qi-agent",
            }
            for model_id in models
        ],
    }


@router.post("/chat/completions")
async def create_chat_completion(request: Request, body: OpenAIChatCompletionRequest):
    _verify_api_key(request)
    if _agent_turn_runner is None:
        raise HTTPException(status_code=503, detail="OpenAI compat runner not initialized")

    user_id, session_id = _resolve_identity(request, body)
    model_name = _resolve_model_name(body.model)
    user_text, trailing_tool_exchange, extra_system = _extract_turn_payload(body.messages)

    if not user_text and not trailing_tool_exchange:
        raise HTTPException(status_code=400, detail="messages 缺少有效的用户输入")

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    strip_md = getattr(config, "OPENAI_COMPAT_STRIP_MARKDOWN", True)

    if not body.stream:
        cleaner = VoiceStreamTextCleaner(enabled=strip_md)
        chunks: List[str] = []
        external_calls: List[Dict[str, Any]] = []
        usage_info: Optional[Dict[str, Any]] = None

        async for event in _agent_turn_runner(
            user_id=user_id,
            session_id=session_id,
            user_text=user_text,
            model=model_name,
            external_tools=body.tools,
            trailing_tool_exchange=trailing_tool_exchange,
            extra_system=extra_system,
            is_disconnected=request.is_disconnected,
        ):
            etype = event.get("type")
            if etype == "content":
                cleaned = cleaner.feed(str(event.get("chunk") or ""))
                if cleaned:
                    chunks.append(cleaned)
            elif etype == "external_tool_calls":
                external_calls = list(event.get("tool_calls") or [])
                break
            elif etype == "done":
                usage_info = event.get("usage_info")
                if not chunks and event.get("response"):
                    chunks.append(cleaner.feed(str(event.get("response"))))
            elif etype == "error":
                raise HTTPException(status_code=500, detail=str(event.get("error") or "Agent execution failed"))

        tail = cleaner.flush()
        if tail:
            chunks.append(tail)

        if external_calls:
            return _build_non_stream_response(
                completion_id,
                created,
                model_name,
                content=None,
                tool_calls=external_calls,
                finish_reason="tool_calls",
                usage=usage_info,
            )

        return _build_non_stream_response(
            completion_id,
            created,
            model_name,
            content="".join(chunks),
            finish_reason="stop",
            usage=usage_info,
        )

    async def sse_generator() -> AsyncGenerator[str, None]:
        cleaner = VoiceStreamTextCleaner(enabled=strip_md)
        emitted_any = False
        yield _format_sse_chunk(completion_id, created, model_name, delta={"role": "assistant"})

        try:
            async for event in _agent_turn_runner(
                user_id=user_id,
                session_id=session_id,
                user_text=user_text,
                model=model_name,
                external_tools=body.tools,
                trailing_tool_exchange=trailing_tool_exchange,
                extra_system=extra_system,
                is_disconnected=request.is_disconnected,
            ):
                if await request.is_disconnected():
                    logger.info(f"[openai_compat] client disconnected (barge-in): user={user_id} session={session_id}")
                    return
                etype = event.get("type")
                if etype == "content":
                    cleaned = cleaner.feed(str(event.get("chunk") or ""))
                    if cleaned:
                        emitted_any = True
                        yield _format_sse_chunk(
                            completion_id,
                            created,
                            model_name,
                            delta={"content": cleaned},
                        )
                elif etype == "external_tool_calls":
                    calls = list(event.get("tool_calls") or [])
                    delta_calls = [
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }
                        for idx, tc in enumerate(calls)
                    ]
                    yield _format_sse_chunk(
                        completion_id,
                        created,
                        model_name,
                        delta={"tool_calls": delta_calls},
                        finish_reason="tool_calls",
                    )
                    yield "data: [DONE]\n\n"
                    return
                elif etype == "done":
                    if not emitted_any and event.get("response"):
                        fallback_chunk = cleaner.feed(str(event.get("response")))
                        if fallback_chunk:
                            emitted_any = True
                            yield _format_sse_chunk(
                                completion_id,
                                created,
                                model_name,
                                delta={"content": fallback_chunk},
                            )
                elif etype == "error":
                    err_msg = str(event.get("error") or "Agent 执行异常")
                    logger.error(f"[openai_compat] stream error: {err_msg}")
                    yield _format_sse_chunk(
                        completion_id,
                        created,
                        model_name,
                        delta={"content": "抱歉，刚刚出了点小问题，请再说一遍。"},
                        finish_reason="stop",
                    )
                    yield "data: [DONE]\n\n"
                    return

            tail = cleaner.flush()
            if tail:
                yield _format_sse_chunk(completion_id, created, model_name, delta={"content": tail})
            yield _format_sse_chunk(completion_id, created, model_name, delta={}, finish_reason="stop")
            yield "data: [DONE]\n\n"
        except asyncio.CancelledError:
            logger.info(f"[openai_compat] stream cancelled: user={user_id} session={session_id}")
            raise
        except Exception as exc:
            logger.opt(exception=exc).error(f"[openai_compat] unexpected stream exception: {exc}")
            with contextlib.suppress(Exception):
                yield _format_sse_chunk(
                    completion_id,
                    created,
                    model_name,
                    delta={"content": "抱歉，处理时遇到异常，请稍后再试。"},
                    finish_reason="stop",
                )
                yield "data: [DONE]\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
