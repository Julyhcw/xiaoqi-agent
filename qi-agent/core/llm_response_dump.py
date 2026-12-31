"""Opt-in provider response diagnostics with content and arguments removed."""
import contextvars
import json
from datetime import datetime
from typing import Any, Dict, Optional

import config
from core.logging_config import get_logger
from core.request_context import current_request_context, get_request_log_prefix

_logger = get_logger("llm_client")

_fallback_call_seq: contextvars.ContextVar[int] = contextvars.ContextVar(
    "llm_dump_fallback_call_seq",
    default=0,
)


def completion_to_dict(completion) -> Optional[Dict]:
    """将 OpenAI Completion 转为可 JSON 序列化的 dict。"""
    if completion is None:
        return None
    if hasattr(completion, "model_dump"):
        return completion.model_dump(mode="json")
    if hasattr(completion, "dict"):
        return completion.dict()
    try:
        return json.loads(completion.model_dump_json())
    except Exception:
        return None


def build_synthetic_stream_raw(
    *,
    content: str,
    thinking: Optional[str],
    tool_calls: list,
    usage_info: Optional[Dict],
) -> Dict:
    """流式场景下拼出与 ChatCompletion 形态接近的 synthetic raw。"""
    message: Dict[str, Any] = {"role": "assistant", "content": content or None}
    if thinking:
        message["reasoning_content"] = thinking
    if tool_calls:
        message["tool_calls"] = tool_calls
    finish_reason = "tool_calls" if tool_calls else "stop"
    raw: Dict[str, Any] = {
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
    }
    if usage_info:
        raw["usage"] = {
            "prompt_tokens": usage_info.get("input_tokens"),
            "completion_tokens": usage_info.get("output_tokens"),
            "total_tokens": usage_info.get("total_tokens"),
        }
    return raw


def _next_call_seq() -> int:
    ctx = current_request_context.get()
    if ctx is not None:
        ctx.llm_call_seq += 1
        return ctx.llm_call_seq
    seq = _fallback_call_seq.get() + 1
    _fallback_call_seq.set(seq)
    return seq


def build_llm_response_record(
    *,
    mode: str,
    stream: bool,
    model: str,
    task_type: str,
    elapsed_ms: int,
    response_ok: bool,
    response_raw: Optional[Dict],
    error: Optional[str] = None,
) -> Dict:
    ctx = current_request_context.get()
    return {
        "ts": datetime.now().isoformat(),
        "trace_id": getattr(ctx, "trace_id", "") or "",
        "user_id": getattr(ctx, "user_id", "") or "",
        "session_id": getattr(ctx, "session_id", "") or "",
        "call_seq": _next_call_seq(),
        "mode": mode,
        "stream": stream,
        "model": model,
        "task_type": task_type or "",
        "elapsed_ms": max(0, int(elapsed_ms or 0)),
        "response": {
            "ok": response_ok,
            "raw": response_raw,
            "error": error,
        },
    }


def _diagnostic_metadata(raw):
    if not isinstance(raw, dict):
        return None
    choices = []
    for choice in raw.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or {}
        choices.append({
            "finish_reason": choice.get("finish_reason") if choice.get("finish_reason") in {
                "stop", "length", "tool_calls", "content_filter", "function_call",
            } else "other",
            "content_chars": len(str(message.get("content") or "")),
            "reasoning_chars": len(str(message.get("reasoning_content") or "")),
            "tool_calls": len(message.get("tool_calls") or []),
        })
    usage = raw.get("usage") or {}
    return {
        "choices": choices,
        "usage": {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                  if type(usage.get(key)) is int},
    }


def write_llm_response_dump(record: Dict) -> None:
    try:
        response = record.get("response") or {}
        raw_json = json.dumps(_diagnostic_metadata(response.get("raw")), ensure_ascii=False)
        error = response.get("error")
        error_part = " error_present=True" if error else ""
        _logger.info(
            f"{get_request_log_prefix()}🤖 LLM_RAW_RESPONSE "
            f"call_seq={record['call_seq']} mode={record['mode']} "
            f"stream={record['stream']} model={record['model']} "
            f"task_type={record.get('task_type') or ''} "
            f"elapsed_ms={record['elapsed_ms']} "
            f"response_ok={response.get('ok')}{error_part} "
            f"raw={raw_json}"
        )
    except Exception as exc:
        _logger.warning(
            f"{get_request_log_prefix()}🤖 LLM_RAW_RESPONSE_DUMP_FAILED "
            f"call_seq={record.get('call_seq')} mode={record.get('mode')} "
            f"stream={record.get('stream')} model={record.get('model')} "
            f"error={type(exc).__name__}"
        )


def maybe_dump_llm_response(
    *,
    mode: str,
    stream: bool,
    model: str,
    task_type: str = "",
    elapsed_ms: int,
    response_ok: bool,
    response_raw: Optional[Dict],
    error: Optional[str] = None,
) -> None:
    if not config.LLM_DUMP_ENABLED:
        return
    record = build_llm_response_record(
        mode=mode,
        stream=stream,
        model=model,
        task_type=task_type,
        elapsed_ms=elapsed_ms,
        response_ok=response_ok,
        response_raw=response_raw,
        error=error,
    )
    write_llm_response_dump(record)


async def schedule_llm_response_dump(
    *,
    mode: str,
    stream: bool,
    model: str,
    task_type: str = "",
    elapsed_ms: int,
    response_ok: bool,
    response_raw: Optional[Dict],
    error: Optional[str] = None,
) -> None:
    if not config.LLM_DUMP_ENABLED:
        return
    record = build_llm_response_record(
        mode=mode,
        stream=stream,
        model=model,
        task_type=task_type,
        elapsed_ms=elapsed_ms,
        response_ok=response_ok,
        response_raw=response_raw,
        error=error,
    )
    write_llm_response_dump(record)
