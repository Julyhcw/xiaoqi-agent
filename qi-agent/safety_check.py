import asyncio
import json
from typing import List, Dict

import httpx

import config
from core.logging_config import get_logger
from core.request_context import current_request_context, get_request_log_prefix
from core.runtime_monitor import create_monitored_task

logger = get_logger("safety_check")
_LOG_BASE64_PREVIEW_CHARS = 64


def _safety_http_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        connect=max(float(getattr(config, "SAFETY_CHECK_CONNECT_TIMEOUT_SECONDS", 5)), 0.01),
        pool=max(float(getattr(config, "SAFETY_CHECK_POOL_TIMEOUT_SECONDS", 5)), 0.01),
        write=max(float(getattr(config, "SAFETY_CHECK_WRITE_TIMEOUT_SECONDS", 5)), 0.01),
        read=max(float(getattr(config, "SAFETY_CHECK_READ_TIMEOUT_SECONDS", 5)), 0.01),
    )


def _get_last_user_message(messages: List[Dict]) -> Dict | None:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg
    return None


def _extract_text_from_message(msg: Dict) -> str | None:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content.strip() or None
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                t = part.get("text", "")
                if t.strip():
                    parts.append(t.strip())
        return " ".join(parts) if parts else None
    return None


def _extract_images_from_message(msg: Dict) -> List[str]:
    images = []
    content = msg.get("content", "")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                if url:
                    images.append(url)
    return images


def _current_username() -> str:
    ctx = current_request_context.get()
    if ctx is None:
        return ""
    return str(getattr(ctx, "user_id", "") or "")


def _preview_content(content: str) -> str:
    marker = "base64,"
    idx = content.find(marker)
    if idx < 0:
        return content
    prefix = content[: idx + len(marker)]
    b64 = content[idx + len(marker) :]
    if len(b64) <= _LOG_BASE64_PREVIEW_CHARS:
        return content
    return f"{prefix}{b64[:_LOG_BASE64_PREVIEW_CHARS]}...[truncated,len={len(b64)}]"


def _payload_for_log(payload: dict) -> dict:
    preview = dict(payload)
    message = payload.get("Message")
    if isinstance(message, dict):
        message = dict(message)
        content = message.get("Content")
        if isinstance(content, str):
            message["Content"] = _preview_content(content)
        preview["Message"] = message
    return preview


def _build_payload(role: str, content: str, content_type: int) -> dict:
    return {
        "Scene": config.SAFETY_CHECK_SCENE,
        "Extensions": {
            "user_custom_info": json.dumps(
                {"Username": _current_username()},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        },
        "MsgID": "",
        "UseStream": 0,
        "History": [],
        "Message": {
            "Role": role,
            "Content": content,
            "ContentType": content_type,
        },
    }


async def _post_safety_check(payload: dict):
    if not config.SAFETY_CHECK_URL:
        return

    headers = {
        "x-api-key": config.SAFETY_CHECK_API_KEY,
        "Content-Type": "application/json",
    }

    try:
        logger.info(
            f"{get_request_log_prefix()}🛡️ safety_check request: payload={_payload_for_log(payload)}"
        )
        async with httpx.AsyncClient(timeout=_safety_http_timeout()) as client:
            resp = await client.post(config.SAFETY_CHECK_URL, json=payload, headers=headers)
            logger.info(
                f"{get_request_log_prefix()}🛡️ safety_check response: status={resp.status_code}, body={resp.text}"
            )
    except httpx.TimeoutException as exc:
        timeout_kind = {
            httpx.PoolTimeout: "pool",
            httpx.ConnectTimeout: "connect",
            httpx.WriteTimeout: "write",
            httpx.ReadTimeout: "read",
        }.get(type(exc), "unknown")
        logger.warning(
            f"{get_request_log_prefix()}🛡️ safety_check failed: "
            f"timeout_kind={timeout_kind} error={type(exc).__name__}: {exc}"
        )
    except Exception as e:
        logger.warning(f"{get_request_log_prefix()}🛡️ safety_check failed: {e}")


def _fire(role: str, content: str, content_type: int):
    if not config.SAFETY_CHECK_ENABLED:
        return
    if not content or not content.strip():
        return

    payload = _build_payload(role, content, content_type)
    try:
        asyncio.get_running_loop()
        create_monitored_task(
            _post_safety_check(payload),
            name=f"safety-check:{role}:{payload.get('sessionId', '')}",
            log=logger,
        )
    except RuntimeError:
        logger.warning("🛡️ safety_check: 无运行中的事件循环，跳过安全检查")


def fire_input_safety_check(messages: List[Dict]):
    if not config.SAFETY_CHECK_ENABLED or not messages:
        return

    msg = _get_last_user_message(messages)
    if msg is None:
        return

    text = _extract_text_from_message(msg)
    if text:
        _fire("user", text, 1)

    for image in _extract_images_from_message(msg):
        _fire("user", image, 3)


def fire_output_safety_check(response_text: str):
    if not config.SAFETY_CHECK_ENABLED or not response_text or not response_text.strip():
        return

    _fire("assistant", response_text, 1)
