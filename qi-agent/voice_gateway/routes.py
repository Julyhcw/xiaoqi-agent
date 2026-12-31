"""ESP32 小智硬件直连路由：OTA（GET/POST /xiaozhi/ota/）与 WebSocket（/xiaozhi/v1/）。"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Optional

from fastapi import APIRouter, Request, WebSocket
from fastapi.responses import JSONResponse, PlainTextResponse

import config
from core.logging_config import get_logger
from voice_gateway.session import VoiceSession

logger = get_logger("voice_routes")

router = APIRouter(tags=["voice-gateway"])

_voice_agent_runner: Optional[Callable[..., Any]] = None


def set_voice_agent_runner(runner: Callable[..., Any]) -> None:
    global _voice_agent_runner
    _voice_agent_runner = runner


def _resolve_public_ws_url(request: Request) -> str:
    configured = str(getattr(config, "VOICE_PUBLIC_WS_URL", "") or "").strip()
    if configured:
        return configured
    scheme = "wss" if request.url.scheme == "https" else "ws"
    host = request.headers.get("host") or request.url.netloc or "127.0.0.1:8003"
    return f"{scheme}://{host}/xiaozhi/v1/"


@router.get("/xiaozhi/ota/")
async def ota_health(request: Request):
    ws_url = _resolve_public_ws_url(request)
    return PlainTextResponse(
        f"OTA接口运行正常，向设备发送的websocket地址是：{ws_url}"
    )


@router.post("/xiaozhi/ota/")
async def ota_check(request: Request):
    device_id = (request.headers.get("device-id") or "").strip()
    client_id = (request.headers.get("client-id") or "").strip()
    body_bytes = await request.body()
    body_json: dict[str, Any] = {}
    if body_bytes:
        try:
            parsed = json.loads(body_bytes.decode("utf-8", errors="ignore"))
            if isinstance(parsed, dict):
                body_json = parsed
        except Exception:
            pass

    app_info = body_json.get("application") if isinstance(body_json.get("application"), dict) else {}
    device_version = (
        request.headers.get("device-version")
        or request.headers.get("firmware-version")
        or str(app_info.get("version") or "").strip()
        or "0.0.0"
    )
    tz_hours = int(getattr(config, "VOICE_TIMEZONE_OFFSET_HOURS", 8))
    ws_url = _resolve_public_ws_url(request)

    logger.info(
        f"[voice_ota] OTA请求 device_id={device_id or 'unknown'} "
        f"client_id={client_id or 'unknown'} version={device_version} -> ws={ws_url}"
    )

    return JSONResponse(
        {
            "server_time": {
                "timestamp": int(round(time.time() * 1000)),
                "timezone_offset": tz_hours * 60,
            },
            "firmware": {
                "version": device_version,
                "url": "",
            },
            "websocket": {
                "url": ws_url,
                "token": "",
            },
        }
    )


def _extract_client_ip(websocket: WebSocket) -> str:
    xff = (websocket.headers.get("x-forwarded-for") or "").strip()
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    xri = (websocket.headers.get("x-real-ip") or "").strip()
    if xri:
        return xri
    if websocket.client and websocket.client.host:
        return str(websocket.client.host).strip()
    return ""


@router.websocket("/xiaozhi/v1/")
async def voice_websocket_endpoint(websocket: WebSocket):
    if _voice_agent_runner is None:
        await websocket.close(code=1011, reason="voice runner not initialized")
        return
    await websocket.accept()
    device_id = (websocket.headers.get("device-id") or "").strip()
    client_id = (websocket.headers.get("client-id") or "").strip()
    client_ip = _extract_client_ip(websocket)
    session = VoiceSession(
        websocket,
        device_id=device_id,
        client_id=client_id,
        client_ip=client_ip,
        agent_turn_runner=_voice_agent_runner,
    )
    await session.run()
