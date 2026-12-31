"""ESP32 设备端 MCP 协议直连桥（将硬件工具直接注册进 Qi-Agent ToolRegistry）。"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional

from core.logging_config import get_logger
from tools.base import ToolRegistry

logger = get_logger("voice_mcp")

_SAFE_TOOL_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_mcp_tool_name(raw_name: str) -> str:
    """将设备端工具名（如 self.audio_speaker.set_volume）转为 OpenAI 合法函数名。"""
    cleaned = _SAFE_TOOL_NAME_RE.sub("_", str(raw_name or "").strip()).strip("_")
    return cleaned[:64] or "device_tool"


class DeviceMCPBridge:
    """管理单台 ESP32 WebSocket 连接上的 JSON-RPC 2.0 MCP 工具发现与调用。"""

    def __init__(
        self,
        send_json: Callable[[dict], Awaitable[None]],
        *,
        session_id: str,
        call_timeout_seconds: float = 10.0,
    ):
        self._send_json = send_json
        self._session_id = session_id
        self._call_timeout = call_timeout_seconds
        self._next_id = 10
        self._pending: Dict[int, asyncio.Future] = {}
        self.tools: Dict[str, Dict[str, Any]] = {}  # safe_name -> {orig_name, description, parameters}
        self.ready_event = asyncio.Event()

    async def initialize_and_discover(self) -> None:
        """发送 MCP initialize 与 tools/list 发现设备端工具（如音量、亮度、未来 SHT40 温湿度）。"""
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "qi-agent", "version": "1.0.0"},
            },
        }
        list_payload = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {"cursor": ""},
        }
        await self._send_json(
            {"session_id": self._session_id, "type": "mcp", "payload": init_payload}
        )
        await self._send_json(
            {"session_id": self._session_id, "type": "mcp", "payload": list_payload}
        )

    def handle_incoming(self, payload: dict) -> None:
        """处理 ESP32 返回的 MCP JSON-RPC 响应。"""
        if not isinstance(payload, dict):
            return
        msg_id = payload.get("id")
        if msg_id is None:
            return
        try:
            msg_id_int = int(msg_id)
        except (TypeError, ValueError):
            return

        # 工具调用回包
        fut = self._pending.pop(msg_id_int, None)
        if fut is not None and not fut.done():
            if "error" in payload:
                fut.set_result({"error": payload["error"]})
            else:
                fut.set_result(payload.get("result", {}))
            return

        if msg_id_int == 1:
            server_info = (payload.get("result") or {}).get("serverInfo") or {}
            logger.info(
                f"[voice_mcp] 设备 MCP 已握手: name={server_info.get('name')} version={server_info.get('version')}"
            )
            return

        if msg_id_int == 2:
            tools_list = (payload.get("result") or {}).get("tools") or []
            if isinstance(tools_list, list):
                for item in tools_list:
                    if not isinstance(item, dict):
                        continue
                    orig_name = str(item.get("name") or "").strip()
                    if not orig_name:
                        continue
                    safe_name = sanitize_mcp_tool_name(orig_name)
                    raw_schema = item.get("inputSchema")
                    params = (
                        dict(raw_schema)
                        if isinstance(raw_schema, dict)
                        else {"type": "object", "properties": {}}
                    )
                    params.setdefault("type", "object")
                    params.setdefault("properties", {})
                    self.tools[safe_name] = {
                        "orig_name": orig_name,
                        "description": str(item.get("description") or f"ESP32 device tool: {orig_name}"),
                        "parameters": params,
                    }
                logger.info(
                    f"[voice_mcp] 已发现设备端 MCP 工具 ({len(self.tools)}): {sorted(self.tools.keys())}"
                )
            self.ready_event.set()

    async def call_tool(self, orig_name: str, arguments: Dict[str, Any]) -> str:
        """通过 WebSocket 同步等待 ESP32 执行本地设备工具并返回结果文本。"""
        call_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[call_id] = fut

        payload = {
            "jsonrpc": "2.0",
            "id": call_id,
            "method": "tools/call",
            "params": {
                "name": orig_name,
                "arguments": arguments or {},
            },
        }
        try:
            await self._send_json(
                {"session_id": self._session_id, "type": "mcp", "payload": payload}
            )
            result = await asyncio.wait_for(fut, timeout=self._call_timeout)
        except asyncio.TimeoutError:
            self._pending.pop(call_id, None)
            return json.dumps(
                {"success": False, "error": f"设备工具 {orig_name} 响应超时"},
                ensure_ascii=False,
            )
        except Exception as exc:
            self._pending.pop(call_id, None)
            return json.dumps(
                {"success": False, "error": f"设备工具调用异常: {exc}"},
                ensure_ascii=False,
            )

        # 提取 MCP 标准 content[].text，兼容直接返回 JSON
        if isinstance(result, dict) and isinstance(result.get("content"), list):
            texts = [
                str(block.get("text") or "")
                for block in result["content"]
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            if texts:
                return "\n".join(texts)
        return json.dumps(result, ensure_ascii=False)

    def register_into(self, registry: ToolRegistry) -> List[str]:
        """将当前连接发现的所有设备端 MCP 工具直接注入 Qi-Agent 的 ToolRegistry。"""
        registered: List[str] = []
        for safe_name, meta in self.tools.items():
            if registry.get(safe_name) is not None:
                continue
            orig_name = meta["orig_name"]

            def _make_executor(target_name: str):
                async def _exec(**kwargs):
                    return await self.call_tool(target_name, kwargs)

                return _exec

            registry.register(
                name=safe_name,
                description=meta["description"],
                parameters=meta["parameters"],
                func=_make_executor(orig_name),
            )
            registered.append(safe_name)
        return registered

    def cancel_all(self) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.cancel()
        self._pending.clear()
