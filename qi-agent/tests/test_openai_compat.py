"""OpenAI 兼容接口（/v1/models、/v1/chat/completions）与语音模式 Prompt 单元测试。"""
from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

import config
import main
from api import openai_compat_routes
from api.openai_compat_routes import (
    VoiceStreamTextCleaner,
    _sanitize_identifier,
    clean_markdown_for_tts,
)


def test_markdown_cleaner_handles_split_chunks():
    cleaner = VoiceStreamTextCleaner(enabled=True)
    parts = [
        "### 今日",
        "天气\n- **上海",
        "**：晴，查看[详情](https://example.com/a) 或 https://foo.bar/x `15度`",
    ]
    out = "".join(cleaner.feed(p) for p in parts) + cleaner.flush()
    assert "**" not in out
    assert "###" not in out
    assert "`" not in out
    assert "https://" not in out
    assert "上海" in out
    assert "详情" in out
    assert "15度" in out


def test_clean_markdown_passthrough_plain_chinese():
    text = "今天室内温度24.5度，湿度48%，非常舒适。"
    assert clean_markdown_for_tts(text) == text


def test_sanitize_identifier_blocks_traversal():
    assert _sanitize_identifier("../../etc/passwd", "fallback") == "etc_passwd"
    assert _sanitize_identifier("...", "fallback") == "fallback"
    assert _sanitize_identifier("device:aa:bb:cc", "fallback") == "device_aa_bb_cc"


def test_voice_mode_system_prompt_removes_enterprise_brand(monkeypatch, tmp_path):
    import storage.user_space as user_space_mod

    monkeypatch.setattr(config, "USER_SPACE_BASE", str(tmp_path))
    monkeypatch.setattr(user_space_mod, "_user_space", None)

    monkeypatch.setattr(config, "VOICE_ASSISTANT_MODE", True)
    prompt = main.build_system_prompt(user_id="test_voice_user")
    assert "平安融易" not in prompt
    assert "揽客" not in prompt
    assert "web_search" in prompt
    assert "Markdown" in prompt

    monkeypatch.setattr(config, "VOICE_ASSISTANT_MODE", False)
    biz_prompt = main.build_system_prompt(user_id="test_voice_user")
    assert "平安融易" in biz_prompt


@pytest.mark.asyncio
async def test_run_openai_compat_turn_bridge_and_session_persistence(monkeypatch, tmp_path):
    """端到端验证 main._run_openai_compat_turn：真实走 create_agent + SessionManager + 外部工具注册。"""
    import storage.session_manager as sm_mod
    import storage.user_space as us_mod

    monkeypatch.setattr(config, "USER_SPACE_BASE", str(tmp_path))
    monkeypatch.setattr(config, "VOICE_ASSISTANT_MODE", True)
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", True)
    monkeypatch.setattr(config, "SESSION_CROSS_NODE_LEASE_ENABLED", False)
    monkeypatch.setattr(us_mod, "_user_space", None)
    monkeypatch.setattr(sm_mod, "_session_manager", None)

    captured_tool_names = []

    async def fake_chat_stream_events(self, user_message, **kwargs):
        captured_tool_names.extend(sorted(self.registry.tools.keys()))
        yield {"type": "content", "chunk": "屋里现在很舒服。"}
        yield {"type": "done", "response": "屋里现在很舒服。", "usage_info": {"input_tokens": 5, "output_tokens": 6}}

    monkeypatch.setattr(main.AgentLoop, "chat_stream_events", fake_chat_stream_events)

    events = []
    async for ev in main._run_openai_compat_turn(
        user_id="dev_esp32",
        session_id="voice_dev_esp32",
        user_text="帮我查一下今天北京的新闻",
        model=config.MODEL,
        external_tools=[
            {
                "type": "function",
                "function": {
                    "name": "self_sensor_get_environment",
                    "description": "获取温湿度",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    ):
        events.append(ev)

    assert "web_search" in captured_tool_names
    assert "self_sensor_get_environment" in captured_tool_names
    assert "parse_phone_numbers" not in captured_tool_names
    assert any(e.get("type") == "done" and "舒服" in e.get("response", "") for e in events)

    sess = sm_mod.get_session_manager().get_session("dev_esp32", "voice_dev_esp32")
    assert sess is not None
    msgs = sm_mod.get_session_manager().get_messages_from_session(sess, limit=10)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"


def test_v1_models_auth_and_list(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_COMPAT_API_KEY", "secret-token-123")
    client = TestClient(main.app)

    r_unauth = client.get("/v1/models")
    assert r_unauth.status_code == 401

    r_wrong = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    assert r_wrong.status_code == 401

    r_ok = client.get("/v1/models", headers={"Authorization": "Bearer secret-token-123"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["object"] == "list"
    ids = [item["id"] for item in body["data"]]
    assert config.MODEL in ids


def test_v1_chat_completions_non_stream_and_stream(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_COMPAT_API_KEY", "test-key")
    monkeypatch.setattr(config, "OPENAI_COMPAT_STRIP_MARKDOWN", True)
    captured = {}

    async def fake_runner(**kwargs):
        captured.update(kwargs)
        yield {"type": "content", "chunk": "**今天"}
        yield {"type": "content", "chunk": "**天气晴朗，约 `22` 度。"}
        yield {
            "type": "done",
            "response": "**今天**天气晴朗，约 `22` 度。",
            "usage_info": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
        }

    orig_runner = openai_compat_routes._agent_turn_runner
    openai_compat_routes.set_agent_turn_runner(fake_runner)
    try:
        client = TestClient(main.app)
        headers = {
            "Authorization": "Bearer test-key",
            "X-Device-Id": "68:ee:8f:4c:31:04",
        }

        # Non-streaming
        resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": config.MODEL,
                "messages": [{"role": "user", "content": "今天天气怎么样"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["choices"][0]["message"]["content"] == "今天天气晴朗，约 22 度。"
        assert data["usage"]["total_tokens"] == 20
        assert captured["user_id"] == "68_ee_8f_4c_31_04"

        # Streaming SSE
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": config.MODEL,
                "messages": [{"role": "user", "content": "今天天气怎么样"}],
                "stream": True,
            },
        ) as sresp:
            assert sresp.status_code == 200
            raw_lines = [line for line in sresp.iter_lines() if line.startswith("data: ")]

        assert raw_lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[6:]) for line in raw_lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert text == "今天天气晴朗，约 22 度。"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    finally:
        openai_compat_routes.set_agent_turn_runner(orig_runner)


def test_v1_chat_completions_external_mcp_tool_passthrough(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_COMPAT_API_KEY", "")
    seen_kwargs = []

    async def fake_runner(**kwargs):
        seen_kwargs.append(kwargs)
        if kwargs.get("trailing_tool_exchange"):
            yield {"type": "content", "chunk": "现在屋里24.5度，湿度48%。"}
            yield {"type": "done", "response": "现在屋里24.5度，湿度48%。"}
            return
        yield {
            "type": "external_tool_calls",
            "tool_calls": [
                {
                    "id": "call_sht40_001",
                    "type": "function",
                    "function": {
                        "name": "self_sensor_get_environment",
                        "arguments": "{}",
                    },
                }
            ],
        }

    orig_runner = openai_compat_routes._agent_turn_runner
    openai_compat_routes.set_agent_turn_runner(fake_runner)
    try:
        client = TestClient(main.app)
        esp_tools = [
            {
                "type": "function",
                "function": {
                    "name": "self_sensor_get_environment",
                    "description": "读取室内温湿度",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        # 1st call: agent hands off external ESP32 tool_call to xiaozhi-esp32-server
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": config.MODEL,
                "messages": [{"role": "user", "content": "屋里几度"}],
                "tools": esp_tools,
                "stream": False,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["choices"][0]["finish_reason"] == "tool_calls"
        assert d1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "self_sensor_get_environment"

        # 2nd call: gateway sends back ESP32 sensor reading as role=tool
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": config.MODEL,
                "messages": [
                    {"role": "user", "content": "屋里几度"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": d1["choices"][0]["message"]["tool_calls"],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_sht40_001",
                        "content": '{"temperature_c": 24.5, "humidity_rh": 48}',
                    },
                ],
                "tools": esp_tools,
                "stream": False,
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["choices"][0]["finish_reason"] == "stop"
        assert "24.5" in d2["choices"][0]["message"]["content"]
        assert len(seen_kwargs[-1]["trailing_tool_exchange"]) == 2
    finally:
        openai_compat_routes.set_agent_turn_runner(orig_runner)


def test_exposed_api_routes_trimmed_to_expected_surface():
    """验证 qi-agent 仅暴露 /health、/v1/models、/v1/chat/completions 与 /xiaozhi/ota/ HTTP 路径。"""
    import main

    paths = set(main.app.openapi().get("paths", {}).keys())
    assert paths == {"/health", "/v1/models", "/v1/chat/completions", "/xiaozhi/ota/"}

    client = TestClient(main.app)
    assert client.get("/health").status_code == 200
    assert client.post("/chat", json={"message": "hi"}).status_code == 404
    assert client.post("/chat/stream", json={"message": "hi"}).status_code == 404
    assert client.get("/approval/policy").status_code == 404
    assert client.get("/admin/status").status_code == 404
    assert client.post("/skills/reload").status_code == 404
