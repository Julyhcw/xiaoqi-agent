import json
from types import SimpleNamespace

import pytest

import main
from core.agent_loop import AgentLoop
from storage.file_memory_manager import FileMemoryManager
from storage.user_space import UserSpace
from core.request_context import RequestContext, current_request_context
from tools.base import ToolRegistry
from tools.memory_tools import register_memory_tools
from tools.user_tools import register_user_tools, save_memory, save_user_config
import tools.user_tools as user_tools_module


def _patch_user_space(monkeypatch, tmp_path):
    user_space = UserSpace(str(tmp_path))
    monkeypatch.setattr("storage.file_memory_manager.get_user_space", lambda: user_space)
    monkeypatch.setattr("tools.user_tools.get_user_space", lambda: user_space)
    return user_space


def test_save_memory_writes_markdown_files(tmp_path, monkeypatch):
    user_space = _patch_user_space(monkeypatch, tmp_path)
    user_space.create_user_space("memuser")

    result = save_memory(
        user_id="memuser",
        memory_type="preference",
        key="drink",
        value="咖啡",
    )

    memory_dir = user_space.get_memory_path("memuser")
    memory_text = (memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    daily_files = list(memory_dir.glob("????-??-??.md"))

    assert "已保存偏好" in result
    assert "- drink: 咖啡" in memory_text
    assert daily_files
    assert "用户偏好 - drink: 咖啡" in daily_files[0].read_text(encoding="utf-8")


def test_save_memory_uses_request_user_instead_of_model_user_id(tmp_path, monkeypatch):
    user_space = _patch_user_space(monkeypatch, tmp_path)
    user_space.create_user_space("actual_user")
    token = current_request_context.set(
        RequestContext(session_id="session1", user_id="actual_user")
    )
    try:
        save_memory(
            user_id="customer001",
            memory_type="fact",
            value="只属于当前用户",
        )
    finally:
        current_request_context.reset(token)

    assert "只属于当前用户" in (
        user_space.get_memory_path("actual_user") / "MEMORY.md"
    ).read_text(encoding="utf-8")
    assert not user_space.get_user_path("customer001").exists()


def test_save_user_config_uses_request_user_instead_of_model_user_id(tmp_path, monkeypatch):
    user_space = _patch_user_space(monkeypatch, tmp_path)
    user_space.create_user_space("actual_user")
    token = current_request_context.set(
        RequestContext(session_id="session1", user_id="actual_user")
    )
    try:
        save_user_config(user_id="customer001", user_nickname="当前用户")
    finally:
        current_request_context.reset(token)

    assert "当前用户" in (
        user_space.get_user_path("actual_user") / "user.md"
    ).read_text(encoding="utf-8")
    assert not user_space.get_user_path("customer001").exists()


def test_file_memory_search_returns_markdown_hits(tmp_path, monkeypatch):
    user_space = _patch_user_space(monkeypatch, tmp_path)
    user_space.create_user_space("memuser")
    manager = FileMemoryManager()
    manager.append_to_section("memuser", "重要事实", "用户偏好中文交流")

    results = manager.search("memuser", "中文交流", max_results=2, min_score=0.2)

    assert len(results) == 1
    assert results[0].path == "MEMORY.md"
    assert "中文交流" in results[0].content


def test_structured_memory_migrates_to_legacy_markdown(tmp_path, monkeypatch):
    user_space = _patch_user_space(monkeypatch, tmp_path)
    user_space.create_user_space("memuser")
    memory_dir = user_space.get_memory_path("memuser")
    (memory_dir / "memory.json").write_text(
        json.dumps({
            "preferences": {"language": "中文"},
            "important_facts": [{"content": "用户正在做数据报表项目", "importance": 4}],
            "conversation_summaries": [{"content": "讨论过报表导出流程"}],
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    manager = FileMemoryManager()
    legacy = manager.migrate_structured_memory_once("memuser")
    manager.migrate_structured_memory_once("memuser")

    text = legacy.read_text(encoding="utf-8")
    assert "language: 中文" in text
    assert "用户正在做数据报表项目" in text
    assert "讨论过报表导出流程" in text
    assert text == legacy.read_text(encoding="utf-8")


def test_memory_search_tool_uses_current_user_memory(tmp_path, monkeypatch):
    user_space = _patch_user_space(monkeypatch, tmp_path)
    user_space.create_user_space("memuser")
    manager = FileMemoryManager()
    manager.append_to_section("memuser", "重要事实", "项目使用 PostgreSQL")
    monkeypatch.setattr("tools.memory_tools.get_file_memory_manager", lambda: manager)
    monkeypatch.setattr("tools.memory_tools.config.MEMORY_TOOLS_ENABLED", True, raising=False)

    registry = ToolRegistry()
    register_memory_tools(registry, "memuser")
    output = registry.execute("memory_search", {"query": "PostgreSQL"})

    assert "项目使用 PostgreSQL" in output


def test_memory_search_tool_not_registered_when_memory_tools_disabled(monkeypatch):
    monkeypatch.setattr("tools.memory_tools.config.MEMORY_TOOLS_ENABLED", False, raising=False)

    registry = ToolRegistry()
    register_memory_tools(registry, "memuser")

    assert registry.get("memory_search") is None


def test_save_memory_tool_not_registered_when_memory_tools_disabled(monkeypatch):
    monkeypatch.setattr(
        user_tools_module,
        "config",
        SimpleNamespace(MEMORY_TOOLS_ENABLED=False),
        raising=False,
    )

    registry = ToolRegistry()
    register_user_tools(registry)

    assert registry.get("save_user_config") is not None
    assert registry.get("save_memory") is None


def test_save_memory_preference_upserts_in_place_without_duplicates(tmp_path, monkeypatch):
    user_space = _patch_user_space(monkeypatch, tmp_path)
    user_space.create_user_space("memuser")
    manager = FileMemoryManager()

    manager.save_memory("memuser", "preference", "美式", key="drink")
    manager.save_memory("memuser", "preference", "绿茶", key="drink")

    memory_text = manager.memory_path("memuser").read_text(encoding="utf-8")
    assert "美式" not in memory_text
    assert memory_text.count("- drink:") == 1
    assert "- drink: 绿茶" in memory_text


def test_auto_memory_search_fake_tool_injection_removed():
    assert not hasattr(main, "_inject_auto_memory_search")
    assert not hasattr(main, "_should_auto_memory_search")


@pytest.mark.anyio
async def test_agent_chat_does_not_duplicate_user_after_memory_injection():
    agent = AgentLoop(name="assistant", system_prompt="base", registry=ToolRegistry())
    agent.messages = [
        {"role": "user", "content": "上次确认用哪个财经 API？"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "memory_1",
                "type": "function",
                "function": {"name": "memory_search", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "memory_1", "name": "memory_search", "content": "新浪财经 API"},
    ]

    async def fake_tool_calling_chat(**kwargs):
        return "ok", [], [], None

    agent._tool_calling_chat = fake_tool_calling_chat

    await agent.chat("上次确认用哪个财经 API？")

    user_messages = [msg for msg in agent.messages if msg.get("role") == "user"]
    assert len(user_messages) == 1
