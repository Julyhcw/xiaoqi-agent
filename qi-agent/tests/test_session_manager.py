import json

import pytest

from storage.session_manager import Session, SessionManager
from storage.user_space import UserSpace


@pytest.mark.anyio
async def test_list_sessions_with_title_async_preserves_response(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message("testuser", "session1", "user", "第一条消息")

    sessions = await manager.list_sessions_with_title_async("testuser")

    assert sessions == [{"session_id": "session1", "title": "第一条消息"}]


def test_get_messages_omits_historical_tool_trace_by_default(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message("testuser", "session1", "user", "分析当前目录")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "当前目录有 3 个 Python 文件。",
        tool_calls=[{"name": "list_files", "input": '{"path": "."}'}],
        tool_results=[{"name": "list_files", "output": "a.py\nb.py\nc.py"}],
    )

    messages = manager.get_messages("testuser", "session1")

    assert messages == [
        {"role": "user", "content": "分析当前目录"},
        {"role": "assistant", "content": "当前目录有 3 个 Python 文件。"},
    ]


def test_get_messages_can_include_historical_tool_trace_when_requested(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "查询完成。",
        tool_calls=[{"name": "http_request", "input": '{"url": "https://example.com"}'}],
        tool_results=[{"name": "http_request", "output": "ok"}],
    )

    messages = manager.get_messages("testuser", "session1", include_tool_history=True)

    assert messages[0]["role"] == "assistant"
    assert messages[0]["tool_calls"][0]["function"]["name"] == "http_request"
    assert messages[1]["role"] == "tool"
    assert messages[1]["content"] == "ok"


def test_debug_tool_history_pairs_results_by_tool_call_id(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "查询完成。",
        tool_calls=[
            {
                "tool_call_id": "call-first",
                "name": "skill_exec_command",
                "input": '{"script":"scripts/first.py"}',
            },
            {
                "tool_call_id": "call-second",
                "name": "skill_exec_command",
                "input": '{"script":"scripts/second.py"}',
            },
        ],
        tool_results=[
            {
                "tool_call_id": "call-second",
                "name": "skill_exec_command",
                "output": "second result",
            },
            {
                "tool_call_id": "call-first",
                "name": "skill_exec_command",
                "output": "first result",
            },
        ],
    )

    messages = manager.get_messages(
        "testuser",
        "session1",
        include_tool_history=True,
    )

    assistant = messages[0]
    assert [call["id"] for call in assistant["tool_calls"]] == [
        "call-first",
        "call-second",
    ]
    assert messages[1] == {
        "role": "tool",
        "tool_call_id": "call-first",
        "content": "first result",
    }
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "call-second",
        "content": "second result",
    }


def test_get_messages_adds_summary_as_context_not_user(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message("testuser", "session1", "user", "继续")

    messages = manager.get_messages(
        "testuser",
        "session1",
        history_summary="用户之前要求统计 Python 文件行数。",
    )

    assert messages[0]["role"] == "assistant"
    assert "历史对话摘要" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "继续"}


def test_get_messages_can_exclude_latest_user_message(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message("testuser", "session1", "user", "上一轮问题")
    manager.add_message("testuser", "session1", "assistant", "上一轮回答")
    manager.add_message("testuser", "session1", "user", "当前问题")

    messages = manager.get_messages(
        "testuser",
        "session1",
        exclude_latest_user=True,
    )

    assert messages == [
        {"role": "user", "content": "上一轮问题"},
        {"role": "assistant", "content": "上一轮回答"},
    ]


def test_messages_persist_trace_id_and_load_back(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message("testuser", "session1", "user", "hello", trace_id="trace-123")
    manager.add_message("testuser", "session1", "assistant", "world", trace_id="trace-123")

    session = manager.get_session("testuser", "session1")
    assert session.messages[0].trace_id == "trace-123"
    assert session.messages[1].trace_id == "trace-123"

    session_dict = session.to_dict()
    assert session_dict["messages"][0]["trace_id"] == "trace-123"

    loaded = SessionManager().get_session("testuser", "session1")
    assert loaded is not None
    assert loaded.messages[0].trace_id == "trace-123"


def test_user_message_files_round_trip_without_entering_llm_history(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    files = [
        {"file_id": "file_1", "file_type": "document"},
        {"file_id": "file_2", "file_type": "image"},
    ]

    manager.add_message(
        "testuser",
        "session1",
        "user",
        "分析这些文件",
        files=files,
    )

    session = manager.get_session("testuser", "session1")
    assert session.messages[0].files == files
    assert session.to_dict()["messages"][0]["files"] == files

    loaded = SessionManager().get_session("testuser", "session1")
    assert loaded.messages[0].files == files
    assert manager.get_messages("testuser", "session1") == [
        {"role": "user", "content": "分析这些文件"}
    ]


def test_message_without_files_omits_optional_field():
    session = Session.from_dict({
        "session_id": "legacy",
        "user_id": "testuser",
        "messages": [{"role": "user", "content": "旧消息"}],
    })

    assert session.messages[0].files is None
    assert "files" not in session.to_dict()["messages"][0]


def test_assistant_card_persists_but_is_excluded_from_llm_history(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    card = {
        "card_id": "trace-card",
        "type": "data-report.metric",
        "version": 1,
        "payload": {"value": 8},
    }
    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "查询完成",
        trace_id="trace-card",
        card=card,
    )

    session = manager.get_session("testuser", "session1")
    assert session.messages[0].card == card
    assert session.to_dict()["messages"][0]["card"] == card
    assert manager.get_messages("testuser", "session1") == [
        {"role": "assistant", "content": "查询完成"}
    ]


def test_context_event_appends_to_assistant_content_and_history(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.commit_turn(
        "testuser",
        "session1",
        trace_id="trace-context",
        user_content="查询客户",
        assistant_content="查询完成",
    )

    status = manager.append_context_event(
        "testuser",
        "session1",
        "trace-context",
        {
            "event_id": "evt-1",
            "source": "frontend",
            "event_type": "query_result",
            "content": "前端补充结果：共 128 人。",
            "created_at": "2026-09-08T15:20:00",
        },
    )

    session = manager.get_session("testuser", "session1")
    assistant = session.messages[-1]
    assert status == "attached"
    assert assistant.content == "查询完成\n\n前端补充结果：共 128 人。"
    assert assistant.context_events[0]["event_id"] == "evt-1"
    assert manager.get_messages("testuser", "session1")[-1] == {
        "role": "assistant",
        "content": "查询完成\n\n前端补充结果：共 128 人。",
    }


def test_context_event_pending_is_merged_when_turn_is_committed(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    status = manager.append_context_event(
        "testuser",
        "session1",
        "trace-pending-context",
        {
            "event_id": "evt-pending",
            "source": "frontend",
            "event_type": "operation_result",
            "content": "操作已完成。",
            "created_at": "2026-09-08T15:20:00",
        },
    )
    assert status == "pending"

    manager.commit_turn(
        "testuser",
        "session1",
        trace_id="trace-pending-context",
        user_content="执行操作",
        assistant_content="正在处理",
    )

    session = manager.get_session("testuser", "session1")
    assert session.messages[-1].content == "正在处理\n\n操作已完成。"
    assert session.messages[-1].context_events[0]["event_id"] == "evt-pending"
    assert "pending_context_events" not in session.metadata


def test_context_event_is_idempotent(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.commit_turn(
        "testuser",
        "session1",
        trace_id="trace-duplicate-context",
        user_content="问题",
        assistant_content="回答",
    )
    event = {
        "event_id": "evt-duplicate",
        "source": "frontend",
        "event_type": "result",
        "content": "补充内容",
    }

    assert manager.append_context_event("testuser", "session1", "trace-duplicate-context", event) == "attached"
    assert manager.append_context_event("testuser", "session1", "trace-duplicate-context", event) == "duplicate_ignored"
    session = manager.get_session("testuser", "session1")
    assert session.messages[-1].content == "回答\n\n补充内容"


def test_update_session_never_overwrites_corrupt_existing_file(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    path = user_space.get_sessions_path("testuser") / "session1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(Exception):
        manager.update_session(
            "testuser",
            "session1",
            lambda session: session.metadata.update({"must_not": "overwrite"}),
            create_if_missing=True,
        )
    assert path.read_text(encoding="utf-8") == "{not valid json"


def test_persistent_side_effect_claim_is_atomic_and_replayable(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    assert manager.claim_side_effect("testuser", "session1", "req-1:tool-x") == ("claimed", "")
    assert manager.claim_side_effect("testuser", "session1", "req-1:tool-x") == ("running", "")
    manager.complete_side_effect("testuser", "session1", "req-1:tool-x", "ok", success=True)
    assert manager.claim_side_effect("testuser", "session1", "req-1:tool-x") == ("completed", "ok")


def test_context_event_does_not_cross_attach_to_another_trace(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.commit_turn(
        "testuser",
        "session1",
        trace_id="trace-real",
        user_content="问题 A",
        assistant_content="回答 A",
    )

    status = manager.append_context_event(
        "testuser",
        "session1",
        "trace-wrong-or-future",
        {"event_id": "evt-future", "content": "未来轮次结果"},
    )

    session = manager.get_session("testuser", "session1")
    assert status == "pending"
    assert session.messages[-1].content == "回答 A"
    assert session.metadata["pending_context_events"]["trace-wrong-or-future"][0]["event_id"] == "evt-future"


def test_legacy_event_can_be_migrated_to_trace_without_duplicate_content(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.update_session(
        "testuser",
        "session1",
        lambda session: session.metadata.update({
            "frontend_context_events": [{
                "event_id": "evt-legacy",
                "source": "frontend",
                "event_type": "result",
                "content": "旧接口结果",
            }]
        }),
    )
    manager.commit_turn(
        "testuser",
        "session1",
        trace_id="trace-migrate",
        user_content="问题",
        assistant_content="回答",
    )

    status = manager.append_context_event(
        "testuser",
        "session1",
        "trace-migrate",
        {"event_id": "evt-legacy", "content": "新请求重复提交"},
    )

    session = manager.get_session("testuser", "session1")
    assert status == "attached"
    assert session.messages[-1].content == "回答\n\n旧接口结果"
    assert session.messages[-1].context_events[0]["event_id"] == "evt-legacy"
    assert session.metadata.get("frontend_context_events") == []


def test_emit_card_tool_payload_is_excluded_even_when_tool_history_is_enabled(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)
    payload = '{"card_type":"data-report.metric","payload":{"secret":"card-data"}}'

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "查询完成",
        tool_calls=[{"name": "emit_card", "input": payload}],
        tool_results=[{"name": "emit_card", "output": '{"status":"staged"}'}],
    )

    messages = manager.get_messages(
        "testuser",
        "session1",
        include_tool_history=True,
        included_tool_names=None,
    )

    assert messages == [{"role": "assistant", "content": "查询完成"}]
    assert "card-data" not in str(messages)


def test_legacy_message_without_card_loads_with_none():
    session = Session.from_dict({
        "session_id": "legacy",
        "user_id": "testuser",
        "messages": [{"role": "assistant", "content": "旧消息"}],
    })

    assert session.messages[0].card is None


def test_unknown_message_fields_round_trip_without_internal_container():
    session = Session.from_dict({
        "session_id": "future-session",
        "user_id": "testuser",
        "messages": [{
            "role": "assistant",
            "content": "未来版本消息",
            "future_flag": True,
            "future_payload": {"items": [1, 2]},
        }],
    })

    serialized = session.to_dict()

    assert serialized["messages"][0]["future_flag"] is True
    assert serialized["messages"][0]["future_payload"] == {"items": [1, 2]}
    assert "extra_fields" not in serialized["messages"][0]


def test_unknown_session_and_message_fields_survive_read_modify_write(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)
    session_path = user_space.get_sessions_path("testuser") / "future-session.json"
    session_path.write_text(json.dumps({
        "session_id": "future-session",
        "user_id": "testuser",
        "created_at": "2026-07-17T10:00:00",
        "last_active": "2026-07-17T10:00:00",
        "messages": [{
            "role": "assistant",
            "content": "未来版本消息",
            "timestamp": "2026-07-17T10:00:00",
            "future_message_field": {"enabled": True},
        }],
        "metadata": {},
        "future_session_field": {"source": "newer-service"},
    }, ensure_ascii=False), encoding="utf-8")

    manager = SessionManager()

    assert manager.update_session(
        "testuser",
        "future-session",
        lambda session: session.metadata.update({"updated_by": "older-service"}),
    ) is True

    persisted = json.loads(session_path.read_text(encoding="utf-8"))
    assert persisted["future_session_field"] == {"source": "newer-service"}
    assert persisted["messages"][0]["future_message_field"] == {"enabled": True}
    assert persisted["metadata"]["updated_by"] == "older-service"
    assert "extra_fields" not in persisted
    assert "extra_fields" not in persisted["messages"][0]


def test_messages_persist_reasoning_but_exclude_it_from_history(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "查询完成。",
        tool_calls=[{"name": "get_current_datetime", "input": "{}"}],
        tool_results=[{"name": "get_current_datetime", "output": "12:00"}],
        reasoning="需要调用时间工具获取当前时间。",
    )

    session = manager.get_session("testuser", "session1")
    assert session.messages[0].reasoning == "需要调用时间工具获取当前时间。"
    assert session.to_dict()["messages"][0]["reasoning"] == "需要调用时间工具获取当前时间。"

    loaded = SessionManager().get_session("testuser", "session1")
    assert loaded.messages[0].reasoning == "需要调用时间工具获取当前时间。"

    history = manager.get_messages("testuser", "session1")
    assert history == [{"role": "assistant", "content": "查询完成。"}]
    assert "reasoning" not in history[0]

    tool_history = manager.get_messages("testuser", "session1", include_tool_history=True)
    assert tool_history[0]["role"] == "assistant"
    assert "reasoning" not in tool_history[0]
    assert tool_history[1]["role"] == "tool"


def test_messages_persist_execution_facts_and_legacy_messages_default_empty(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    execution_facts = [{
        "schema_version": 1,
        "fact_id": "trace-1:step-1:call-1",
        "tool_call_id": "call-1",
        "step_index": 1,
        "call_index": 1,
        "operation": "录入意向客户",
        "status": "success",
        "summary": "操作已完成",
        "facts": {},
        "side_effect": True,
        "completed": True,
        "occurred_at": "2026-07-23T10:00:00+08:00",
    }]

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "客户已录入。",
        execution_facts=execution_facts,
    )

    session = manager.get_session("testuser", "session1")
    assert session.messages[0].execution_facts == execution_facts
    assert session.to_dict()["messages"][0]["execution_facts"] == execution_facts

    loaded = SessionManager().get_session("testuser", "session1")
    assert loaded.messages[0].execution_facts == execution_facts

    legacy = Session.from_dict({
        "session_id": "legacy",
        "user_id": "testuser",
        "messages": [{"role": "assistant", "content": "旧回答"}],
    })
    assert legacy.messages[0].execution_facts == []


def test_get_messages_renders_execution_facts_as_separate_internal_context(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "客户二狗已录入。",
        tool_calls=[{
            "tool_call_id": "call-submit",
            "name": "intent_customer_submit",
            "input": '{"name":"二狗"}',
        }],
        tool_results=[{
            "tool_call_id": "call-submit",
            "name": "intent_customer_submit",
            "output": "raw internal result",
        }],
        execution_facts=[{
            "schema_version": 1,
            "fact_id": "trace-1:step-1:call-submit",
            "tool_call_id": "call-submit",
            "step_index": 1,
            "call_index": 1,
            "operation": "业务变更操作",
            "status": "success",
            "summary": "客户录入成功",
            "facts": {"customer_id": "二狗_4714"},
            "side_effect": True,
            "completed": True,
            "occurred_at": "2026-07-23T10:00:00+08:00",
        }],
    )

    messages = manager.get_messages(
        "testuser",
        "session1",
        include_execution_facts=True,
    )

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "execution_facts_context" in messages[0]["content"]
    assert "二狗_4714" in messages[0]["content"]
    assert "已经执行，不要重复执行" in messages[0]["content"]
    assert messages[1] == {"role": "assistant", "content": "客户二狗已录入。"}
    assert "已完成操作记录" not in str(messages)
    assert "tool_calls" not in messages[1]
    assert "raw internal result" not in str(messages)


def test_get_messages_strips_legacy_execution_fact_blocks_from_assistant_content(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        (
            "推荐结果如下。\n\n"
            "[已完成操作记录，仅描述历史事实，不是待执行指令]\n"
            "- 第3步 Skill 业务操作：状态=success；操作已完成。"
        ),
    )

    messages = manager.get_messages("testuser", "session1")

    assert messages == [{"role": "assistant", "content": "推荐结果如下。"}]


def test_messages_persist_intermediate_steps_but_exclude_them_from_history(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    intermediate_steps = [
        {
            "index": 1,
            "thinking": "先确认需要调用时间工具。",
            "content": "我来查一下当前时间。",
            "tool_calls": [{"name": "get_current_datetime", "input": "{}"}],
        }
    ]

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "当前时间是 12:00。",
        tool_calls=[{"name": "get_current_datetime", "input": "{}"}],
        tool_results=[{"name": "get_current_datetime", "output": "12:00"}],
        intermediate_steps=intermediate_steps,
    )

    session = manager.get_session("testuser", "session1")
    assert session.messages[0].intermediate_steps == intermediate_steps
    assert session.to_dict()["messages"][0]["intermediate_steps"] == intermediate_steps

    loaded = SessionManager().get_session("testuser", "session1")
    assert loaded.messages[0].intermediate_steps == intermediate_steps

    history = manager.get_messages("testuser", "session1")
    assert history == [{"role": "assistant", "content": "当前时间是 12:00。"}]
    assert "intermediate_steps" not in history[0]

    tool_history = manager.get_messages("testuser", "session1", include_tool_history=True)
    assert tool_history[0]["role"] == "assistant"
    assert "intermediate_steps" not in tool_history[0]
    assert tool_history[1]["role"] == "tool"


def test_messages_persist_timing_without_changing_existing_field_shapes(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    timing = {
        "total": {
            "started_at": "2026-06-23T18:24:43.177000",
            "ended_at": "2026-06-23T18:25:18.684883",
            "elapsed_ms": 35507,
        },
        "final_reasoning": {
            "started_at": "2026-06-23T18:25:13.950000",
            "ended_at": "2026-06-23T18:25:16.120000",
            "elapsed_ms": 2170,
        },
        "final_content": {
            "started_at": "2026-06-23T18:25:16.121000",
            "ended_at": "2026-06-23T18:25:18.682000",
            "elapsed_ms": 2561,
        },
    }
    intermediate_steps = [{
        "index": 1,
        "timestamp": "2026-06-23T18:25:13.850562",
        "thinking": "中间思考文本",
        "content": "",
        "tool_calls": [{
            "name": "get_current_datetime",
            "input": "{}",
            "timestamp": "2026-06-23T18:25:13.850549",
            "timing": {
                "started_at": "2026-06-23T18:25:13.851000",
                "ended_at": "2026-06-23T18:25:13.854000",
                "elapsed_ms": 3,
            },
        }],
        "tool_results": [{
            "name": "get_current_datetime",
            "output": "{\"date\":\"2026-06-23\"}",
            "timestamp": "2026-06-23T18:25:13.854664",
            "timing": {
                "started_at": "2026-06-23T18:25:13.851000",
                "ended_at": "2026-06-23T18:25:13.854000",
                "elapsed_ms": 3,
            },
        }],
        "timing": {
            "total": {
                "started_at": "2026-06-23T18:24:51.671000",
                "ended_at": "2026-06-23T18:25:13.850562",
                "elapsed_ms": 22179,
            },
            "thinking": {
                "started_at": "2026-06-23T18:24:52.100000",
                "ended_at": "2026-06-23T18:25:10.300000",
                "elapsed_ms": 18200,
            },
            "content": {
                "started_at": None,
                "ended_at": None,
                "elapsed_ms": 0,
            },
        },
    }]

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message(
        "testuser",
        "session1",
        "assistant",
        "最终回答文本",
        reasoning="最终思考文本",
        intermediate_steps=intermediate_steps,
        timing=timing,
    )

    loaded = SessionManager().get_session("testuser", "session1")
    message = loaded.messages[0]

    assert message.content == "最终回答文本"
    assert message.reasoning == "最终思考文本"
    assert message.intermediate_steps[0]["thinking"] == "中间思考文本"
    assert message.timing == timing
    assert loaded.to_dict()["messages"][0]["timing"] == timing


def test_legacy_messages_without_reasoning_load_with_empty_reasoning():
    session = Session.from_dict({
        "session_id": "session1",
        "user_id": "testuser",
        "messages": [
            {
                "role": "assistant",
                "content": "旧回答",
                "timestamp": "2026-05-26T00:00:00",
            }
        ],
    })

    assert session.messages[0].reasoning == ""
    assert session.messages[0].intermediate_steps == []


def test_legacy_messages_without_timing_load_with_empty_timing():
    session = Session.from_dict({
        "session_id": "session1",
        "user_id": "testuser",
        "messages": [
            {
                "role": "assistant",
                "content": "旧回答",
                "timestamp": "2026-05-26T00:00:00",
            }
        ],
    })

    assert session.messages[0].timing == {}


def test_user_message_defaults_to_zero_total_timing(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message("testuser", "session1", "user", "明天几号")

    loaded = SessionManager().get_session("testuser", "session1")
    message = loaded.messages[0]

    assert message.timing == {
        "total": {
            "started_at": message.timestamp,
            "ended_at": message.timestamp,
            "elapsed_ms": 0,
        }
    }


def test_update_session_runs_read_modify_write_under_session_lock(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")
    manager.add_message("testuser", "session1", "user", "hello")

    called = {}

    def updater(session):
        called["message_count"] = len(session.messages)
        session.metadata["image_contexts"] = [{"trace_id": "img", "status": "pending"}]
        return True

    assert manager.update_session("testuser", "session1", updater) is True

    loaded = manager.get_session("testuser", "session1")
    assert called["message_count"] == 1
    assert loaded.metadata["image_contexts"] == [{"trace_id": "img", "status": "pending"}]
    assert loaded.messages[0].content == "hello"


def test_create_session_preserves_session_created_by_update(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()

    def updater(session):
        session.metadata["frontend_context_events"] = [{"event_id": "evt_1"}]
        return True

    assert manager.update_session(
        "testuser",
        "session1",
        updater,
        create_if_missing=True,
    ) is True

    session = manager.create_session("testuser", "session1")

    assert session.metadata["frontend_context_events"] == [{"event_id": "evt_1"}]
    assert manager.get_session("testuser", "session1").metadata == session.metadata


def test_session_locks_are_scoped_by_session_id(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    user_lock = manager._get_user_lock("testuser")
    session_lock_a = manager._get_session_lock("testuser", "session1")
    session_lock_b = manager._get_session_lock("testuser", "session2")

    assert session_lock_a._path.parent == user_lock._path.parent
    assert session_lock_b._path.parent == user_lock._path.parent
    assert session_lock_a._path.name.startswith(".session-")
    assert session_lock_b._path.name.startswith(".session-")
    assert session_lock_a._path != session_lock_b._path


def test_update_session_skips_save_when_updater_returns_false(tmp_path, monkeypatch):
    user_space = UserSpace(str(tmp_path))
    user_space.create_user_space("testuser")
    monkeypatch.setattr("storage.session_manager.get_user_space", lambda: user_space)

    manager = SessionManager()
    manager.create_session("testuser", "session1")

    calls = {"save": 0}
    original_save_session = manager.save_session

    def counting_save(session):
        calls["save"] += 1
        original_save_session(session)

    monkeypatch.setattr(manager, "save_session", counting_save)

    assert manager.update_session("testuser", "session1", lambda session: False) is True
    assert calls["save"] == 0
