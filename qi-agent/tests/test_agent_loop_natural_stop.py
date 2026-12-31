"""M1 对抗性测试：移除 finish 工具后，验证自然停止与各类边界故障防护。"""
import json
from types import SimpleNamespace

import pytest

from core.agent_loop import AgentLoop
from core.card_schema import CardDefinition
from tools.base import ToolRegistry
from tools.card_tools import CardCollector, register_emit_card_tool
from tools.registry import create_agent_registry


def _tc(name: str, args: dict, call_id: str = "tc_1"):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
        ),
    )


def _mock_llm(responses):
    queue = list(responses)

    async def chat_with_tools(messages, tools, **kwargs):
        item = queue.pop(0)
        msg = SimpleNamespace(
            content=item.get("content", ""),
            tool_calls=item.get("tool_calls", []),
        )
        return msg, None, None, item.get("thinking", "")

    async def chat_with_tools_stream(messages, tools, **kwargs):
        item = queue.pop(0)
        content = item.get("content", "")
        raw_calls = item.get("tool_calls", [])
        call_dicts = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in raw_calls
        ]
        if content:
            yield {"type": "content", "chunk": content}
        yield {
            "type": "complete",
            "content": content,
            "tool_calls": call_dicts,
            "thinking": item.get("thinking", ""),
            "timing": {},
        }

    return SimpleNamespace(
        model="test-model",
        chat_with_tools=chat_with_tools,
        chat_with_tools_stream=chat_with_tools_stream,
    )


def test_finish_tool_is_not_registered_in_default_registry():
    registry = create_agent_registry()
    assert registry.get("finish") is None


@pytest.mark.anyio
async def test_adversarial_hallucinated_finish_tool_self_corrects_to_natural_stop():
    """对抗用例 1：旧习惯模型幻觉调用已删除的 finish 工具，系统应按未知工具纠偏而非吐出原始参数。"""
    registry = create_agent_registry()
    agent = AgentLoop(user_id="u_m1", registry=registry, system_prompt="BASE")
    agent.llm = _mock_llm([
        {
            "content": "",
            "tool_calls": [_tc("finish", {"summary": "假装完成", "status": "success"}, "c_fin")],
        },
        {
            "content": "已按自然语言完成回复。",
            "tool_calls": [],
        },
    ])

    events = [ev async for ev in agent.chat_stream_events("帮我查一下", emit_status=False)]
    done = next(ev for ev in events if ev["type"] == "done")
    assert done["response"] == "已按自然语言完成回复。"
    assert agent.terminal_state["status"] == "success"
    # 确认第一次幻觉调用被标记为未执行，没有把 "假装完成" 当成最终回答
    assert any("未知工具" in str(r.get("output") or "") for r in done["tool_results"])


@pytest.mark.anyio
async def test_adversarial_repeated_hallucinated_finish_terminates_cleanly_with_error():
    """对抗用例 2：模型连续两次幻觉调用不存在的 finish 工具，应在二次纠偏处确定性终止。"""
    registry = create_agent_registry()
    agent = AgentLoop(user_id="u_m1", registry=registry, system_prompt="BASE")
    agent.llm = _mock_llm([
        {"content": "", "tool_calls": [_tc("finish", {"summary": "第一次"}, "c1")]},
        {"content": "", "tool_calls": [_tc("finish", {"summary": "第二次"}, "c2")]},
    ])

    events = [ev async for ev in agent.chat_stream_events("测试重复幻觉", emit_status=False)]
    done = next(ev for ev in events if ev["type"] == "done")
    assert "无法识别" in done["response"]
    assert agent.terminal_state["status"] == "error"
    assert agent.terminal_state["error_type"] == "invalid_model_tool_call"
    assert agent.has_terminal_error() is True


@pytest.mark.anyio
async def test_adversarial_blank_natural_stop_retries_once_then_falls_back():
    """对抗用例 3：自然停止返回纯空白时，只保底重试 1 次，仍空白时走兜底文案不吐空响应。"""
    registry = create_agent_registry()
    agent = AgentLoop(user_id="u_m1", registry=registry, system_prompt="BASE")
    agent.llm = _mock_llm([
        {"content": "   \n\t  ", "tool_calls": []},
        {"content": "   ", "tool_calls": []},
    ])

    events = [ev async for ev in agent.chat_stream_events("你好", emit_status=False)]
    done = next(ev for ev in events if ev["type"] == "done")
    assert done["response"].strip() != ""
    assert agent.terminal_state["status"] == "success"


@pytest.mark.anyio
async def test_adversarial_emit_card_retry_exhausted_sets_error_terminal_state_and_blocks_card():
    """对抗用例 4：emit_card 连续参数校验失败耗尽重试，terminal_state 应为 error 且不提交残留卡片。"""
    registry = ToolRegistry()
    card_def = CardDefinition(
        card_type="demo.card",
        version=1,
        description="示例卡片",
        payload_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
            "additionalProperties": False,
        },
    )
    collector = CardCollector(definitions={"demo.card": card_def}, card_id="card-1")
    register_emit_card_tool(registry, collector)

    agent = AgentLoop(user_id="u_m1", registry=registry, system_prompt="BASE")
    agent.card_collector = collector
    agent.llm = _mock_llm([
        {"content": "", "tool_calls": [_tc("emit_card", {"card_type": "demo.card", "payload": {"bad": 1}}, "c1")]},
        {"content": "", "tool_calls": [_tc("emit_card", {"card_type": "demo.card", "payload": {"bad": 2}}, "c2")]},
        {"content": "", "tool_calls": [_tc("emit_card", {"card_type": "demo.card", "payload": {"bad": 3}}, "c3")]},
        {"content": "", "tool_calls": [_tc("emit_card", {"card_type": "demo.card", "payload": {"bad": 4}}, "c4")]},
    ])

    events = [ev async for ev in agent.chat_stream_events("展示卡片", emit_status=False)]
    done = next(ev for ev in events if ev["type"] == "done")
    assert "未生成卡片" in done["response"]
    assert agent.terminal_state["status"] == "error"
    assert agent.terminal_state["error_type"] == "emit_card_retry_exhausted"
    assert agent.get_committable_card() is None


@pytest.mark.anyio
async def test_tool_failure_followed_by_natural_follow_up_question():
    """对抗用例 5：工具失败后模型直接自然语言追问用户，无需 finish 且无外置裁判拦截。"""
    registry = ToolRegistry()
    registry.register(
        name="query_customer",
        description="查询客户",
        parameters={"type": "object", "properties": {"phone": {"type": "string"}}},
        func=lambda phone="": json.dumps({"success": False, "error": "缺少手机号"}, ensure_ascii=False),
    )
    agent = AgentLoop(user_id="u_m1", registry=registry, system_prompt="BASE")
    agent.llm = _mock_llm([
        {"content": "", "tool_calls": [_tc("query_customer", {}, "q1")]},
        {"content": "请提供客户手机号，我再帮您查询。", "tool_calls": []},
    ])

    events = [ev async for ev in agent.chat_stream_events("查一下客户", emit_status=False)]
    done = next(ev for ev in events if ev["type"] == "done")
    assert done["response"] == "请提供客户手机号，我再帮您查询。"
    assert agent.terminal_state["status"] == "success"
    assert not hasattr(agent, "last_finish_payload")
    assert not hasattr(agent, "_completion_gate_decisions")
