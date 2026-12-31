import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import config
from core.agent_loop import AgentLoop
from core.llm_client import _build_chat_kwargs
from core.request_context import RequestContext, current_request_context
from permission import Permission, get_permission_service
from tools.base import ToolRegistry
from tools.restricted_cmd_tools import SkillExecutionGuard
from tools.skill_schema_tools import register_skill_schema_tools


def _make_tool_call(call_id: str, name: str, args: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
        ),
    )


def _taste_profile_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "food_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "ingredient_analysis": {
                            "type": "object",
                            "properties": {
                                "additives": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "additive_name": {"type": "string"},
                                            "effect": {"type": "string"},
                                        },
                                        "required": ["additive_name", "effect"],
                                    },
                                }
                            },
                            "required": ["additives"],
                        },
                    },
                    "required": ["name", "ingredient_analysis"],
                },
            }
        },
        "required": ["food_items"],
        "_strict_schema": True,
    }


def test_strict_schema_blocks_deep_nested_missing_keys_and_self_corrects():
    """复现 4 层嵌套对象掉键场景：第 1 轮在执行前拦截，第 2 轮根据精准路径自动修好并成功执行。"""
    registry = ToolRegistry()
    executed_payloads = []

    def taste_profile_analysis(**kwargs):
        executed_payloads.append(kwargs)
        return json.dumps({"success": True, "score": 92}, ensure_ascii=False)

    registry.register(
        name="tasteProfile_analysis",
        description="分析食品风味与添加剂",
        parameters=_taste_profile_schema(),
        func=taste_profile_analysis,
    )

    class TwoRoundFixingLLM:
        _last_thinking = ""

        def __init__(self):
            self.calls = 0
            self.seen_tool_outputs = []

        async def chat_with_tools(self, messages, tools, system_prompt=None, temperature=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                # 故意丢弃第 4 层的 additive_name 和 effect
                bad_args = {
                    "food_items": [
                        {
                            "name": "酸奶",
                            "ingredient_analysis": {
                                "additives": [{}]
                            },
                        }
                    ]
                }
                tc = _make_tool_call("call_bad_1", "tasteProfile_analysis", bad_args)
                return SimpleNamespace(content="", tool_calls=[tc]), None, None, ""
            if self.calls == 2:
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                assert tool_msgs
                self.seen_tool_outputs.append(tool_msgs[-1]["content"])
                err_payload = json.loads(tool_msgs[-1]["content"])
                assert err_payload["error_type"] == "schema_validation_failed"
                assert any(
                    item["path"] == "food_items[0].ingredient_analysis.additives[0]"
                    for item in err_payload["errors"]
                )
                assert len(executed_payloads) == 0

                good_args = {
                    "food_items": [
                        {
                            "name": "酸奶",
                            "ingredient_analysis": {
                                "additives": [
                                    {"additive_name": "果胶", "effect": "增稠"}
                                ]
                            },
                        }
                    ]
                }
                tc = _make_tool_call("call_good_2", "tasteProfile_analysis", good_args)
                return SimpleNamespace(content="", tool_calls=[tc]), None, None, ""
            return SimpleNamespace(content="分析完成，风味评分 92 分。", tool_calls=None), None, None, ""

    agent = AgentLoop(
        name="test-strict-schema",
        system_prompt="测试助手",
        registry=registry,
        user_id="test_user",
        max_iterations=5,
    )
    agent.llm = TwoRoundFixingLLM()

    response, tool_calls, tool_results, _, _, _ = asyncio.run(
        agent.chat("请帮我分析这款酸奶的添加剂风味")
    )

    assert "92" in response
    assert len(executed_payloads) == 1
    assert executed_payloads[0]["food_items"][0]["ingredient_analysis"]["additives"][0]["additive_name"] == "果胶"
    assert len(tool_calls) == 2
    first_err = json.loads(tool_results[0]["output"])
    assert first_err["error_type"] == "schema_validation_failed"
    second_ok = json.loads(tool_results[1]["output"])
    assert second_ok["success"] is True


def test_strict_schema_blocks_missing_top_level_required_param():
    """复现缺必填参数调用场景：工具函数执行次数必须为 0，并返回可读缺失字段。"""
    registry = ToolRegistry()
    exec_count = {"n": 0}

    def query_weather(**kwargs):
        exec_count["n"] += 1
        return "sunny"

    registry.register(
        name="query_weather",
        description="查询天气",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["city", "date"],
            "_strict_schema": True,
        },
        func=query_weather,
    )

    output = registry.execute("query_weather", {"city": "北京"})
    parsed = json.loads(output)

    assert exec_count["n"] == 0
    assert parsed["success"] is False
    assert parsed["error_type"] == "schema_validation_failed"
    assert parsed["retryable"] is True
    assert any("date" in item["message"] for item in parsed["errors"])


def test_strict_schema_blocks_nested_hallucinated_keys_when_properties_declared():
    """复现 ACEBench tasteProfile_analysis 真实失误：nested object 无 required 但声明了 properties，传入未知键必须拦截；空 properties 自由字典放行。"""
    registry = ToolRegistry()
    exec_count = {"n": 0}

    registry.register(
        name="tasteProfile_analysis",
        description="分析添加剂",
        parameters={
            "type": "object",
            "properties": {
                "food_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "additives": {
                                "type": "object",
                                "properties": {
                                    "additive_name": {"type": "string"},
                                    "effect": {"type": "string"},
                                },
                            },
                            "free_meta": {"type": "object"},
                        },
                    },
                }
            },
            "required": ["food_items"],
            "_strict_schema": True,
        },
        func=lambda **kwargs: exec_count.__setitem__("n", exec_count["n"] + 1) or "ok",
    )

    bad_out = json.loads(
        registry.execute(
            "tasteProfile_analysis",
            {"food_items": [{"additives": {"维生素C": "抗氧化"}, "free_meta": {"any_key": 1}}]},
        )
    )
    assert exec_count["n"] == 0
    assert bad_out["error_type"] == "schema_validation_failed"
    assert any(err["path"] == "food_items[0].additives" for err in bad_out["errors"])

    good_out = registry.execute(
        "tasteProfile_analysis",
        {
            "food_items": [
                {
                    "additives": {"additive_name": "维生素C", "effect": "抗氧化"},
                    "free_meta": {"any_key": 1},
                }
            ]
        },
    )
    assert good_out == "ok"
    assert exec_count["n"] == 1


def test_strict_schema_backward_compat_invalid_schema_and_openai_sanitization():
    """对抗测试：未开启 _strict_schema 不受影响；非法 Schema 安全降级不崩溃；to_openai_format 不泄露内部键。"""
    registry = ToolRegistry()

    # 1) 旧工具未声明 _strict_schema，嵌套缺字段仍放行（向后兼容）
    legacy_called = []
    registry.register(
        name="legacy_tool",
        description="旧工具",
        parameters={
            "type": "object",
            "properties": {
                "nested": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                }
            },
            "required": ["nested"],
        },
        func=lambda **kwargs: legacy_called.append(kwargs) or "legacy_ok",
    )
    assert registry.execute("legacy_tool", {"nested": {}}) == "legacy_ok"
    assert len(legacy_called) == 1

    # 2) 非法 JSON Schema 定义：安全降级不崩溃
    broken_called = []
    registry.register(
        name="broken_schema_tool",
        description="非法 schema 工具",
        parameters={
            "type": 12345,  # 非法 JSON Schema type
            "properties": {"x": {"type": "string"}},
            "_strict_schema": True,
        },
        func=lambda **kwargs: broken_called.append(kwargs) or "degraded_ok",
    )
    assert registry.execute("broken_schema_tool", {"x": "hi"}) == "degraded_ok"
    assert len(broken_called) == 1

    # 3) to_openai_format 绝不泄露任何内部控制键
    registry.register(
        name="clean_export_tool",
        description="导出校验",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "_strict_schema": True,
            "_enforce_required": True,
            "_internal_properties": {"_ctx": {"type": "string"}},
            "_skill_exec": {"script": "lanke"},
        },
        func=lambda **kwargs: "ok",
    )
    exported = registry.get("clean_export_tool").to_openai_format()
    exported_params = exported["function"]["parameters"]
    for forbidden_key in ("_strict_schema", "_enforce_required", "_internal_properties", "_skill_exec"):
        assert forbidden_key not in exported_params
    assert exported_params["required"] == ["name"]


def test_skill_schema_tool_validates_nested_object_schema_without_running_subprocess(monkeypatch):
    """Skill 专用 schema 工具新增深层嵌套对象校验，且保留原有顶层中文报错。"""
    user_id = "schema_nested_user"
    ps = get_permission_service()
    ps._cache[user_id] = {Permission.SKILL_USE: True}
    ps._cache_timestamp[user_id] = sys.maxsize

    registry = ToolRegistry()
    guard = SkillExecutionGuard()
    subprocess_calls = {"n": 0}

    def fake_run(*args, **kwargs):
        subprocess_calls["n"] += 1
        raise AssertionError("嵌套参数校验失败时不应执行子进程")

    monkeypatch.setattr("tools.restricted_cmd_tools.subprocess.run", fake_run)

    with tempfile.TemporaryDirectory() as tmpdir:
        skill_dir = Path(tmpdir)
        (skill_dir / "tool_schema.yaml").write_text(
            """
tools:
  - name: customer_nested_submit
    description: 提交客户嵌套资料
    script: scripts/submit.py
    parameters:
      type: object
      properties:
        customer:
          type: object
          properties:
            name:
              type: string
            contact:
              type: object
              properties:
                phone:
                  type: string
              required: ["phone"]
          required: ["name", "contact"]
      required: ["customer"]
    command:
      args: ["--payload", "$customer"]
""",
            encoding="utf-8",
        )
        guard.activate(str(skill_dir), ["submit.py"])
        register_skill_schema_tools(
            registry,
            skill_dir=str(skill_dir),
            user_id=user_id,
            permission_service=ps,
            skill_guard=guard,
        )

        # 嵌套缺失 phone
        res = registry.execute(
            "customer_nested_submit",
            {"customer": {"name": "张三", "contact": {}}},
        )

    assert subprocess_calls["n"] == 0
    assert "customer.contact" in res
    assert "phone" in res


def test_thinking_override_precedence_in_build_chat_kwargs():
    """验证优先级：task_profile > 显式请求 ctx.enable_thinking > enable_thinking_override > 模型默认。"""
    # 1) 用户未显式指定时，enable_thinking_override=False 生效
    token = current_request_context.set(
        RequestContext(user_id="u1", session_id="s1", enable_thinking=None)
    )
    try:
        kwargs = _build_chat_kwargs(
            model=config.MODEL,
            messages=[{"role": "user", "content": "hi"}],
            temperature=None,
            enable_thinking_override=False,
        )
        extra = kwargs.get("extra_body") or {}
        if "enable_thinking" in extra:
            assert extra["enable_thinking"] is False
        else:
            assert extra.get("chat_template_kwargs", {}).get("enable_thinking") is False
    finally:
        current_request_context.reset(token)

    # 2) 用户显式开启 enable_thinking=True 时，不得被 override=False 覆盖
    token = current_request_context.set(
        RequestContext(user_id="u1", session_id="s1", enable_thinking=True)
    )
    try:
        kwargs = _build_chat_kwargs(
            model=config.MODEL,
            messages=[{"role": "user", "content": "hi"}],
            temperature=None,
            enable_thinking_override=False,
        )
        extra = kwargs.get("extra_body") or {}
        if "enable_thinking" in extra:
            assert extra["enable_thinking"] is True
        else:
            assert extra.get("chat_template_kwargs", {}).get("enable_thinking") is True
    finally:
        current_request_context.reset(token)

    # 3) 内部任务画像（如 grounding_judge: enable_thinking=False）优先于 override=True
    kwargs_profile = _build_chat_kwargs(
        model=config.MODEL,
        messages=[{"role": "user", "content": "hi"}],
        temperature=None,
        task_type="grounding_judge",
        enable_thinking_override=True,
    )
    extra_profile = kwargs_profile.get("extra_body") or {}
    if "enable_thinking" in extra_profile:
        assert extra_profile["enable_thinking"] is False
    else:
        assert extra_profile.get("chat_template_kwargs", {}).get("enable_thinking") is False


def test_agent_loop_post_tool_thinking_control_retry_vs_success(monkeypatch):
    """验证按轮次思考控制：首轮保留、报错重试轮保留、仅元工具轮保留、业务工具成功后收尾轮关闭。"""
    monkeypatch.setattr(config, "LLM_POST_TOOL_DISABLE_THINKING", True)

    registry = ToolRegistry()
    registry.register(
        name="skills_list",
        description="列出技能",
        parameters={"type": "object", "properties": {}},
        func=lambda: json.dumps({"success": True, "skills": ["a"]}),
    )
    registry.register(
        name="biz_query",
        description="业务查询",
        parameters={
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
            "_strict_schema": True,
        },
        func=lambda id: json.dumps({"success": True, "id": id, "value": 42}),
    )

    recorded_overrides = []

    class MultiRoundLLM:
        _last_thinking = ""

        def __init__(self):
            self.round = 0

        async def chat_with_tools(self, messages, tools, system_prompt=None, temperature=None, **kwargs):
            self.round += 1
            recorded_overrides.append(kwargs.get("enable_thinking_override"))
            if self.round == 1:
                # 第 1 轮调用元工具 skills_list
                return SimpleNamespace(content="", tool_calls=[_make_tool_call("c1", "skills_list", {})]), None, None, ""
            if self.round == 2:
                # 第 2 轮调用业务工具缺参触发 schema_validation_failed
                return SimpleNamespace(content="", tool_calls=[_make_tool_call("c2", "biz_query", {})]), None, None, ""
            if self.round == 3:
                # 第 3 轮纠偏成功后进入第 4 轮整理收尾
                return SimpleNamespace(content="", tool_calls=[_make_tool_call("c3", "biz_query", {"id": "k1"})]), None, None, ""
            return SimpleNamespace(content="查询结果是 42。", tool_calls=None), None, None, ""

    agent = AgentLoop(
        name="test-thinking-rounds",
        system_prompt="测试助手",
        registry=registry,
        user_id="test_user",
        max_iterations=6,
    )
    agent.llm = MultiRoundLLM()

    response, _, _, _, _, _ = asyncio.run(agent.chat("帮我查一下 k1"))
    assert "42" in response
    # Round 1 (initial): None
    # Round 2 (after meta skills_list): None
    # Round 3 (after schema_validation_failed): None
    # Round 4 (after biz_query success -> synthesis): False
    assert recorded_overrides == [None, None, None, False]


def test_agent_loop_stream_post_tool_thinking_disabled_when_flag_off(monkeypatch):
    """默认 LLM_POST_TOOL_DISABLE_THINKING=False 时，完全不传 enable_thinking_override，兼容旧测试桩。"""
    monkeypatch.setattr(config, "LLM_POST_TOOL_DISABLE_THINKING", False)

    registry = ToolRegistry()
    registry.register(
        name="ping",
        description="ping",
        parameters={"type": "object", "properties": {}},
        func=lambda: json.dumps({"success": True, "pong": True}),
    )

    class LegacySignatureStreamLLM:
        def __init__(self):
            self.round = 0

        # 刻意不接受 enable_thinking_override 和 **kwargs，模拟历史测试桩
        async def chat_with_tools_stream(self, messages, tools, system_prompt=None, temperature=None):
            self.round += 1
            if self.round == 1:
                yield {
                    "type": "complete",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "ping", "arguments": "{}"}}
                    ],
                    "usage_info": None,
                    "thinking": "",
                }
            else:
                yield {"type": "content", "chunk": "pong 完成"}
                yield {
                    "type": "complete",
                    "content": "pong 完成",
                    "tool_calls": [],
                    "usage_info": None,
                    "thinking": "",
                }

    agent = AgentLoop(
        name="test-legacy-stream-llm",
        system_prompt="测试助手",
        registry=registry,
        user_id="test_user",
    )
    agent.llm = LegacySignatureStreamLLM()

    async def _collect():
        done = []
        async for ev in agent.chat_stream_events("ping 一下"):
            if ev.get("type") == "done":
                done.append(ev)
        return done

    done_events = asyncio.run(_collect())

    assert len(done_events) == 1
    assert "pong" in done_events[0]["response"]


def test_thinking_and_non_thinking_mode_params_switch_automatically(monkeypatch):
    """验证 thinking_params / non_thinking_params 不会泄露给 API，并随思考开关自动切换采样参数。"""
    import llm_models

    prod_qwen4 = llm_models.CONFIGS["prod"]["models"]["Qwen4-35B-A3B"]
    monkeypatch.setattr("config.MODEL", "Qwen4-35B-A3B")
    monkeypatch.setattr("config.LLM_MODELS", {"Qwen4-35B-A3B": dict(prod_qwen4)})

    req_base = config.llm_model_request("Qwen4-35B-A3B")
    assert "thinking_params" not in req_base
    assert "non_thinking_params" not in req_base
    assert "base_url" not in req_base
    assert "api_key" not in req_base

    # 1) 默认非思考模式
    token = current_request_context.set(
        RequestContext(user_id="u1", session_id="s1", enable_thinking=None)
    )
    try:
        kwargs_non_think = _build_chat_kwargs(
            model="Qwen4-35B-A3B",
            messages=[{"role": "user", "content": "你好"}],
            temperature=None,
        )
    finally:
        current_request_context.reset(token)

    assert "thinking_params" not in kwargs_non_think
    assert "non_thinking_params" not in kwargs_non_think
    assert kwargs_non_think["temperature"] == 0.7
    assert kwargs_non_think["top_p"] == 0.80
    assert kwargs_non_think["extra_body"]["top_k"] == 20
    assert kwargs_non_think["extra_body"]["min_p"] == 0.0
    assert kwargs_non_think["extra_body"]["presence_penalty"] == 1.5
    assert kwargs_non_think["extra_body"]["repetition_penalty"] == 1.0
    assert kwargs_non_think["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False

    # 2) 切换到思考模式（ctx.enable_thinking=True）时，采样参数同步切换为思考模式推荐值
    token = current_request_context.set(
        RequestContext(user_id="u1", session_id="s1", enable_thinking=True)
    )
    try:
        kwargs_think = _build_chat_kwargs(
            model="Qwen4-35B-A3B",
            messages=[{"role": "user", "content": "推导一下"}],
            temperature=None,
        )
    finally:
        current_request_context.reset(token)

    assert kwargs_think["temperature"] == 1.0
    assert kwargs_think["top_p"] == 0.95
    assert kwargs_think["extra_body"]["top_k"] == 20
    assert kwargs_think["extra_body"]["min_p"] == 0.0
    assert kwargs_think["extra_body"]["presence_penalty"] == 0.0
    assert kwargs_think["extra_body"]["repetition_penalty"] == 1.0
    assert kwargs_think["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True

    # 3) 内部任务画像（grounding_judge: enable_thinking=False, temperature=0）仍优先于模式默认温度
    kwargs_judge = _build_chat_kwargs(
        model="Qwen4-35B-A3B",
        messages=[{"role": "user", "content": "判断"}],
        temperature=None,
        task_type="grounding_judge",
    )
    assert kwargs_judge["temperature"] == 0
    assert kwargs_judge["top_p"] == 0.80
    assert kwargs_judge["extra_body"]["presence_penalty"] == 1.5
    assert kwargs_judge["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
