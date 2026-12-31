#!/usr/bin/env python3
"""
ReAct Agent HTTP 服务 - 异步高并发版（带并发限制）
OpenClaw 风格完整版 System Prompt
FastAPI 入口
"""
import os
import sys
import json
import hashlib
import base64
import binascii
import time
import contextlib
import inspect
import re
import threading
from types import SimpleNamespace
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo
import asyncio
from typing import Any, Optional, Dict, List, Tuple
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from pathlib import Path
from core.agent_loop import AgentLoop
from core.subagent_loader import format_subagents_prompt, get_subagent_loader
from core.context_state import (
    append_committed_card_to_state,
    append_execution_facts_to_state,
    compress_messages_to_context_state,
    load_context_state,
    merge_context_state_update,
    render_runtime_context,
    save_context_state,
)
from core.prompt_utils import format_system_prompt_tool_list
from core.request_context import RequestContext, current_request_context, get_request_log_prefix
from tools.registry import register_all_tools, create_agent_registry
from tools.base import ToolRegistry
from storage.user_space import get_user_space
from storage.session_manager import (
    Session,
    get_session_manager,
    log_storage_event,
    run_observed_storage_stage,
)
from storage.session_lease import SessionBusyError, get_session_lease_manager
from storage.user_init import get_initializer
from skill_engine.skill_manager import (
    cleanup_idle_skill_managers,
    clear_skill_managers_for_path,
    reload_global_skill_catalog,
    get_skill_manager,
    get_skill_manager_cache_stats,
    reload_skill_manager,
)
from core.logging_config import logger, get_logger
from core.message_router import (
    ROUTE_CONTINUE_ACTIVE_TASK,
    ROUTE_SKILL_SUPPORTED,
    build_forced_skill_instruction,
    route_message,
)
from core.card_schema import load_card_schema

# 权限系统
from permission import (
    get_permission_service,
    get_limits,
    PathValidator,
    Permission
)
from tools.restricted_file_tools import register_restricted_file_tools
from tools.tool_output_store import has_session_tool_outputs, register_tool_output_tools
from tools.restricted_cmd_tools import (
    register_restricted_cmd_tools,
    register_skill_exec_tool,
    SkillExecutionGuard,
)
from tools.skill_schema_tools import register_skill_schema_tools_detailed
from tools.plan_tools import register_plan_tool
from tools.subagent_tools import register_subagent_tool
from tools.skill_switch_tools import register_switch_skill_tool
from tools.skill_view_tools import register_skill_view_tools
from tools.memory_tools import register_memory_tools
from tools.card_tools import CardCollector, build_card_output_prompt, register_emit_card_tool
from tools.voice_assistant_tools import register_voice_assistant_tools
from api.openai_compat_routes import (
    _register_external_tools,
    router as openai_compat_router,
    set_agent_turn_runner,
)
from voice_gateway.routes import (
    router as voice_gateway_router,
    set_voice_agent_runner,
)
from storage.file_memory_manager import get_file_memory_manager
from core.runtime_monitor import (
    create_monitored_task,
    get_running_tool_count,
    install_global_exception_hooks,
    tool_watchdog_loop,
)
from core.noncritical_io import NonCriticalIOQueue
from core.file_io_executor import (
    get_file_io_executor_stats,
    run_file_io,
    shutdown_file_io_executor,
)


# ============ 辅助函数 ============

_SYSTEM_TIMEZONE = ZoneInfo("Asia/Shanghai")
_SYSTEM_TIME_PROMPT_MARKER = "__CURRENT_SYSTEM_TIME_PROMPT__"


_skill_switch_stats_lock = asyncio.Lock()
_skill_switch_stats = {
    "attempts": 0,
    "successes": 0,
    "rollbacks": 0,
    "rejections": 0,
}
noncritical_io_queue = NonCriticalIOQueue(
    max_keys=config.NONCRITICAL_IO_QUEUE_MAX_KEYS,
    max_items_per_key=config.NONCRITICAL_IO_MAX_ITEMS_PER_KEY,
    workers=config.NONCRITICAL_IO_WORKERS,
    flush_interval_seconds=config.NONCRITICAL_IO_FLUSH_INTERVAL_SECONDS,
    max_retries=1,
)
_memory_cleanup_last_run: Dict[str, float] = {}
_memory_cleanup_lock = threading.Lock()


async def _change_skill_switch_stats(**deltas) -> None:
    async with _skill_switch_stats_lock:
        for key in _skill_switch_stats:
            _skill_switch_stats[key] = max(
                0,
                int(_skill_switch_stats[key]) + int(deltas.get(key, 0) or 0),
            )


def _log_skill_switch_event(
    event: str,
    *,
    user_id: str,
    from_skill: str,
    to_skill: str,
    runtime_epoch: int = 0,
    reason: str = "",
    error_type: str = "",
    elapsed_ms: int = 0,
) -> None:
    reason_summary = re.sub(r"\s+", " ", str(reason or "")).strip()[:160]
    message = (
        f"{get_request_log_prefix()}{event} user={user_id} "
        f"from_skill={from_skill} to_skill={to_skill} "
        f"runtime_epoch={int(runtime_epoch or 0)} elapsed_ms={max(0, int(elapsed_ms or 0))} "
        f"error_type={error_type} reason={reason_summary}"
    )
    if event == "SKILL_SWITCH_ROLLED_BACK":
        logger.error(message)
    elif event == "SKILL_SWITCH_REJECTED":
        logger.warning(message)
    else:
        logger.info(message)


@dataclass
class SkillRuntimeContext:
    """当前请求的 Skill 运行态。

    Skills 按 QwenPaw 风格作为可用能力注册：所有 enabled skills 的
    schema tools/脚本 guard 在 agent 创建时一次性就绪；路由命中的 skill
    只负责把该 skill 的完整说明注入本轮请求，不形成跨轮 active 状态。
    """

    skill_manager: Any = None
    available_skills: List[Any] = field(default_factory=list)
    selected_skill_context: Optional[Dict] = None
    requested_skill_name: str = ""
    selection_error: str = ""
    selected_skill_name: str = ""
    selected_skill_dir: str = ""
    selected_resources: Dict = field(default_factory=dict)
    registered_schema_tools: List[str] = field(default_factory=list)
    registered_schema_tools_by_skill: Dict[str, List[str]] = field(default_factory=dict)
    schema_registration_errors: Dict[str, List[str]] = field(default_factory=dict)
    execution_mode: str = "legacy"
    execution_error: str = ""
    requested_role: str = ""
    effective_role: str = ""
    effective_skill_scope: str = ""
    effective_skills_path: str = ""
    role_override_reason: str = ""
    allow_no_tool_response: bool = False
    card_collector: Any = None
    card_schema_errors: List[str] = field(default_factory=list)
    owned_tool_names: List[str] = field(default_factory=list)
    execution_guard: Any = None
    runtime_prompt: str = ""

    @property
    def has_selected_skill(self) -> bool:
        return bool(self.selected_skill_name and self.selected_skill_dir)

def _build_permissions_text(user_permissions: Dict = None) -> str:
    """将用户权限字典转换为简洁正向的能力摘要（避免列出大量 ❌ 负向噪音）。"""
    if not user_permissions:
        return "**当前已启用权限**：未获取到权限信息（仅以 API `tools` 实际开放为准）"

    permission_names = (
        (Permission.FILE_READ, "文件读取"),
        (Permission.FILE_WRITE, "文件写入"),
        (Permission.FILE_DELETE, "文件删除"),
        (Permission.FILE_LIST, "目录列表"),
        (Permission.CMD_EXEC, "命令执行"),
        (Permission.SKILL_USE, "使用 Skills"),
        (Permission.SKILL_CREATE, "创建 Skills"),
        (Permission.SKILL_DELETE, "删除 Skills"),
    )
    enabled = [
        label for perm_key, label in permission_names
        if user_permissions.get(perm_key, False)
    ]
    if not enabled:
        return "**当前已启用权限**：无文件或技能写执行权限（纯对话模式）；以 API `tools` 实际开放为准。"
    return (
        f"**当前已启用权限**：{'、'.join(enabled)}\n"
        "未列出的高危权限（如文件写入/删除、命令执行、管理 Skills）默认关闭，以 API `tools` 实际开放为准。"
    )


def _build_trace_id(user_id: str, session_id: str) -> str:
    raw = f"{user_id}|{session_id}|{time.time_ns()}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _debug_flow_enabled() -> bool:
    return str(getattr(config, "LOG_LEVEL", "") or "").strip().lower() == "debug"


def _safe_flow_field(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (list, tuple, set)):
        return len(value)
    if isinstance(value, dict):
        return len(value)
    return str(value)


def _log_flow_action(request_logger, trace_prefix: str, action: str, **fields):
    if not _debug_flow_enabled():
        return
    parts = [f"action={action}"]
    for key, value in fields.items():
        parts.append(f"{key}={_safe_flow_field(value)}")
    request_logger.debug(f"{trace_prefix}FLOW_ACTION {' '.join(parts)}")


def _format_active_task_continuation_prompt(active_task: Dict = None) -> str:
    if not isinstance(active_task, dict):
        return ""
    if active_task.get("status") != "waiting_user_input":
        return ""

    pending_input = str(active_task.get("pending_input") or "").strip()
    summary = str(active_task.get("summary") or "").strip()
    lines = [
        "\n\n## Active Task Continuation",
        "本轮用户输入是在回复上一轮等待用户确认/补参的任务，不是一个孤立的新请求。",
        "- 如果用户回复是“确认/确定/同意/可以/继续”等肯定控制词：按上一轮待确认信息继续流程；需要事实、文件、诊断、报表或业务动作时继续调用工具。",
        "- 如果用户回复是“取消/否/不确认/不同意”等否定控制词：停止当前任务，调用 `finish(status=\"success\", summary=\"已取消当前任务\")` 或给出简短取消确认。",
        "- 不要因为用户只输入“确认”就回答无法确认；应结合会话历史和 active_task 信息判断下一步。",
    ]
    if pending_input:
        lines.append(f"- 上一轮等待内容：{pending_input[:1200]}")
    if summary and summary != pending_input:
        lines.append(f"- 上一轮任务摘要：{summary[:1200]}")
    artifacts = active_task.get("artifacts")
    if artifacts:
        try:
            lines.append(f"- 已有关联 artifacts：{json.dumps(artifacts, ensure_ascii=False)[:1200]}")
        except Exception:
            pass
    return "\n".join(lines)


def _looks_auto_direct_stream(user_text: str, user_content, route_result: Dict = None) -> bool:
    """短寒暄流式请求可直接无工具回复，避免简单问候也进入工具循环。"""
    if not getattr(config, "STREAM_AUTO_DIRECT_ENABLED", False):
        return False
    if not isinstance(user_content, str):
        return False
    if isinstance(route_result, dict) and route_result.get("route_type") != "pass_through":
        return False

    text = (user_text or "").strip()
    if not text or len(text) > getattr(config, "STREAM_AUTO_DIRECT_MAX_CHARS", 24):
        return False

    normalized = re.sub(r"[\s!！。,.，？?]+", "", text.lower())
    safe_direct = {
        "hello",
        "hi",
        "你好",
        "您好",
        "嗨",
        "在吗",
        "谢谢",
        "感谢",
        "好的",
        "好",
        "你是谁",
        "你叫什么",
        "介绍一下你自己",
        "你能做什么",
        "你会什么",
    }
    return normalized in safe_direct


def _normalize_string_list(value) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    return []

def _get_routed_skill_name(route_result: Dict = None) -> str:
    """只在当前请求被明确路由到 Skill 时返回 skill 名称。"""
    if not isinstance(route_result, dict):
        return ""
    if route_result.get("route_type") not in {ROUTE_SKILL_SUPPORTED, ROUTE_CONTINUE_ACTIVE_TASK}:
        return ""
    return str(route_result.get("matched_skill") or "").strip()


async def _load_selected_skill_context(skill_manager, route_result: Dict = None) -> Optional[Dict]:
    """加载本轮路由命中的 Skill 说明；不读取或写入 session active_skill。"""
    if not skill_manager:
        return None

    routed_skill = _get_routed_skill_name(route_result)
    if not routed_skill:
        return None

    try:
        result = await skill_manager.prepare_skill(
            routed_skill,
            [],
        )
        if result.get("success"):
            return result
        logger.warning(
            f"[create_agent] ⚠️ 加载 selected skill 失败: skill={routed_skill} "
            f"error={result.get('error')}"
        )
    except Exception as exc:
        logger.warning(f"[create_agent] ⚠️ 加载 selected skill 异常: skill={routed_skill} error={exc}")
    return None


def _selected_skill_payload(selected_skill_context: Dict = None) -> Dict:
    """提取后端 prepare_skill 响应中的 skill payload。"""
    if not isinstance(selected_skill_context, dict) or not selected_skill_context.get("success"):
        return {}
    skill = selected_skill_context.get("skill") or {}
    return skill if isinstance(skill, dict) else {}


def _bind_selected_skill_request_context(selected_skill_context: Dict = None) -> tuple:
    """把本轮 selected skill 写入 request context，供日志、执行目录兜底和子进程环境使用。"""
    skill = _selected_skill_payload(selected_skill_context)
    skill_name = str(skill.get("name") or "").strip()
    skill_dir = str(skill.get("skill_dir") or "").strip()
    resources = skill.get("available_resources") or {}
    if not isinstance(resources, dict):
        resources = {}

    if skill_name and skill_dir:
        ctx = current_request_context.get()
        if ctx is not None:
            ctx.active_skill_name = skill_name
            ctx.active_skill_dir = skill_dir

    return skill_name, skill_dir, resources


async def _build_skill_runtime_context(
    *,
    skill_manager,
    user_permissions: Dict,
    route_result: Dict = None,
    bind_request_context: bool = True,
) -> SkillRuntimeContext:
    """构建当前请求统一的 Skill 运行态。"""
    runtime = SkillRuntimeContext(skill_manager=skill_manager)
    ctx = current_request_context.get()
    if ctx is not None:
        runtime.requested_role = str(getattr(ctx, "requested_role", "") or "")
        runtime.effective_role = str(getattr(ctx, "effective_role", "") or "")
        runtime.effective_skill_scope = str(getattr(ctx, "effective_skill_scope", "") or "")
        runtime.effective_skills_path = str(getattr(ctx, "effective_skills_path", "") or "")
        runtime.role_override_reason = str(getattr(ctx, "role_override_reason", "") or "")
    if skill_manager is not None:
        runtime.available_skills = skill_manager.get_all_skills()

    has_skill_permission = bool(user_permissions and user_permissions.get(Permission.SKILL_USE, False))
    if not skill_manager or not has_skill_permission:
        return runtime

    runtime.requested_skill_name = _get_routed_skill_name(route_result)
    runtime.selected_skill_context = await _load_selected_skill_context(
        skill_manager,
        route_result=route_result,
    )
    selected_skill = _selected_skill_payload(runtime.selected_skill_context)
    if bind_request_context:
        (
            runtime.selected_skill_name,
            runtime.selected_skill_dir,
            runtime.selected_resources,
        ) = _bind_selected_skill_request_context(runtime.selected_skill_context)
    else:
        runtime.selected_skill_name = str(selected_skill.get("name") or "").strip()
        runtime.selected_skill_dir = str(selected_skill.get("skill_dir") or "").strip()
        selected_resources = selected_skill.get("available_resources") or {}
        runtime.selected_resources = selected_resources if isinstance(selected_resources, dict) else {}

    if runtime.requested_skill_name and not runtime.has_selected_skill:
        runtime.selection_error = (
            f"Skill `{runtime.requested_skill_name}` 未能完成运行态准备"
        )

    if runtime.has_selected_skill:
        selected_skill = next(
            (
                skill for skill in runtime.available_skills
                if str(getattr(skill, "name", "") or "").strip() == runtime.selected_skill_name
            ),
            None,
        )
        selected_context = (
            runtime.selected_skill_context
            if isinstance(runtime.selected_skill_context, dict)
            else {}
        )
        selected_context_skill = selected_context.get("skill") or {}
        runtime.execution_mode = str(
            getattr(selected_skill, "execution_mode", "")
            or selected_context_skill.get("execution_mode")
            or "legacy"
        ).strip().lower()
        runtime.execution_error = str(
            getattr(selected_skill, "execution_mode_error", "")
            or selected_context_skill.get("execution_mode_error")
            or ""
        ).strip()
        runtime.allow_no_tool_response = bool(
            getattr(selected_skill, "allow_no_tool_response", False)
            or selected_context_skill.get("allow_no_tool_response", False)
        )
        if runtime.execution_mode not in {"legacy", "schema_only", "schema_and_raw", "raw_only"}:
            runtime.execution_error = runtime.execution_error or (
                f"不支持的 execution.mode: {runtime.execution_mode or '<empty>'}"
            )
            runtime.execution_mode = "invalid"
            logger.error(
                f"[create_agent] ❌ SKILL_EXECUTION_MODE_INVALID "
                f"skill={runtime.selected_skill_name} error={runtime.execution_error}"
            )
        logger.info(
            f"[create_agent] 🎯 selected skill ready: "
            f"skill={runtime.selected_skill_name} dir={runtime.selected_skill_dir} "
            f"execution_mode={runtime.execution_mode}"
        )

    return runtime


def _register_enabled_skill_runtime_tools(
    *,
    registry,
    runtime: SkillRuntimeContext,
    user_permissions: Dict,
    permission_service,
    user_id: str,
    skill_execution_guard,
) -> List[str]:
    """注册 selected Skill 及其依赖的脚本 guard 和 tool_schema.yaml 专用工具。"""
    if not runtime or not runtime.has_selected_skill:
        return []
    if not runtime.available_skills or not user_permissions.get(Permission.SKILL_USE, False):
        return []
    if runtime.execution_mode == "invalid":
        return []

    skills_by_name = {
        str(getattr(skill, "name", "") or "").strip(): skill
        for skill in runtime.available_skills
        if str(getattr(skill, "name", "") or "").strip()
    }

    selected_context = runtime.selected_skill_context if isinstance(runtime.selected_skill_context, dict) else {}
    prepared_dependencies = selected_context.get("prepared_dependencies") or []
    if isinstance(prepared_dependencies, str):
        prepared_dependencies = [prepared_dependencies]

    target_names = []
    visited = set()

    def add_target(name: str):
        clean_name = str(name or "").strip()
        if not clean_name or clean_name in visited:
            return
        visited.add(clean_name)
        target_names.append(clean_name)
        skill = skills_by_name.get(clean_name)
        for dep_name in list(getattr(skill, "depends_on", []) or []) if skill else []:
            add_target(dep_name)

    add_target(runtime.selected_skill_name)
    for dep_name in prepared_dependencies:
        add_target(dep_name)

    all_registered = []
    for skill_name in target_names:
        skill = skills_by_name.get(skill_name)
        if skill:
            location = str(getattr(skill, "location", "") or "").strip()
            if not location:
                continue
            skill_dir = str(Path(location).parent)
            scripts = list(getattr(skill, "scripts", []) or [])
        elif skill_name == runtime.selected_skill_name and runtime.selected_skill_dir:
            skill_dir = runtime.selected_skill_dir
            scripts = list((runtime.selected_resources or {}).get("scripts", []) or [])
        else:
            continue

        if skill_execution_guard:
            skill_execution_guard.activate(skill_dir, scripts)
        if runtime.execution_mode == "raw_only":
            continue
        registration = register_skill_schema_tools_detailed(
            registry,
            skill_dir=skill_dir,
            user_id=user_id,
            permission_service=permission_service,
            skill_guard=skill_execution_guard,
            skill_side_effect=bool(getattr(skill, "side_effect", False)) if skill else False,
        )
        runtime.registered_schema_tools_by_skill[skill_name] = list(registration.registered_tools)
        if registration.errors:
            runtime.schema_registration_errors[skill_name] = list(registration.errors)
            logger.warning(
                f"[create_agent] ⚠️ SKILL_SCHEMA_REGISTRATION_PARTIAL "
                f"user={user_id} skill={skill_name} errors={registration.errors}"
            )
        all_registered.extend(registration.registered_tools)

        if skill_name == runtime.selected_skill_name and runtime.execution_mode == "schema_only":
            if not registration.schema_present:
                runtime.execution_error = "schema_only 未找到 tool_schema.yaml/tool_schema.yml"
                logger.error(
                    f"[create_agent] ❌ SKILL_SCHEMA_ONLY_SCHEMA_MISSING "
                    f"user={user_id} skill={skill_name} dir={skill_dir}"
                )
            elif not registration.registered_tools:
                detail = "；".join(registration.errors) or "没有成功注册的专用工具"
                runtime.execution_error = f"schema_only schema 注册失败：{detail}"
                logger.error(
                    f"[create_agent] ❌ SKILL_SCHEMA_ONLY_REGISTRATION_EMPTY "
                    f"user={user_id} skill={skill_name} errors={registration.errors}"
                )
            if runtime.execution_error:
                break

    runtime.registered_schema_tools = all_registered
    if all_registered:
        logger.info(
            f"[create_agent] ✅ 注册 selected Skill 专用工具: "
            f"user={user_id}, skills={target_names}, tools={all_registered}"
        )
    if runtime.execution_error:
        logger.error(
            f"[create_agent] ❌ SKILL_EXECUTION_CONFIGURATION_ERROR "
            f"user={user_id} skill={runtime.selected_skill_name} "
            f"execution_mode={runtime.execution_mode} error={runtime.execution_error}"
        )
    return all_registered


def _register_selected_skill_card_tool(
    *,
    registry,
    runtime: SkillRuntimeContext,
    card_id: str,
) -> Optional[CardCollector]:
    """Register emit_card only for the currently selected primary Skill."""
    if (
        not runtime
        or not runtime.has_selected_skill
        or runtime.execution_mode == "invalid"
        or bool(runtime.execution_error)
    ):
        return None

    try:
        registration = load_card_schema(
            runtime.selected_skill_dir,
            runtime.selected_skill_name,
        )
    except Exception as exc:
        runtime.card_schema_errors = [f"卡片 schema 加载异常: {type(exc).__name__}: {exc}"]
        logger.opt(exception=exc).warning(
            f"[create_agent] ⚠️ SKILL_CARD_SCHEMA_LOAD_FAILED "
            f"skill={runtime.selected_skill_name} error={type(exc).__name__}: {exc}"
        )
        return None
    runtime.card_schema_errors = list(registration.errors)
    if registration.errors:
        logger.warning(
            f"[create_agent] ⚠️ SKILL_CARD_SCHEMA_INVALID "
            f"skill={runtime.selected_skill_name} errors={registration.errors}"
        )
        return None
    if not registration.definitions:
        return None

    collector = CardCollector(
        registration.definitions,
        card_id=str(card_id or "").strip(),
        max_payload_bytes=max(1, int(getattr(config, "CARD_PAYLOAD_MAX_BYTES", 64 * 1024))),
    )
    register_emit_card_tool(registry, collector)
    runtime.card_collector = collector
    logger.info(
        f"[create_agent] ✅ 注册 Skill 卡片工具: "
        f"skill={runtime.selected_skill_name} card_types={sorted(registration.definitions)}"
    )
    return collector


class SkillSwitchPreparationError(RuntimeError):
    """目标 Skill 无法构建成可提交运行态。"""


@dataclass
class PreparedSkillRuntime:
    runtime: SkillRuntimeContext
    tools: Dict[str, Any]
    guard: SkillExecutionGuard
    runtime_prompt: str = ""


class SkillRuntimeBinder:
    """预构建并提交请求级 Skill 运行态。"""

    def __init__(
        self,
        *,
        skill_manager,
        user_permissions: Dict,
        permission_service,
        user_id: str,
        card_id: str = "",
    ):
        self.skill_manager = skill_manager
        self.user_permissions = dict(user_permissions or {})
        self.permission_service = permission_service
        self.user_id = str(user_id or "")
        self.card_id = str(card_id or "")

    async def prepare(self, skill_name: str) -> PreparedSkillRuntime:
        target_name = str(skill_name or "").strip()
        if not target_name:
            raise SkillSwitchPreparationError("目标 Skill 名称为空")

        runtime = await _build_skill_runtime_context(
            skill_manager=self.skill_manager,
            user_permissions=self.user_permissions,
            route_result={
                "route_type": ROUTE_SKILL_SUPPORTED,
                "matched_skill": target_name,
                "reason": "model_requested_switch",
            },
            bind_request_context=False,
        )
        if not runtime.has_selected_skill:
            raise SkillSwitchPreparationError(f"目标 Skill `{target_name}` 不可用")
        if runtime.execution_error:
            raise SkillSwitchPreparationError(runtime.execution_error)

        registry = ToolRegistry()
        guard = SkillExecutionGuard()
        _register_enabled_skill_runtime_tools(
            registry=registry,
            runtime=runtime,
            user_permissions=self.user_permissions,
            permission_service=self.permission_service,
            user_id=self.user_id,
            skill_execution_guard=guard,
        )
        if runtime.execution_error:
            raise SkillSwitchPreparationError(runtime.execution_error)

        _register_selected_skill_card_tool(
            registry=registry,
            runtime=runtime,
            card_id=self.card_id,
        )

        if runtime.execution_mode in {"legacy", "schema_and_raw", "raw_only"}:
            register_restricted_cmd_tools(
                registry,
                self.permission_service,
                self.user_id,
                self.user_permissions.get(Permission.CMD_EXEC_ADMIN, False),
            )
            register_skill_exec_tool(
                registry,
                self.permission_service,
                self.user_id,
                skill_guard=guard,
                include_file_helpers=True,
            )

        runtime.owned_tool_names = list(registry.tools)
        runtime.execution_guard = guard
        runtime.runtime_prompt = _format_selected_skill_prompt(
            runtime.selected_skill_context,
            registered_schema_tools=runtime.registered_schema_tools,
            raw_skill_exec_available=bool(registry.get("skill_exec_command")),
        ) + _format_card_output_prompt(runtime)
        return PreparedSkillRuntime(
            runtime=runtime,
            tools=dict(registry.tools),
            guard=guard,
            runtime_prompt=runtime.runtime_prompt,
        )

    async def switch(
        self,
        agent: AgentLoop,
        skill_name: str,
        *,
        reason: str = "",
    ) -> Dict[str, Any]:
        started_at = time.monotonic()
        target_name = str(skill_name or "").strip()
        switch_reason = str(reason or "").strip()
        current_runtime = getattr(agent, "skill_runtime_context", None)
        source_name = str(
            getattr(agent, "required_skill_name", "")
            or getattr(current_runtime, "selected_skill_name", "")
            or getattr(current_runtime, "requested_skill_name", "")
            or getattr(agent, "_last_skill_name", "")
            or ""
        ).strip()
        await _change_skill_switch_stats(attempts=1)
        _log_skill_switch_event(
            "SKILL_SWITCH_REQUESTED",
            user_id=self.user_id,
            from_skill=source_name,
            to_skill=target_name,
            runtime_epoch=int(getattr(agent, "skill_runtime_epoch", 1) or 1),
            reason=switch_reason,
        )

        async def reject(error_type: str, *, target: str = "", error: str = "") -> Dict[str, Any]:
            await _change_skill_switch_stats(rejections=1)
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            _log_skill_switch_event(
                "SKILL_SWITCH_REJECTED",
                user_id=self.user_id,
                from_skill=source_name,
                to_skill=target or target_name,
                runtime_epoch=int(getattr(agent, "skill_runtime_epoch", 1) or 1),
                reason=switch_reason,
                error_type=error_type,
                elapsed_ms=elapsed_ms,
            )
            payload = {
                "success": False,
                "status": "rejected",
                "error_type": error_type,
                "from_skill": source_name,
                "to_skill": target or target_name,
            }
            if error:
                payload["error"] = error
            return payload

        if not target_name:
            return await reject("missing_skill_name")
        if source_name.lower() == target_name.lower():
            return await reject("same_skill")

        switch_count = int(getattr(agent, "skill_switch_count", 0) or 0)
        max_switches = max(0, int(getattr(config, "MAX_SKILL_SWITCHES_PER_TURN", 3)))
        if switch_count >= max_switches:
            return await reject("switch_limit_reached")

        available_names = [
            str(getattr(skill, "name", "") or "").strip()
            for skill in (self.skill_manager.get_all_skills() if self.skill_manager else [])
        ]
        canonical_target = next(
            (name for name in available_names if name.lower() == target_name.lower()),
            "",
        )
        if not canonical_target:
            return await reject("skill_unavailable")

        try:
            prepared = await self.prepare(canonical_target)
        except SkillSwitchPreparationError as exc:
            return await reject(
                "preparation_failed",
                target=canonical_target,
                error=str(exc),
            )
        _log_skill_switch_event(
            "SKILL_SWITCH_PREPARED",
            user_id=self.user_id,
            from_skill=source_name,
            to_skill=canonical_target,
            runtime_epoch=int(getattr(agent, "skill_runtime_epoch", 1) or 1),
            reason=switch_reason,
            elapsed_ms=int((time.monotonic() - started_at) * 1000),
        )

        old_runtime = current_runtime
        old_owned_names = set(getattr(old_runtime, "owned_tool_names", []) or [])
        old_registry_tools = dict(agent.registry.tools)
        stable_tools = {
            name: tool
            for name, tool in old_registry_tools.items()
            if name not in old_owned_names and name != "switch_skill"
        }
        collisions = sorted(set(stable_tools).intersection(prepared.tools))
        if collisions:
            return await reject(
                "tool_name_conflict",
                target=canonical_target,
                error=f"目标 Skill 工具与基础工具冲突: {', '.join(collisions)}",
            )

        ctx = current_request_context.get()
        old_ctx_skill_name = str(getattr(ctx, "active_skill_name", "") or "") if ctx else ""
        old_ctx_skill_dir = str(getattr(ctx, "active_skill_dir", "") or "") if ctx else ""
        state_snapshot = {
            "skill_execution_guard": getattr(agent, "skill_execution_guard", None),
            "system_prompt": getattr(agent, "system_prompt", ""),
            "required_skill_name": getattr(agent, "required_skill_name", None),
            "route_result": dict(getattr(agent, "route_result", {}) or {}),
            "skill_runtime_context": old_runtime,
            "last_skill_name": getattr(agent, "_last_skill_name", None),
            "last_skill_dir": getattr(agent, "_last_skill_dir", None),
            "schema_tool_names": set(getattr(agent, "skill_schema_tool_names", set()) or set()),
            "card_collector": getattr(agent, "card_collector", None),
            "runtime_epoch": int(getattr(agent, "skill_runtime_epoch", 1) or 1),
            "switch_count": switch_count,
        }

        try:
            next_tools = dict(stable_tools)
            next_tools.update(prepared.tools)
            next_registry = ToolRegistry()
            next_registry.tools = next_tools
            register_switch_skill_tool(
                next_registry,
                available_skill_names=available_names,
                current_skill_name=canonical_target,
            )

            next_route = dict(state_snapshot["route_result"])
            next_route.update({
                "route_type": ROUTE_SKILL_SUPPORTED,
                "matched_skill": canonical_target,
                "reason": "model_requested_switch",
                "switch_reason": switch_reason,
            })

            agent.registry.tools = dict(next_registry.tools)
            agent.skill_execution_guard = prepared.guard
            agent.skill_runtime_context = prepared.runtime
            agent.required_skill_name = canonical_target
            agent.allow_no_tool_response = bool(prepared.runtime.allow_no_tool_response)
            agent.route_result = next_route
            agent._last_skill_name = canonical_target
            agent._last_skill_dir = prepared.runtime.selected_skill_dir
            agent.skill_schema_tool_names = set(prepared.runtime.registered_schema_tools)
            agent.card_collector = prepared.runtime.card_collector
            agent.skill_runtime_epoch = state_snapshot["runtime_epoch"] + 1
            agent.skill_switch_count = switch_count + 1
            if ctx is not None:
                ctx.active_skill_name = canonical_target
                ctx.active_skill_dir = prepared.runtime.selected_skill_dir

            append_only = bool(getattr(config, "SKILL_SWITCH_APPEND_ONLY_ENABLED", True))
            skill_instructions = ""
            if append_only:
                skill_instructions = _build_skill_switch_instructions(
                    prepared.runtime,
                    agent.registry,
                    task_text=str(next_route.get("task_text") or ""),
                )
                prepared.runtime.runtime_prompt = skill_instructions
            else:
                _rebuild_agent_system_prompt(
                    agent,
                    runtime=prepared.runtime,
                    route_result=next_route,
                )
        except Exception as exc:
            agent.registry.tools = old_registry_tools
            agent.skill_execution_guard = state_snapshot["skill_execution_guard"]
            agent.system_prompt = state_snapshot["system_prompt"]
            agent.required_skill_name = state_snapshot["required_skill_name"]
            agent.allow_no_tool_response = bool(
                getattr(state_snapshot["skill_runtime_context"], "allow_no_tool_response", False)
            )
            agent.route_result = state_snapshot["route_result"]
            agent.skill_runtime_context = state_snapshot["skill_runtime_context"]
            agent._last_skill_name = state_snapshot["last_skill_name"]
            agent._last_skill_dir = state_snapshot["last_skill_dir"]
            agent.skill_schema_tool_names = state_snapshot["schema_tool_names"]
            agent.card_collector = state_snapshot["card_collector"]
            agent.skill_runtime_epoch = state_snapshot["runtime_epoch"]
            agent.skill_switch_count = state_snapshot["switch_count"]
            if ctx is not None:
                ctx.active_skill_name = old_ctx_skill_name
                ctx.active_skill_dir = old_ctx_skill_dir
            await _change_skill_switch_stats(rollbacks=1)
            _log_skill_switch_event(
                "SKILL_SWITCH_ROLLED_BACK",
                user_id=self.user_id,
                from_skill=source_name,
                to_skill=canonical_target,
                runtime_epoch=state_snapshot["runtime_epoch"],
                reason=switch_reason,
                error_type="commit_failed",
                elapsed_ms=int((time.monotonic() - started_at) * 1000),
            )
            return {
                "success": False,
                "status": "rolled_back",
                "error_type": "commit_failed",
                "error": str(exc),
                "from_skill": source_name,
                "to_skill": canonical_target,
            }

        old_card_collector = state_snapshot["card_collector"]
        if old_card_collector is not None and old_card_collector is not agent.card_collector:
            try:
                old_card_collector.clear()
            except Exception:
                pass
        await _change_skill_switch_stats(successes=1)
        _log_skill_switch_event(
            "SKILL_SWITCH_COMMITTED",
            user_id=self.user_id,
            from_skill=source_name,
            to_skill=canonical_target,
            runtime_epoch=agent.skill_runtime_epoch,
            reason=switch_reason,
            elapsed_ms=int((time.monotonic() - started_at) * 1000),
        )
        activated_tools = sorted(prepared.tools.keys())
        card_types = (
            sorted(prepared.runtime.card_collector.definitions)
            if getattr(prepared.runtime, "card_collector", None) is not None
            else []
        )
        result_payload: Dict[str, Any] = {
            "success": True,
            "status": "switched",
            "from_skill": source_name,
            "to_skill": canonical_target,
            "reason": switch_reason,
            "runtime_epoch": agent.skill_runtime_epoch,
            "activated_tools": activated_tools,
            "supports_emit_card": "emit_card" in prepared.tools,
            "card_types": card_types,
        }
        if skill_instructions:
            result_payload["skill_instructions"] = skill_instructions
        return result_payload


def _format_card_output_prompt(runtime: SkillRuntimeContext = None) -> str:
    if not runtime or runtime.card_collector is None:
        return ""
    return build_card_output_prompt()


def _is_skill_flow_active(runtime: SkillRuntimeContext = None) -> bool:
    """只有服务端成功准备了本轮 selected Skill，才开放 Skill 流程内工具。"""
    return bool(runtime and runtime.has_selected_skill)


def _skill_declares_card_schema(skill: Any) -> bool:
    """检查 Skill 目录是否声明了 card_schema.yaml/.yml（客观能力元数据，非流程规则）。"""
    location = str(getattr(skill, "location", "") or "").strip()
    if not location:
        return False
    skill_dir = Path(location).parent
    return any((skill_dir / filename).is_file() for filename in ("card_schema.yaml", "card_schema.yml"))


def _format_available_skills_prompt(skills: List[Any]) -> str:
    """格式化轻量 Skill 菜单。完整说明只在 Selected Skill 或 skill_view 中出现。"""
    lines = [
        "\n\n## Available Skills",
        "",
        "Only these specialized skills are available. Do not invent skill names.",
        "",
    ]

    for skill in skills:
        name = str(getattr(skill, "name", "") or "").strip()
        description = str(getattr(skill, "description", "") or "").strip()
        triggers = _normalize_string_list(getattr(skill, "triggers", []))
        if not name:
            continue
        line = f"- **{name}**"
        if _skill_declares_card_schema(skill):
            line += " [支持结构化卡片/emit_card]"
        if description:
            if len(description) > 260:
                description = description[:260].rstrip() + "..."
            line += f": {description}"
        if triggers:
            line += f" (triggers: {', '.join(triggers[:6])})"
        lines.append(line)

    return "\n".join(lines) + "\n"


def _format_no_skills_prompt(reason: str) -> str:
    messages = {
        "none": "**No skills available.** 你（用户）当前没有任何可用的 Skills。",
        "permission": "**Skills are not available for this user.** 你没有使用 Skills 的权限。",
        "error": "**Skills could not be loaded.**",
    }
    message = messages.get(reason, messages["error"])
    return (
        "\n\n## Available Skills\n\n"
        f"{message}\n\n"
        "Do not list, guess, or imply skill names that are not shown here.\n"
    )


def _format_selected_skill_prompt(
    selected_skill_context: Dict = None,
    task_text: str = "",
    registered_schema_tools: Optional[List[str]] = None,
    raw_skill_exec_available: bool = True,
) -> str:
    """将本轮路由命中的 Skill body 注入 system prompt。"""
    if not selected_skill_context or not selected_skill_context.get("success"):
        return ""

    skill = _selected_skill_payload(selected_skill_context)
    skill_name = str(skill.get("name") or "").strip()
    if not skill_name:
        return ""

    skill_dir = str(skill.get("skill_dir") or "").strip()
    resources = skill.get("available_resources") or {}
    scripts = _normalize_string_list(resources.get("scripts", []))
    instructions = str(skill.get("body") or skill.get("instructions") or "").strip()
    allow_no_tool_response = bool(skill.get("allow_no_tool_response", False))

    schema_tools: List[str] = []
    seen_schema_tools = set()
    for raw_name in registered_schema_tools or []:
        name = str(raw_name or "").strip()
        if name and name not in seen_schema_tools:
            schema_tools.append(name)
            seen_schema_tools.add(name)

    lines = [
        "\n\n## Selected Skill",
        f"本轮请求已选中 Skill `{skill_name}`。这只是当前请求的执行上下文，不是会话状态。",
    ]
    task_text = str(task_text or "").strip()
    if task_text:
        lines.append(f"- **用户任务**: {task_text}")
    if allow_no_tool_response:
        lines.append(
            "- **直接回答能力**: 本 Skill 允许在无需调用工具时直接基于用户输入和 Skill 说明返回文本；"
            "不要为了形式完成而调用工具或编造工具结果。"
        )
    if skill_dir:
        lines.append(f"- `skill_dir`: `{skill_dir}`")
        lines.append("- `scripts/`、`references/`、`assets/` 路径均相对于该 `skill_dir`。")

    # 明确列出可用工具，让模型知道"下一步该调什么"
    if schema_tools:
        lines.append(f"- **可用专用业务工具（优先直接调用）**: {', '.join(f'`{t}`' for t in schema_tools)}")
    elif raw_skill_exec_available and scripts:
        lines.append(
            "- **白名单 CLI 写法**: 如需执行 `lanke`，调用 "
            '`skill_exec_command(target_type="cli", cli_name="lanke", args=["业务命令", "..."])`；'
            '不要写成 `script="scripts/lanke"`，也不要写成 `args=["lanke", ...]`。'
        )
        lines.append(
            "- **脚本执行方式**: 只有确实需要本地脚本时才调用 "
            f"`skill_exec_command(target_type=\"script\", script=\"scripts/<文件名>\", args=[...])`，"
            f"可用脚本: {', '.join(f'`scripts/{s}`' for s in scripts)}"
        )
    elif raw_skill_exec_available:
        lines.append(
            "- **执行方式**: 按 Skill 说明使用可用工具；不要编造脚本路径或业务工具名。"
            '如需执行 `lanke`，使用 `target_type="cli"` 和 `cli_name="lanke"`，不要加 `scripts/`，args 也不要重复 `lanke`。'
        )
    else:
        lines.append(
            "- **执行方式**: 当前没有可用的 Skill 业务执行工具；"
            "不要编造工具名、CLI、脚本路径或执行结果。"
        )

    if instructions:
        lines.extend([
            "",
            "### Skill Instructions",
            instructions,
        ])

    loaded_references = selected_skill_context.get("loaded_references") or []
    if loaded_references:
        lines.append("")
        lines.append("### Loaded References")
        for ref in loaded_references:
            ref_name = str(ref.get("name") or "").strip()
            ref_content = str(ref.get("content") or "").strip()
            if not ref_name or not ref_content:
                continue
            lines.extend([
                f"#### {ref_name}",
                ref_content,
            ])

    execution_guide = str(selected_skill_context.get("execution_guide") or "").strip()
    if execution_guide:
        lines.extend(["", execution_guide])

    return "\n".join(lines) + "\n"


def _format_skill_selection_error_prompt(
    runtime: SkillRuntimeContext = None,
    *,
    switch_available: bool = False,
) -> str:
    if not runtime or not runtime.selection_error:
        return ""
    skill_name = runtime.requested_skill_name or "未知 Skill"
    if switch_available:
        recovery = (
            "如果 Available Skills 中存在其他明确匹配的 Skill，可以调用 `switch_skill` 继续当前任务；"
            "不得重新选择这个失败的 Skill。"
        )
    else:
        recovery = "当前没有可用的替代 Skill，请向用户简短说明该能力暂时不可用。"
    return (
        "\n\n## Skill Selection Error\n"
        f"服务端未能为本轮请求准备 Skill `{skill_name}`。"
        "不得假定该 Skill 已加载，也不得编造其工具或执行结果。"
        f"{recovery}\n"
    )


def _format_skill_execution_error_prompt(
    runtime: SkillRuntimeContext = None,
    *,
    switch_available: bool = False,
) -> str:
    if not runtime or not runtime.execution_error:
        return ""
    if switch_available:
        recovery = (
            "如果 Available Skills 中存在其他明确匹配的 Skill，可以调用 `switch_skill`；"
            "否则请向用户简短说明 Skill 配置错误。"
        )
    else:
        recovery = "请向用户简短说明 Skill 配置错误。"
    return (
        "\n\n## Skill Configuration Error\n"
        f"当前 Skill `{runtime.selected_skill_name}` 无法安全执行："
        f"{runtime.execution_error}。\n"
        "不得声称业务操作成功，不得尝试改用命令或脚本绕过当前 Skill 的安全约束；"
        f"{recovery}\n"
    )


def _format_skill_exec_supplement_prompt(registry) -> str:
    if not registry or not registry.get("skill_exec_command"):
        return ""
    return (
        "\n\n## Skill 执行补充\n"
        "- 优先调用专用业务工具；使用 `skill_exec_command` 时，白名单 CLI 用 "
        '`target_type="cli"` + `cli_name`，本地脚本用 '
        '`target_type="script"` + `script`。\n'
        "- 不要传旧版路径字段、整条命令字段或执行目录字段；"
        "后端会基于当前 Skill scope 注入执行目录。\n"
        "- 不要在同一批工具调用中同时查看 Skill 上下文并执行；"
        "先拿前置结果，下一轮再执行最终业务工具。\n"
    )


def _build_skill_switch_instructions(
    runtime: SkillRuntimeContext,
    registry,
    *,
    task_text: str = "",
) -> str:
    """构造轮内 switch_skill Append-Only 注入的 Skill 指令正文（不改写 system_prompt，保护 Prefix/KV Cache）。"""
    parts = [
        _format_selected_skill_prompt(
            runtime.selected_skill_context if runtime else None,
            task_text=task_text,
            registered_schema_tools=(runtime.registered_schema_tools if runtime else []),
            raw_skill_exec_available=bool(registry and registry.get("skill_exec_command")),
        ),
        _format_card_output_prompt(runtime),
        _format_skill_exec_supplement_prompt(registry),
    ]
    return "\n\n".join(part.strip() for part in parts if str(part or "").strip())


def _compose_agent_system_prompt(
    base_prompt: str,
    runtime: SkillRuntimeContext,
    registry,
    *,
    task_text: str = "",
    route_result: Dict = None,
    active_task: Dict = None,
) -> str:
    """用稳定基础 Prompt 和当前 Skill 运行态重建完整 system prompt。"""
    prompt = str(base_prompt or "")
    prompt += _format_selected_skill_prompt(
        runtime.selected_skill_context if runtime else None,
        task_text=task_text,
        registered_schema_tools=(runtime.registered_schema_tools if runtime else []),
        raw_skill_exec_available=bool(registry and registry.get("skill_exec_command")),
    )
    prompt += _format_card_output_prompt(runtime)
    switch_available = bool(registry and registry.get("switch_skill"))
    prompt += _format_skill_selection_error_prompt(
        runtime,
        switch_available=switch_available,
    )
    prompt += _format_skill_execution_error_prompt(
        runtime,
        switch_available=switch_available,
    )
    prompt += _format_skill_exec_supplement_prompt(registry)

    route_instruction = build_forced_skill_instruction(
        route_result if isinstance(route_result, dict) else {},
        runtime.selected_skill_name if runtime else "",
    )
    if route_instruction:
        prompt += route_instruction
    if (
        isinstance(route_result, dict)
        and route_result.get("route_type") == ROUTE_CONTINUE_ACTIVE_TASK
    ):
        prompt += _format_active_task_continuation_prompt(active_task or {})
    return prompt


def _rebuild_agent_system_prompt(
    agent: AgentLoop,
    *,
    runtime: SkillRuntimeContext = None,
    route_result: Dict = None,
) -> str:
    """Rebuild runtime prompt while preserving request-scoped context suffix."""
    runtime = runtime if runtime is not None else getattr(agent, "skill_runtime_context", None)
    route_result = (
        route_result
        if isinstance(route_result, dict)
        else (getattr(agent, "route_result", {}) or {})
    )
    base_prompt = str(getattr(agent, "base_system_prompt", "") or "")
    composed_prompt = _compose_agent_system_prompt(
        base_prompt,
        runtime,
        getattr(agent, "registry", None),
        task_text=str(route_result.get("task_text") or ""),
        route_result=route_result,
        active_task=getattr(agent, "active_task_context", None),
    )
    if runtime is not None:
        runtime.runtime_prompt = composed_prompt[len(base_prompt):]
    # System Prompt 保持纯静态；动态运行时上下文通过 agent.runtime_context 挂载在末尾。
    agent.system_prompt = composed_prompt
    return agent.system_prompt


_STATIC_TIME_TOOL_GUIDANCE = (
    "\n\n## 时间与相对日期规则\n"
    "当前时间快照将在每轮运行时上下文 `<runtime_context>` 中提供。"
    "当用户询问今天几号、星期几等日历问题时，以该时间快照为准。"
    "当用户询问现在几点、精确当前时间、经过多久等时间敏感问题时，"
    "必须调用 `get_current_datetime`，不要从日期推断具体时间。"
    "当业务查询、统计、报表或 Skill 参数里出现“今天/昨天/明天/本周/上周/本月/上个月/近N天（如近2天、近两天）/未来N天（如未来两天）/近半年/近一年”等相对日期时，"
    "必须调用 `resolve_relative_date_range` 获得确定的 start_date/end_date，不要自己手算日期范围。\n"
)


# ============ 数据模型 ============


@dataclass
class StreamRequestHandle:
    user_id: str
    session_id: str
    request_id: str
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    started_at: float = field(default_factory=time.time)


class StreamRequestRegistry:
    """本进程正在运行的流式请求。跨节点取消由 NAS 收件箱转成本地事件。"""

    def __init__(self):
        self._handles: Dict[Tuple[str, str, str], StreamRequestHandle] = {}
        self._lock = asyncio.Lock()

    def _key(self, user_id: str, session_id: str, request_id: str) -> Tuple[str, str, str]:
        return (user_id, session_id, request_id)

    async def register(self, user_id: str, session_id: str, request_id: str) -> StreamRequestHandle:
        handle = StreamRequestHandle(user_id=user_id, session_id=session_id, request_id=request_id)
        async with self._lock:
            self._handles[self._key(user_id, session_id, request_id)] = handle
        return handle

    async def unregister(self, user_id: str, session_id: str, request_id: str):
        async with self._lock:
            self._handles.pop(self._key(user_id, session_id, request_id), None)

    async def cancel(self, user_id: str, session_id: str, request_id: str) -> bool:
        async with self._lock:
            handle = self._handles.get(self._key(user_id, session_id, request_id))
        if not handle:
            return False
        handle.cancel_event.set()
        return True

    async def count(self) -> int:
        async with self._lock:
            return len(self._handles)

    async def snapshot(self) -> List[StreamRequestHandle]:
        async with self._lock:
            return list(self._handles.values())


stream_request_registry = StreamRequestRegistry()

_stream_cancel_stats_lock = threading.Lock()
_stream_cancel_stats = {
    "inbox_polls": 0,
    "inbox_messages": 0,
    "inbox_cancelled": 0,
    "inbox_misses": 0,
    "inbox_errors": 0,
    "fallback_marker_checks": 0,
}
_stream_cancel_inbox_task: Optional[asyncio.Task] = None


# ============ 并发控制 ============

# 全局信号量 - 限制总并发数
global_semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_REQUESTS)
background_task_semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_REQUESTS)
background_task_stats_lock = asyncio.Lock()
background_task_queued_count = 0
background_task_running_count = 0

# 每用户信号量字典 - 限制每用户并发数
user_semaphores: Dict[str, asyncio.Semaphore] = {}
user_semaphores_lock = asyncio.Lock()
_semaphore_last_used: Dict[str, float] = {}  # user_id -> last access timestamp

# 每会话信号量字典 - 限制同一会话内并发数
session_semaphores: Dict[Tuple[str, str], asyncio.Semaphore] = {}
session_semaphores_lock = asyncio.Lock()
_session_semaphore_last_used: Dict[Tuple[str, str], float] = {}  # (user_id, session_id) -> last access timestamp


async def get_user_semaphore(user_id: str) -> asyncio.Semaphore:
    """获取或创建用户的信号量"""
    async with user_semaphores_lock:
        _semaphore_last_used[user_id] = time.time()
        if user_id not in user_semaphores:
            user_semaphores[user_id] = asyncio.Semaphore(config.MAX_CONCURRENT_PER_USER)
        return user_semaphores[user_id]


async def get_session_semaphore(user_id: str, session_id: str) -> asyncio.Semaphore:
    """获取或创建会话的信号量。"""
    key = (user_id, session_id)
    async with session_semaphores_lock:
        _session_semaphore_last_used[key] = time.time()
        if key not in session_semaphores:
            session_semaphores[key] = asyncio.Semaphore(config.MAX_CONCURRENT_PER_SESSION)
        return session_semaphores[key]


async def _cleanup_idle_semaphores(max_idle_seconds: int = 3600):
    """清理超过 max_idle_seconds 未使用的用户/会话信号量，防止内存泄漏"""
    global user_semaphores, _semaphore_last_used, session_semaphores, _session_semaphore_last_used
    now = time.time()
    users_to_remove = []
    async with user_semaphores_lock:
        for user_id, last_used in list(_semaphore_last_used.items()):
            if now - last_used > max_idle_seconds:
                users_to_remove.append(user_id)
        for user_id in users_to_remove:
            user_semaphores.pop(user_id, None)
            _semaphore_last_used.pop(user_id, None)
    sessions_to_remove = []
    async with session_semaphores_lock:
        for key, last_used in list(_session_semaphore_last_used.items()):
            if now - last_used > max_idle_seconds:
                sessions_to_remove.append(key)
        for key in sessions_to_remove:
            session_semaphores.pop(key, None)
            _session_semaphore_last_used.pop(key, None)
    if users_to_remove or sessions_to_remove:
        logger.debug(
            f"🧹 清理了 {len(users_to_remove)} 个空闲用户信号量、"
            f"{len(sessions_to_remove)} 个空闲会话信号量"
        )


@asynccontextmanager
async def concurrency_limiter(
    user_id: str,
    session_id: str,
    *,
    timing: Optional[Dict[str, int]] = None,
    request_logger=None,
    trace_prefix: str = "",
    trace_id: str = "",
):
    """
    并发限制上下文管理器
    
    - 先获取全局信号量
    - 再获取用户信号量
    - 再获取本进程会话信号量
    - 若开启跨节点租约，再获取共享 NAS 会话租约（防路由抖动/双击导致双节点同时改同一会话）
    - 释放时逆序释放
    """
    timing = timing if isinstance(timing, dict) else {}
    wait_started_at = time.monotonic()
    if request_logger is not None:
        _log_flow_action(
            request_logger,
            trace_prefix,
            "concurrency_wait_start",
            phase_cn="等待全局并发名额",
            endpoint="chat",
        )
    # 获取全局信号量
    global_wait_started_at = time.monotonic()
    async with global_semaphore:
        timing["global_concurrency_wait_ms"] = int((time.monotonic() - global_wait_started_at) * 1000)
        # 获取用户信号量
        user_semaphore = await get_user_semaphore(user_id)
        user_wait_started_at = time.monotonic()
        async with user_semaphore:
            timing["user_concurrency_wait_ms"] = int((time.monotonic() - user_wait_started_at) * 1000)
            session_semaphore = await get_session_semaphore(user_id, session_id)
            session_wait_started_at = time.monotonic()
            async with session_semaphore:
                timing["session_concurrency_wait_ms"] = int((time.monotonic() - session_wait_started_at) * 1000)
                async with contextlib.AsyncExitStack() as lease_stack:
                    if getattr(config, "SESSION_CROSS_NODE_LEASE_ENABLED", True):
                        lease_handle = await lease_stack.enter_async_context(
                            get_session_lease_manager().hold(
                                user_id,
                                session_id,
                                trace_id=trace_id,
                            )
                        )
                        timing["session_lease_wait_ms"] = lease_handle.wait_ms
                    else:
                        timing["session_lease_wait_ms"] = 0
                    timing["concurrency_wait_ms"] = int((time.monotonic() - wait_started_at) * 1000)
                    if request_logger is not None:
                        threshold_ms = max(
                            0,
                            int(getattr(config, "CONCURRENCY_SLOW_WAIT_THRESHOLD_MS", 1000)),
                        )
                        fields = {
                            **timing,
                            "phase_cn": "已获取并发名额",
                            "endpoint": "chat",
                            "global_limit": config.MAX_CONCURRENT_REQUESTS,
                            "user_limit": config.MAX_CONCURRENT_PER_USER,
                            "session_limit": config.MAX_CONCURRENT_PER_SESSION,
                        }
                        if threshold_ms > 0 and timing["concurrency_wait_ms"] >= threshold_ms:
                            _log_flow_action(
                                request_logger,
                                trace_prefix,
                                "concurrency_wait_slow",
                                **fields,
                                threshold_ms=threshold_ms,
                            )
                        request_logger.info(
                            f"{trace_prefix}CONCURRENCY_ACQUIRED "
                            f"phase_cn=已获取并发名额 "
                            f"concurrency_wait_ms={timing['concurrency_wait_ms']} "
                            f"global_wait_ms={timing['global_concurrency_wait_ms']} "
                            f"user_wait_ms={timing['user_concurrency_wait_ms']} "
                            f"session_wait_ms={timing['session_concurrency_wait_ms']} "
                            f"lease_wait_ms={timing['session_lease_wait_ms']} "
                            f"global_limit={config.MAX_CONCURRENT_REQUESTS} "
                            f"user_limit={config.MAX_CONCURRENT_PER_USER} "
                            f"session_limit={config.MAX_CONCURRENT_PER_SESSION}"
                        )
                        _log_flow_action(
                            request_logger,
                            trace_prefix,
                            "concurrency_acquired",
                            **fields,
                        )
                    yield


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期"""
    install_global_exception_hooks(asyncio.get_running_loop())
    logger.info("🚀 ReAct Agent Server (异步高并发版) 启动中...")
    logger.info(f"   端口：{config.PORT}")
    logger.info(f"   用户空间：{config.USER_SPACE_BASE}")
    logger.info(f"   模型配置文件：{config.LLM_MODELS_FILE} 环境：{config.LLM_MODELS_ENV}")
    if not config.LLM_MODELS:
        logger.error(f"   未加载到模型配置，请检查 {config.LLM_MODELS_FILE}")
    elif config.MODEL not in config.LLM_MODELS:
        logger.error(f"   默认模型 {config.MODEL!r} 不在 LLM_MODELS 里")
    logger.info(f"   默认模型：{config.MODEL}")
    for name in config.LLM_MODELS:
        _, base_url = config.llm_endpoint(name)
        logger.info(
            f"   模型 {name}：base_url={base_url} "
            f"params={json.dumps(config.llm_model_request(name), ensure_ascii=False)}"
        )
    logger.info(f"   全局最大并发：{config.MAX_CONCURRENT_REQUESTS}")
    logger.info(f"   每用户最大并发：{config.MAX_CONCURRENT_PER_USER}")
    logger.info(f"   每会话最大并发：{config.MAX_CONCURRENT_PER_SESSION}")
    
    # 注册基础工具
    register_all_tools()
    logger.info("   ✅ 基础工具已注册")

    # Phoenix 可观测性追踪
    if config.PHOENIX_ENABLED:
        try:
            from phoenix.otel import register

            logger.info(f"🔭 注册 Phoenix 追踪（端点 http://localhost:{config.PHOENIX_PORT}）...")
            register(
                endpoint=f"http://localhost:{config.PHOENIX_PORT}/v1/traces",
                project_name="react-agent-server",
                auto_instrument=True,
            )
            logger.info(f"   ✅ Phoenix 追踪已就绪")
        except ImportError as e:
            logger.warning(f"   ⚠️ Phoenix 依赖未安装: {e}")
        except Exception as e:
            logger.warning(f"   ⚠️ Phoenix 注册失败: {e}")
    
    # 启动后台任务：定时清理会话缓存
    async def periodic_cleanup():
        """定时清理任务"""
        while True:
            try:
                await asyncio.sleep(300)  # 每 5 分钟清理一次

                # 刷新会话缓存
                session_manager = get_session_manager()
                session_manager.flush_all()
                session_manager.cleanup_idle_locks()

                # 清理空闲信号量
                await _cleanup_idle_semaphores()

                # 清理空闲 SkillManager，避免不同用户长期累积。
                removed_skill_managers = cleanup_idle_skill_managers()
                if removed_skill_managers:
                    logger.debug(f"🧹 清理了 {removed_skill_managers} 个空闲 SkillManager")

                # 文件型记忆没有常驻索引；过期日志在请求完成后按用户清理。

            except asyncio.CancelledError:
                logger.info("🧹 定时清理任务已取消")
                break
            except Exception as e:
                logger.error(f"🧹 定时清理任务异常：{e}")
    
    # 启动后台任务
    cleanup_task = create_monitored_task(
        periodic_cleanup(),
        name="periodic-cleanup",
        log=logger,
    )
    tool_watchdog_task = create_monitored_task(
        tool_watchdog_loop(
            interval_seconds=config.TOOL_WATCHDOG_INTERVAL_SECONDS,
            stuck_threshold_seconds=config.TOOL_STUCK_THRESHOLD_SECONDS,
        ),
        name="tool-watchdog",
        log=logger,
    )
    await noncritical_io_queue.start()
    logger.info(
        f"   ✅ 非关键 I/O 队列已启动：workers={config.NONCRITICAL_IO_WORKERS}, "
        f"max_keys={config.NONCRITICAL_IO_QUEUE_MAX_KEYS}"
    )

    # 后台预热 SileroVAD 与唤醒词 Opus 缓存，确保首次唤醒 0ms 响应
    async def _prewarm_voice_gateway():
        try:
            from voice_gateway.vad import get_shared_vad_model
            from voice_gateway.speech import BailianCosyVoiceTTS, get_cached_wakeup_opus

            if Path(config.VOICE_VAD_MODEL_PATH).is_file():
                await asyncio.to_thread(get_shared_vad_model, config.VOICE_VAD_MODEL_PATH)
            if config.DASHSCOPE_API_KEY:
                tts = BailianCosyVoiceTTS(sample_rate=config.VOICE_TTS_SAMPLE_RATE)
                frames = await get_cached_wakeup_opus(tts, config.VOICE_WAKEUP_GREETING)
                logger.info(f"   ✅ 语音网关预热完成：唤醒音频已缓存 ({len(frames)} 帧)")
        except Exception as exc:
            logger.warning(f"   ⚠️ 语音网关预热跳过: {exc}")

    asyncio.create_task(_prewarm_voice_gateway())
    
    yield
    
    # 关闭时清理
    logger.info("👋 正在清理资源...")
    for task in (cleanup_task, tool_watchdog_task):
        if task is None:
            continue
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    await noncritical_io_queue.stop(
        drain_timeout_seconds=config.NONCRITICAL_IO_DRAIN_TIMEOUT_SECONDS,
    )
    
    # 刷新所有会话
    session_manager = get_session_manager()
    session_manager.flush_all()
    shutdown_file_io_executor()
    
    logger.info("👋 Qi-Agent 关闭完成")


# ============ FastAPI 应用 ============

app = FastAPI(
    title="Qi-Agent",
    description="ESP32 语音硬件智能体服务（OpenAI 兼容接口）",
    version="0.2.0",
    lifespan=lifespan
)

# ============ CORS 中间件 ============
# 配置允许跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,  # 允许的源列表
    allow_credentials=True,              # 允许携带凭证（cookies、authorization headers）
    allow_methods=["*"],                 # 允许所有 HTTP 方法
    allow_headers=["*"],                # 允许所有请求头
)

app.include_router(openai_compat_router)
app.include_router(voice_gateway_router)


_EMPTY_PROFILE_VALUES = {
    "",
    "-",
    "未设置",
    "暂无",
    "无",
    "none",
    "null",
    "n/a",
}


def _parse_md_profile_fields(md_content: str) -> Dict[str, str]:
    """解析 `- **Field:** value` 形式的 profile 字段，忽略空占位值。"""
    import re

    fields: Dict[str, str] = {}
    for match in re.finditer(r'^[ \t]*-[ \t]*\*\*(.+?):\*\*[ \t]*(.*)$', md_content or "", re.MULTILINE):
        key = match.group(1).strip()
        value = match.group(2).strip()
        if value.strip().lower() in _EMPTY_PROFILE_VALUES:
            continue
        fields[key] = value
    return fields


def _profile_field(fields: Dict[str, str], *names: str) -> str:
    for name in names:
        value = fields.get(name, "")
        if value:
            return value
    return ""


_SOUL_TEMPLATE_BOILERPLATE_LINES = {
    "# SOUL.md - 你的 AI 助手人格",
    "_你不仅仅是一个聊天机器人，你正在成为某个人。_",
    "_这个人格定义可以在后续对话中与用户一起完善_",
}


def _render_soul_for_prompt(soul_md: str) -> str:
    """过滤默认 SOUL.md 模板中的纯引导注释行，100% 保留所有原则与用户自定义内容。"""
    if not soul_md:
        return ""
    cleaned_lines: List[str] = []
    for raw_line in str(soul_md).splitlines():
        stripped = raw_line.strip()
        if stripped in _SOUL_TEMPLATE_BOILERPLATE_LINES:
            continue
        cleaned_lines.append(raw_line)
    # 折叠连续空行并清理首尾孤立分隔线
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()
    collapsed = re.sub(r"(?:^---\s*\n+|\n+---\s*$)", "", collapsed).strip()
    return collapsed


def _render_user_profile_for_prompt(user_md: str) -> str:
    fields = _parse_md_profile_fields(user_md)
    lines = ["## 👤 用户资料"]

    name = _profile_field(fields, "Name")
    preferred = _profile_field(fields, "What to call them", "Preferred Name")
    pronouns = _profile_field(fields, "Pronouns")
    timezone = _profile_field(fields, "Timezone")
    notes = _profile_field(fields, "Notes")

    if name:
        lines.append(f"- 姓名: {name}")
    if preferred:
        lines.append(f"- 称呼: {preferred}")
    if pronouns:
        lines.append(f"- 代词: {pronouns}")
    if timezone:
        lines.append(f"- 时区: {timezone}")
    if notes:
        lines.append(f"- 备注: {notes}")
    if len(lines) == 1:
        lines.append("- 暂无已确认的用户姓名或称呼。")

    return "\n".join(lines) + "\n"


def _render_identity_profile_for_prompt(identity_md: str, assistant_name: str, has_custom_name: bool) -> str:
    fields = _parse_md_profile_fields(identity_md)
    lines = ["## 🪪 助手身份"]

    if has_custom_name:
        lines.append(f"- 名字: {assistant_name}")
    else:
        lines.append("- 名字: 未设置，临时称为“助手”。")

    role = _profile_field(fields, "Role")
    avatar = _profile_field(fields, "Avatar")

    if role:
        lines.append(f"- 类型: {role}")
    if avatar:
        lines.append(f"- 头像: {avatar}")

    return "\n".join(lines) + "\n"


def _format_user_context_block(
    system_prompt_config: Dict,
    *,
    user_id: str,
    nickname: str,
    assistant_name: str,
    tone: str,
    use_emoji: bool,
    response_length: str,
) -> str:
    emoji_yes_no = "是" if use_emoji else "否"
    user_context = str(system_prompt_config.get("user_context") or "").strip()
    if user_context:
        return user_context.format(
            user_id=user_id,
            nickname=nickname,
            assistant_name=assistant_name,
            tone=tone,
            use_emoji=emoji_yes_no,
            response_length=response_length,
        )

    emoji_text = "适度使用" if use_emoji else "不使用"
    behavior = str(system_prompt_config.get("behavior_guidelines") or "")
    behavior = behavior.replace("{nickname}", nickname)
    behavior = behavior.replace("{tone}", tone)
    behavior = behavior.replace("{use_emoji}", emoji_text)
    behavior = behavior.replace("{response_length}", response_length)

    preferences = str(system_prompt_config.get("user_preferences") or "")
    preferences = preferences.replace("{user_id}", user_id)
    preferences = preferences.replace("{nickname}", nickname)
    preferences = preferences.replace("{assistant_name}", assistant_name)
    preferences = preferences.replace("{tone}", tone)
    preferences = preferences.replace("{use_emoji}", emoji_yes_no)
    preferences = preferences.replace("{response_length}", response_length)
    return f"{behavior}{preferences}"


def _render_brand_identity_for_prompt(system_prompt_config: Dict) -> str:
    template = str(system_prompt_config.get("brand_identity") or "").strip()
    if not template:
        return ""

    values = {
        "company_name": str(system_prompt_config.get("brand_identity_company_name") or "").strip(),
        "company_background": str(system_prompt_config.get("brand_identity_company_background") or "").strip(),
        "company_mission": str(system_prompt_config.get("brand_identity_company_mission") or "").strip(),
        "company_value_proposition": str(system_prompt_config.get("brand_identity_company_value_proposition") or "").strip(),
        "agent_runtime": str(system_prompt_config.get("brand_identity_agent_runtime") or "").strip(),
        "brand_behavior_rule": str(system_prompt_config.get("brand_identity_behavior_rule") or "").strip(),
    }
    return template.format(**values)


def build_system_prompt(
    user_id: str,
    soul_md: str = "",
    user_md: str = "",
    identity_md: str = "",
    memory_md: str = "",
    skill_manager=None,
    user_permissions: Dict = None,
    active_skill_context: Dict = None,
    current_datetime: Optional[datetime] = None,
    include_current_time: bool = True,
) -> str:
    """
    根据用户配置构建 system prompt（OpenClaw 风格完整版）

    Args:
        user_id: 用户 ID
        soul_md: 人格定义内容
        user_md: 用户信息内容
        identity_md: AI 身份内容
        memory_md: 兼容旧参数；长期记忆内容不注入 system prompt，通过 memory_search 按需召回
        skill_manager: 技能管理器实例
        user_permissions: 用户权限字典（用于判断是否有 SKILL_USE 权限）
        active_skill_context: 兼容旧参数；基础 prompt 不再注入跨轮 active skill。
    """
    # 加载 prompts 配置
    prompts = config.get_prompts()
    system_prompt_config = prompts.get("system_prompt", {})

    # 从 md 文件解析所有身份和偏好信息（md 文件是唯一数据源，不再需要 config.yaml）
    user_profile = _parse_md_profile_fields(user_md)
    identity_profile = _parse_md_profile_fields(identity_md)

    nickname = _profile_field(user_profile, "What to call them", "Preferred Name", "Name")
    assistant_name = _profile_field(identity_profile, "Name") or None

    # 风格从 identity.md 读取
    vibe = _profile_field(identity_profile, "Vibe", "Tone")
    tone_map = {"专业": "专业", "幽默": "幽默", "简洁": "简洁"}
    tone = tone_map.get(vibe, "温暖")
    emoji_raw = _profile_field(identity_profile, "Emoji")
    use_emoji = emoji_raw.lower() not in ("否", "不", "no", "false", "")
    response_length = _profile_field(identity_profile, "Response Length") or "medium"
    notes = _profile_field(user_profile, "Notes")

    # 判断是否需要询问名字
    need_ask_assistant_name = assistant_name is None or assistant_name == ""
    need_ask_user_nickname = not nickname

    if need_ask_assistant_name:
        assistant_name = "助手"  # 临时默认值
    if need_ask_user_nickname:
        nickname = "用户"  # 临时默认值

    # 构建 name_instruction 和 name_intro
    if need_ask_assistant_name and need_ask_user_nickname:
        # 两个都没配置，同时问
        name_instruction = system_prompt_config.get("first_interaction_template", "")
        name_intro = "你是一个 AI 助手"
    elif need_ask_assistant_name:
        # 只缺助手名字
        name_instruction = system_prompt_config.get("name_instruction_template", "")
        name_intro = "你是一个 AI 助手"
    elif need_ask_user_nickname:
        # 只缺用户称呼
        name_instruction = system_prompt_config.get("ask_nickname_template", "")
        name_intro = f"你叫{assistant_name}"
    else:
        name_instruction = ""
        name_intro = f"你叫{assistant_name}"

    # 从配置构建 system prompt（按段收集后统一 \n\n 拼接，避免 Markdown 标题粘连）
    sections: List[str] = []

    def _add_section(text: Optional[str]) -> None:
        cleaned = str(text or "").strip()
        if cleaned:
            sections.append(cleaned)

    # 语音桌面助手精简 Prompt 分支（VOICE_ASSISTANT_MODE=true 时走轻量口语化模板，避免业务品牌与冗长规则）
    if getattr(config, "VOICE_ASSISTANT_MODE", False):
        voice_cfg = prompts.get("voice_system_prompt", {})
        if isinstance(voice_cfg, dict) and voice_cfg:
            voice_sections: List[str] = []

            def _add_voice(text: Optional[str]) -> None:
                cleaned = str(text or "").strip()
                if cleaned:
                    voice_sections.append(cleaned)

            default_voice_name = str(getattr(config, "VOICE_ASSISTANT_NAME", "小柒") or "小柒").strip()
            voice_name_intro = f"你叫{default_voice_name}" if need_ask_assistant_name else name_intro
            role_tpl = str(voice_cfg.get("role_definition") or "")
            _add_voice(role_tpl.format(
                name_intro=voice_name_intro,
                tone=tone,
                nickname=nickname,
            ))
            _add_voice(voice_cfg.get("voice_rules", ""))
            if getattr(config, "MEMORY_TOOLS_ENABLED", True):
                _add_voice(voice_cfg.get("memory_hint", ""))
            cleaned_soul_md = _render_soul_for_prompt(soul_md)
            if cleaned_soul_md:
                _add_voice(f"## 性格与背景\n{cleaned_soul_md}")
            if user_md.strip():
                _add_voice(_render_user_profile_for_prompt(user_md))
            if identity_md.strip():
                _add_voice(_render_identity_profile_for_prompt(identity_md, assistant_name, not need_ask_assistant_name))
            _add_voice(voice_cfg.get("closing_reminder", ""))
            return "\n\n".join(voice_sections) + ("\n" if voice_sections else "")

    # 1. 角色定义
    role_def = system_prompt_config.get("role_definition", "")
    _add_section(role_def.format(
        name_intro=name_intro,
        tone=tone,
        nickname=nickname,
        name_instruction=name_instruction,
    ))

    # 2. 证据约束（核心事实与反编造边界优先置于前部）
    evidence_policy = system_prompt_config.get("evidence_policy", "")
    if str(evidence_policy).strip():
        _add_section(evidence_policy)
    else:
        _add_section(system_prompt_config.get("core_capabilities", ""))

    # 3. 静态时间与相对日期工具规范（动态时间快照统一通过末尾 <runtime_context> 传递，
    # 保证 System Prompt 跨轮字节级不变以最大化 Prefix/KV Cache 命中率）。
    _add_section(_STATIC_TIME_TOOL_GUIDANCE)

    # 4. 全局品牌/身份设定
    _add_section(_render_brand_identity_for_prompt(system_prompt_config))

    # 5. 用户工作空间信息（注入实际路径；仅在具备写入权限时提示默认落盘目录）
    user_dir = str(get_user_space().get_user_path(user_id))
    workspace_info = system_prompt_config.get("workspace_info", "").replace("{user_dir}", user_dir)
    if workspace_info and not (user_permissions and user_permissions.get(Permission.FILE_WRITE, False)):
        workspace_info = "\n".join(
            line for line in workspace_info.splitlines()
            if not line.strip().startswith("Skill 产物默认写入：")
        )
    _add_section(workspace_info)

    # 6. 工作流程
    _add_section(system_prompt_config.get("workflow", ""))

    # 7. 工具使用规范（注入用户权限）
    tool_usage = system_prompt_config.get("tool_usage", "")
    tool_usage = tool_usage.replace('{user_permissions}', _build_permissions_text(user_permissions))
    _add_section(tool_usage)

    # 8. 用户与风格
    _add_section(_format_user_context_block(
        system_prompt_config,
        user_id=user_id,
        nickname=nickname,
        assistant_name=assistant_name,
        tone=tone,
        use_emoji=use_emoji,
        response_length=response_length,
    ))

    # 9. 记忆工具规则。只保留操作规则，不注入 MEMORY.md / daily logs 等具体记忆内容。
    if getattr(config, "MEMORY_TOOLS_ENABLED", True):
        _add_section(system_prompt_config.get("memory_system", ""))

    # 10. 用户备注（仅在 user_md 为空、下方用户资料未覆盖时兜底输出，避免与 - 备注 重复）
    if notes and not user_md.strip():
        _add_section(f"## 额外备注\n{notes}")

    # 12. Few-Shot 示例
    _add_section(system_prompt_config.get("few_shot_examples", ""))

    # 13. 人格定义（如果有 soul.md，仅滤除默认模板引导注释，完整保留用户自定义内容）
    cleaned_soul_md = _render_soul_for_prompt(soul_md)
    if cleaned_soul_md:
        personality = system_prompt_config.get("personality_template", "")
        _add_section(personality.format(soul_md=cleaned_soul_md))

    # 13.5 用户信息（如果有 user.md）
    if user_md.strip():
        _add_section(f"---\n\n{_render_user_profile_for_prompt(user_md)}")

    # 13.6 AI 身份（如果有 identity.md）
    if identity_md.strip():
        _add_section(
            f"---\n\n"
            f"{_render_identity_profile_for_prompt(identity_md, assistant_name, not need_ask_assistant_name)}"
        )

    # 14. 长期记忆内容不注入 system prompt。需要时由模型调用 memory_search 按需召回。

    # 15. 技能元数据（Level 1 - 仅 name + description）
    # skill_manager 由调用方在 create_agent 中传入，确保 discover 后再调用 build_system_prompt
    # 只有拥有 SKILL_USE 权限的用户才能看到和使用技能
    try:
        has_skill_permission = user_permissions and user_permissions.get(Permission.SKILL_USE, False)

        if has_skill_permission:
            # 如果没有传入 skill_manager，获取（但不在此处 discover，discover 应在调用方 create_agent 中完成）
            if skill_manager is None:
                _skills_path = str(get_user_space().get_skills_path(user_id))
                skill_manager = get_skill_manager(user_id, _skills_path)
                # 注意：不在此处调用 discover_skills，build_system_prompt 是同步函数
                # discover 应由调用方（create_agent）在调用本函数前完成
                # 安全策略：如果 skill_manager 未传入且 skills 为空，记录警告（让下方 else 分支统一处理）
                if not skill_manager.skills:
                    logger.warning(f"[build_system_prompt] skill_manager 未预发现 skills: user={user_id}")
                    # 继续执行，让下方的 else 分支统一处理无 skills 的情况，避免重复追加

            # 获取已发现的技能（skill_manager 可能为 None）
            skills = skill_manager.get_all_skills() if skill_manager else []

            # 添加技能元数据到 system prompt
            if skills:
                _add_section(_format_available_skills_prompt(skills))

                # 从配置读取 skill 规则（合并后的单一 key）
                skill_rules = prompts.get("skill_rules", "").strip()
                if skill_rules:
                    _add_section(skill_rules)

            else:
                # 用户没有任何 Skills，必须明确说明禁止编造
                _add_section(_format_no_skills_prompt("none"))
        else:
            # 用户没有 SKILL_USE 权限，不显示技能列表
            _add_section(_format_no_skills_prompt("permission"))
    except Exception as e:
        logger.warning(f"⚠️ 加载技能元数据失败：{e}")
        _add_section(_format_no_skills_prompt("error"))

    # 16. 结尾提醒（真正置于末尾发挥收尾提醒效果）
    _add_section(system_prompt_config.get("closing_reminder", ""))

    return "\n\n".join(sections) + ("\n" if sections else "")


_system_prompt_cache: Dict[str, tuple] = {}  # key -> (timestamp, prompt_text)
_system_prompt_cache_lock = asyncio.Lock()


def _build_system_prompt_cache_key(
    user_id: str,
    soul_md: str,
    user_md: str,
    identity_md: str,
    memory_md: str,
    user_permissions: Dict,
    skills: List = None,
    skills_signature: str = "",
    active_skill_context: Dict = None,
    requested_role: str = "",
    effective_skill_scope: str = "",
    effective_skills_path: str = "",
) -> str:
    perm_key = str(sorted(user_permissions.items())) if user_permissions else ""
    skills_key = json.dumps(
        [
            {
                "name": getattr(skill, "name", ""),
                "description": getattr(skill, "description", ""),
                "location": getattr(skill, "location", ""),
            }
            for skill in (skills or [])
        ],
        ensure_ascii=False,
        sort_keys=True,
    )
    raw = "|".join([
        user_id,
        soul_md or "",
        user_md or "",
        identity_md or "",
        memory_md or "",
        perm_key,
        skills_key,
        skills_signature or "",
        f"requested_role={requested_role or ''}",
        f"effective_skill_scope={effective_skill_scope or ''}",
        f"effective_skills_path={effective_skills_path or ''}",
        f"memory_tools_enabled={getattr(config, 'MEMORY_TOOLS_ENABLED', True)}",
        f"voice_assistant_mode={getattr(config, 'VOICE_ASSISTANT_MODE', False)}",
    ])
    return hashlib.md5(raw.encode()).hexdigest()


async def _get_or_build_system_prompt_cached(cache_key: str, builder, return_cache_hit: bool = False):
    now_ts = time.time()
    async with _system_prompt_cache_lock:
        cached = _system_prompt_cache.get(cache_key)
        if cached and (now_ts - cached[0]) < 30:
            return (cached[1], True) if return_cache_hit else cached[1]

        system_prompt = builder()
        if inspect.isawaitable(system_prompt):
            system_prompt = await system_prompt
        _system_prompt_cache[cache_key] = (now_ts, system_prompt)

        expired = [
            key
            for key, value in list(_system_prompt_cache.items())
            if now_ts - value[0] > 60
        ]
        for key in expired:
            _system_prompt_cache.pop(key, None)
        return (system_prompt, False) if return_cache_hit else system_prompt


def _load_agent_user_state_sync(user_id: str) -> Dict[str, str]:
    """Load the user profile and perform the one-time memory setup in order."""
    user_space = get_user_space()
    get_initializer().initialize_user_space(user_id)
    user_files = user_space.get_user_files(user_id)

    file_memory = get_file_memory_manager()
    file_memory.ensure_memory_file(user_id)
    file_memory.migrate_structured_memory_once(user_id)
    return user_files


async def create_agent(
    user_id: str,
    skills_path: str,
    session_metadata: Dict = None,
    route_result: Dict = None,
    model: str = None,
) -> AgentLoop:
    """
    创建用户的 Agent 实例（每个请求独立实例，支持并发）
    """
    # 创建用户空间、读取资料和兼容记忆迁移在线程池中按原顺序执行。
    user_files = await run_file_io(
        _load_agent_user_state_sync,
        user_id,
        operation="agent_user_state",
    )
    soul_md = user_files.get("soul.md", "")
    user_md = user_files.get("user.md", "")
    identity_md = user_files.get("identity.md", "")
    # 长期记忆不再全文注入 system prompt，避免 prompt 膨胀；通过 memory_search 按需召回。
    memory_md = ""

    # 从 identity.md 解析 assistant_name；Name 为空时只作为临时“助手”，不要读取 Role 或旧版类型字段。
    assistant_name = _profile_field(_parse_md_profile_fields(identity_md), "Name") or "助手"

    # 预先初始化 SkillManager 并发现 skills（必须在 build_system_prompt 之前完成）
    skill_manager = None
    has_skills_dir = bool(skills_path and os.path.isdir(skills_path))
    if has_skills_dir:
        try:
            skill_manager = get_skill_manager(
                user_id,
                skills_path,
                use_legacy_global=False,
            )
        except TypeError:
            # Compatibility with test/embedding adapters that still expose
            # the historical two-argument factory.
            skill_manager = get_skill_manager(user_id, skills_path)
        # 使用 force=False，让 discover_skills 自己检测路径是否变化
        logger.info(f"[DEBUG create_agent] user={user_id}, skills_path={skills_path}, exists={os.path.exists(skills_path)}")
        await skill_manager.discover_skills(skills_path, force=False)
        logger.info(f"✅ 已加载 {len(skill_manager.get_all_skills())} 个 skills (三级延迟加载)")
    else:
        logger.warning(
            f"[DEBUG create_agent] 生效 Skills 目录不存在: "
            f"path={skills_path}"
        )

    prompts = config.get_prompts()

    # ========== 权限系统初始化 ==========
    permission_service = get_permission_service()
    path_validator = PathValidator(config.USER_SPACE_BASE)
    user_permissions = permission_service.get_permissions(user_id)
    user_limits = get_limits()

    logger.info(f"🔐 用户权限: user={user_id}, perms={user_permissions}")
    logger.info(f"⚙️  执行限制: user={user_id}, limits={user_limits}")

    # 统一构建当前请求的 Skill 运行态：可用列表、路由/续跑准备结果、
    # request context 绑定、后续 guard/schema/prompt 都从这里取值。
    skill_runtime = await _build_skill_runtime_context(
        skill_manager=skill_manager,
        user_permissions=user_permissions,
        route_result=route_result,
    )

    # ========== 注册工具 ==========
    # 每个 agent 使用独立 registry，避免多用户并发时共享全局注册表产生竞争
    registry = create_agent_registry()
    registry.unregister("exec_command")
    if getattr(config, "MEMORY_TOOLS_ENABLED", True):
        register_memory_tools(registry, user_id)
    has_selected_skill_context = _is_skill_flow_active(skill_runtime)
    if not getattr(config, "VOICE_ASSISTANT_MODE", False):
        register_restricted_file_tools(registry, path_validator, permission_service, user_id)
    _ctx_for_tools = current_request_context.get()
    _session_id_for_tools = (
        str(getattr(_ctx_for_tools, "session_id", "") or "").strip()
        if _ctx_for_tools is not None
        else ""
    )
    if _session_id_for_tools and has_session_tool_outputs(user_id, _session_id_for_tools):
        register_tool_output_tools(registry, user_id, _session_id_for_tools)

    skill_execution_guard = SkillExecutionGuard()
    available_skill_count = len(skill_manager.get_all_skills()) if skill_manager else 0
    has_skill_capability = bool(available_skill_count and user_permissions.get(Permission.SKILL_USE, False))
    if has_skill_capability:
        register_skill_view_tools(
            registry,
            skill_manager=skill_manager,
            permission_service=permission_service,
            user_id=user_id,
        )
        register_switch_skill_tool(
            registry,
            available_skill_names=[
                str(getattr(skill, "name", "") or "").strip()
                for skill in skill_runtime.available_skills
            ],
            current_skill_name=(
                skill_runtime.selected_skill_name
                or skill_runtime.requested_skill_name
            ),
        )
    else:
        logger.info(
            f"[create_agent] ⏭️ 跳过 Skill 基础工具注册: "
            f"user={user_id}, skills={available_skill_count}, "
            f"skill_use_permission={bool(user_permissions.get(Permission.SKILL_USE, False))}"
        )

    skill_runtime_baseline_tool_names = set(registry.tools)

    enabled_skill_schema_tools = []
    if has_selected_skill_context:
        enabled_skill_schema_tools = _register_enabled_skill_runtime_tools(
            registry=registry,
            runtime=skill_runtime,
            user_permissions=user_permissions,
            permission_service=permission_service,
            user_id=user_id,
            skill_execution_guard=skill_execution_guard,
        )
        request_context = current_request_context.get()
        _register_selected_skill_card_tool(
            registry=registry,
            runtime=skill_runtime,
            card_id=getattr(request_context, "trace_id", "") if request_context else "",
        )
    else:
        logger.info(f"[create_agent] 🔒 非 selected Skill 上下文：跳过命令/专用 schema 工具注册 user={user_id}")

    raw_skill_tools_enabled = bool(
        has_skill_capability
        and has_selected_skill_context
        and not skill_runtime.execution_error
        and skill_runtime.execution_mode in {"legacy", "schema_and_raw", "raw_only"}
    )
    if raw_skill_tools_enabled:
        # CMD_EXEC 仅允许白名单命令；CMD_EXEC_ADMIN 可绕过白名单。
        allow_all_commands = user_permissions.get(Permission.CMD_EXEC_ADMIN, False)
        register_restricted_cmd_tools(registry, permission_service, user_id, allow_all_commands)
        register_skill_exec_tool(
            registry,
            permission_service,
            user_id,
            skill_guard=skill_execution_guard,
            include_file_helpers=True,
        )

    skill_runtime.owned_tool_names = [
        name for name in registry.tools
        if name not in skill_runtime_baseline_tool_names
    ]
    skill_runtime.execution_guard = skill_execution_guard

    if has_skill_capability:
        logger.info(
            f"[create_agent] ✅ 注册 Skill 运行时工具: "
            f"user={user_id}, skills={available_skill_count}, "
            f"skill_execution_mode={skill_runtime.execution_mode}, "
            f"registered_schema_tools={enabled_skill_schema_tools}, "
            f"registered_skill_view={bool(registry.get('skill_view'))}, "
            f"registered_switch_skill={bool(registry.get('switch_skill'))}, "
            f"registered_skill_exec_command={bool(registry.get('skill_exec_command'))}, "
            f"registered_exec_command={bool(registry.get('exec_command'))}, "
            f"has_selected_skill_context={has_selected_skill_context}, "
            f"selection_error={skill_runtime.selection_error or ''}, "
            f"execution_error={skill_runtime.execution_error or ''}"
        )

    # 构建个性化 system prompt（带缓存）
    logger.info(f"[create_agent] 🔍 skill_manager has {len(skill_manager.get_all_skills()) if skill_manager else 0} skills before build_system_prompt")

    cache_key = _build_system_prompt_cache_key(
        user_id,
        soul_md,
        user_md,
        identity_md,
        memory_md,
        user_permissions,
        skill_runtime.available_skills,
        getattr(skill_manager, "_skills_signature", "") if skill_manager else "",
        requested_role=skill_runtime.requested_role,
        effective_skill_scope=skill_runtime.effective_skill_scope,
        effective_skills_path=skill_runtime.effective_skills_path or skills_path,
    )
    system_prompt, was_cached = await _get_or_build_system_prompt_cached(
        cache_key,
        lambda: build_system_prompt(
            user_id,
            soul_md,
            user_md,
            identity_md,
            memory_md,
            skill_manager,
            user_permissions,
            include_current_time=False,
        ),
        return_cache_hit=True,
    )
    if was_cached:
        logger.info(f"[create_agent] ⚡ System prompt 缓存命中: user={user_id}")

    if config.GROUNDING_POLICY != "off":
        grounding_rules = prompts.get("system_prompt", {}).get("grounding_rules", "").strip()
        if grounding_rules:
            system_prompt += f"\n{grounding_rules}\n"

    if registry.get("parse_document"):
        document_handling = prompts.get("system_prompt", {}).get("document_handling", "").strip()
        if document_handling:
            system_prompt += f"\n{document_handling}\n"

    base_system_prompt = system_prompt
    system_prompt = _compose_agent_system_prompt(
        base_system_prompt,
        skill_runtime,
        registry,
        task_text=str((route_result or {}).get("task_text") or ""),
        route_result=route_result,
        active_task=(session_metadata or {}).get("active_task") if isinstance(session_metadata, dict) else None,
    )
    skill_runtime.runtime_prompt = system_prompt[len(base_system_prompt):]

    # 检查 system prompt 是否包含 skill 信息
    if "Available Skills" in system_prompt:
        logger.info(f"[create_agent] ✅ System prompt 包含 Available Skills")
    else:
        logger.warning(f"[create_agent] ❌ System prompt 不包含 Available Skills!")

    logger.info(f"📝 System Prompt: 用户={user_id}")

    # 创建 AgentLoop 实例（每次请求都是新实例）
    agent = AgentLoop(
        name=assistant_name,
        system_prompt=system_prompt,
        max_iterations=user_limits.get("max_iterations", 10),
        max_tool_calls=user_limits.get("max_tool_calls", 30),
        verbose=True,
        user_id=user_id,
        registry=registry,  # 传入 per-agent 独立 registry，避免全局竞争
        skill_execution_guard=skill_execution_guard,
        model=model,
    )
    register_plan_tool(registry, on_plan_updated=agent.update_active_plan)
    agent.base_system_prompt = base_system_prompt
    agent.skill_schema_tool_names.update(enabled_skill_schema_tools)
    agent.skill_runtime_context = skill_runtime
    agent.card_collector = skill_runtime.card_collector
    agent.allow_no_tool_response = bool(skill_runtime.allow_no_tool_response)
    if isinstance(session_metadata, dict) and isinstance(session_metadata.get("active_task"), dict):
        agent.active_task_context = session_metadata.get("active_task") or {}
    agent.route_result = route_result if isinstance(route_result, dict) else {}

    agent.skill_manager = skill_manager

    if skill_runtime.has_selected_skill:
        agent._last_skill_name = skill_runtime.selected_skill_name
        agent._last_skill_dir = skill_runtime.selected_skill_dir
        logger.info(
            f"[create_agent] 🎯 selected skill 已注入 agent: "
            f"user={user_id}, skill={skill_runtime.selected_skill_name}"
        )

    # 保存权限信息到 agent（用于 execute_tool 校验）
    agent.permission_service = permission_service
    agent.path_validator = path_validator
    agent.user_permissions = user_permissions

    # 按配置加载固定专家 Subagent 目录包；目录为空或不存在时不注册工具、不修改 Prompt（零开销）。
    if getattr(config, "SUBAGENTS_ENABLED", True) and str(getattr(config, "SUBAGENTS_DIR", "") or "").strip():
        subagent_specs = get_subagent_loader().load(config.SUBAGENTS_DIR)
        if subagent_specs and register_subagent_tool(registry, subagent_specs, parent_agent=agent):
            subagent_prompt = format_subagents_prompt(subagent_specs)
            if subagent_prompt:
                agent.system_prompt = f"{agent.system_prompt}\n\n{subagent_prompt}"
                agent.base_system_prompt = f"{agent.base_system_prompt}\n\n{subagent_prompt}"

    request_context = current_request_context.get()
    skill_runtime_binder = SkillRuntimeBinder(
        skill_manager=skill_manager,
        user_permissions=user_permissions,
        permission_service=permission_service,
        user_id=user_id,
        card_id=getattr(request_context, "trace_id", "") if request_context else "",
    )
    agent.skill_runtime_binder = skill_runtime_binder
    agent.skill_switch_handler = lambda skill_name, reason="": skill_runtime_binder.switch(
        agent,
        skill_name,
        reason=reason,
    )

    return agent


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


# ============ OpenAI 兼容层执行桥接 ============

async def _run_openai_compat_turn(
    *,
    user_id: str,
    session_id: str,
    user_text: str,
    model: str,
    external_tools: Optional[List[Dict[str, Any]]] = None,
    trailing_tool_exchange: Optional[List[Dict[str, Any]]] = None,
    extra_system: str = "",
    mcp_bridge=None,
    client_ip: str = "",
    voice_session=None,
    is_disconnected=None,
):
    """桥接 /v1/chat/completions 到 AgentLoop，复用会话记忆、内部工具与并发控制。"""
    trace_id = _build_trace_id(user_id, session_id)
    req_logger = get_logger(f"openai_compat:{session_id}")
    req_token = current_request_context.set(
        RequestContext(
            user_id=user_id,
            session_id=session_id,
            trace_id=trace_id,
            request_id=trace_id,
            mode="auto",
        )
    )
    try:
        async with concurrency_limiter(
            user_id,
            session_id,
            timing={},
            request_logger=req_logger,
            trace_prefix=f"[trace={trace_id} user={user_id} session={session_id}] ",
            trace_id=trace_id,
        ):
            session_manager = get_session_manager()

            def _load_session_and_history():
                sess = session_manager.get_session(user_id, session_id)
                if sess is None:
                    sess = session_manager.create_session(user_id, session_id)
                # 语音桌面场景缩窄滑窗至最近 10 条，避免几天前的旧新闻/旧天气污染当前轮次诱导模型抄历史
                hist_limit = (
                    min(int(config.MAX_HISTORY), 10)
                    if getattr(config, "VOICE_ASSISTANT_MODE", False)
                    else config.MAX_HISTORY
                )
                hist = session_manager.get_messages_from_session(sess, limit=hist_limit)
                return sess, hist

            session, history_messages = await run_file_io(
                _load_session_and_history,
                operation="openai_compat_load_session",
            )
            route_result = {"route_type": "pass_through", "should_intercept": False}
            agent = await create_agent(
                user_id=user_id,
                skills_path="",
                session_metadata=getattr(session, "metadata", None) or {},
                route_result=route_result,
                model=model,
            )

            # 注入当前时间快照，并保留动态角色设定或外部网关传入的补充系统提示
            runtime_hint = render_runtime_context(None)
            if runtime_hint:
                agent.system_prompt = f"{agent.system_prompt}\n\n{runtime_hint}"
            if getattr(config, "VOICE_ASSISTANT_MODE", False):
                agent.system_prompt = (
                    f"{agent.system_prompt}\n\n"
                    "## 实时性红线\n"
                    "历史对话可能来自过去的日期，凡涉及今日热搜、新闻、天气、农历、时间或播放音乐，"
                    "严禁复述或抄袭历史对话中的旧答案，必须依据本轮实时工具结果或本轮实时资料作答。"
                )
            if extra_system:
                if voice_session is not None:
                    agent.system_prompt = f"{agent.system_prompt}\n\n## 当前切换角色设定\n{extra_system}"
                elif not getattr(config, "VOICE_ASSISTANT_MODE", False):
                    agent.system_prompt = f"{agent.system_prompt}\n\n## 调用方补充指令\n{extra_system}"

            agent.messages = list(history_messages or [])

            pending_external_calls: List[Dict[str, Any]] = []
            _register_external_tools(agent.registry, external_tools, pending_external_calls)
            registered_mcp_tools: List[str] = []
            if mcp_bridge is not None:
                registered_mcp_tools = mcp_bridge.register_into(agent.registry)
            registered_voice_tools: List[str] = []
            if getattr(config, "VOICE_ASSISTANT_MODE", False) or voice_session is not None:
                registered_voice_tools = register_voice_assistant_tools(
                    agent.registry,
                    client_ip=client_ip,
                    voice_session=voice_session,
                )

            is_tool_followup = bool(trailing_tool_exchange)
            if is_tool_followup:
                if user_text and not any(
                    m.get("role") == "user" and m.get("content") == user_text
                    for m in agent.messages[-4:]
                ):
                    agent.messages.append({"role": "user", "content": user_text})
                agent.messages.extend(trailing_tool_exchange)
                gen = agent.chat_stream_events(
                    "",
                    mode="auto",
                    force_no_tools=False,
                    emit_status=False,
                    _append_user_message=False,
                )
            else:
                has_device_tools = bool(
                    external_tools or registered_mcp_tools or registered_voice_tools
                )
                force_no_tools = (not has_device_tools) and _looks_auto_direct_stream(
                    user_text,
                    user_text,
                    route_result,
                )
                gen = agent.chat_stream_events(
                    user_text,
                    mode="auto",
                    force_no_tools=force_no_tools,
                    emit_status=False,
                )

            final_response = ""
            completed_normally = False
            try:
                async for event in gen:
                    if is_disconnected is not None and await is_disconnected():
                        return
                    if pending_external_calls:
                        yield {
                            "type": "external_tool_calls",
                            "tool_calls": list(pending_external_calls),
                        }
                        return
                    etype = event.get("type")
                    if etype == "content":
                        chunk = str(event.get("chunk") or "")
                        if chunk:
                            final_response += chunk
                            yield {"type": "content", "chunk": chunk}
                    elif etype == "done":
                        completed_normally = True
                        if not final_response and event.get("response"):
                            final_response = str(event.get("response"))
                        yield {
                            "type": "done",
                            "response": final_response,
                            "usage_info": event.get("usage_info"),
                        }
                    elif etype == "error":
                        yield {"type": "error", "error": str(event.get("error") or "Agent error")}
                        return
            finally:
                with contextlib.suppress(Exception):
                    await gen.aclose()

            if completed_normally and final_response.strip():
                def _persist_turn():
                    if user_text and not is_tool_followup:
                        session_manager.add_message(user_id, session_id, "user", user_text)
                    session_manager.add_message(user_id, session_id, "assistant", final_response)

                with contextlib.suppress(Exception):
                    await run_file_io(_persist_turn, operation="openai_compat_save_session")
    finally:
        current_request_context.reset(req_token)


set_agent_turn_runner(_run_openai_compat_turn)
set_voice_agent_runner(_run_openai_compat_turn)


# ============ 入口 ============

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=False
    )
