"""固定专家 Subagent 委派工具（delegate_subagent）。

核心安全与隔离不变量：
1. 只能委派 SubagentLoader 注册表中已校验的固定角色（拒绝运行时动态造角色或路径穿越）；
2. 子 Agent 工具集 = 主用户已授权工具 ∩ 专家白名单 ∩ (read_only 护栏)，绝不越权提升；
3. 强制剥离 delegate_subagent / emit_card / update_plan，杜绝递归嵌套与主流程状态篡改；
4. 独立上下文窗口、独立步数/工具次数预算与硬超时（asyncio.wait_for），只向主 Loop 返回精简结构化摘要。
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable, Dict, Optional

from core.agent_loop import AgentLoop
from core.logging_config import get_logger
from core.subagent_loader import (
    FORBIDDEN_SUBAGENT_TOOLS,
    WRITE_OR_EXEC_TOOLS,
    SubagentSpec,
)
from tools.base import ToolRegistry

logger = get_logger("subagent_tools")

DELEGATE_SUBAGENT_TOOL_NAME = "delegate_subagent"

_TOOL_PERMISSION_MAP = {
    "read_file": "file:read",
    "list_directory": "file:list",
    "write_file": "file:write",
    "delete_file": "file:delete",
    "exec_command": "cmd:exec",
    "skill_exec_command": "cmd:exec",
    "skill_view": "skill:use",
    "skills_list": "skill:use",
}


def build_subagent_registry(
    spec: SubagentSpec,
    parent_registry: Optional[ToolRegistry],
    *,
    parent_permissions: Optional[Dict[str, bool]] = None,
) -> ToolRegistry:
    """按 交集原则（主用户权限 ∩ 专家白名单 ∩ 只读护栏）构建隔离工具注册表。"""
    sub_registry = ToolRegistry()
    if parent_registry is None:
        return sub_registry

    perms = parent_permissions if isinstance(parent_permissions, dict) else None
    for tool_name in spec.allowed_tools:
        if tool_name in FORBIDDEN_SUBAGENT_TOOLS:
            continue
        if spec.read_only and tool_name in WRITE_OR_EXEC_TOOLS:
            continue
        tool = parent_registry.get(tool_name)
        if tool is None:
            continue
        required_perm = _TOOL_PERMISSION_MAP.get(tool_name)
        if required_perm and perms is not None and not bool(perms.get(required_perm, False)):
            continue
        sub_registry.register(
            name=tool.name,
            description=tool.description,
            parameters=tool.parameters,
            func=tool.func,
        )
    return sub_registry


async def run_subagent(
    spec: SubagentSpec,
    task: str,
    *,
    parent_agent: Any,
    context_note: str = "",
    llm_factory: Optional[Callable[[SubagentSpec], Any]] = None,
) -> Dict[str, Any]:
    """在独立上下文与预算下运行单个固定专家 Subagent，返回精简结构化结论。"""
    started_at = time.monotonic()
    parent_registry = getattr(parent_agent, "registry", None)
    parent_permissions = getattr(parent_agent, "user_permissions", None)
    sub_registry = build_subagent_registry(
        spec,
        parent_registry,
        parent_permissions=parent_permissions,
    )

    system_prompt = spec.prompt
    if spec.allowed_skills:
        system_prompt += "\n\n允许参考的授权 Skill：" + ", ".join(spec.allowed_skills)

    sub_agent = AgentLoop(
        name=f"subagent:{spec.name}",
        system_prompt=system_prompt,
        max_iterations=spec.max_iterations,
        max_tool_calls=spec.max_tool_calls,
        verbose=False,
        user_id=getattr(parent_agent, "user_id", "default"),
        registry=sub_registry,
        model=getattr(parent_agent, "model", None),
    )
    sub_agent.permission_service = getattr(parent_agent, "permission_service", None)
    sub_agent.path_validator = getattr(parent_agent, "path_validator", None)
    sub_agent.user_permissions = dict(parent_permissions) if isinstance(parent_permissions, dict) else None
    if callable(llm_factory):
        sub_agent.llm = llm_factory(spec)

    user_prompt = str(task or "").strip()
    cleaned_context = str(context_note or "").strip()
    if cleaned_context:
        user_prompt = f"背景信息：\n{cleaned_context[:2000]}\n\n任务：\n{user_prompt}"

    logger.info(
        f"SUBAGENT_START role={spec.name} user={sub_agent.user_id} "
        f"tools={sorted(sub_registry.tools.keys())} max_iterations={spec.max_iterations} "
        f"max_tool_calls={spec.max_tool_calls} timeout={spec.timeout_seconds}s"
    )
    try:
        response, tool_calls, _, _, _, _ = await asyncio.wait_for(
            sub_agent.chat(user_prompt),
            timeout=spec.timeout_seconds,
        )
        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        status = str((sub_agent.terminal_state or {}).get("status") or "success").strip()
        logger.info(
            f"SUBAGENT_DONE role={spec.name} status={status} "
            f"tool_calls={len(tool_calls)} elapsed_ms={elapsed_ms}"
        )
        return {
            "success": status not in {"error", "failed", "interrupted"},
            "role": spec.name,
            "status": status,
            "summary": str(response or "")[:4000],
            "tool_calls_count": len(tool_calls),
            "elapsed_ms": elapsed_ms,
        }
    except asyncio.TimeoutError:
        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        logger.warning(
            f"SUBAGENT_TIMEOUT role={spec.name} timeout={spec.timeout_seconds}s elapsed_ms={elapsed_ms}"
        )
        return {
            "success": False,
            "role": spec.name,
            "status": "timeout",
            "summary": f"子代理 {spec.name} 执行超时（超过 {spec.timeout_seconds}s），已中止。",
            "tool_calls_count": sub_agent._total_tool_calls,
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:
        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        logger.warning(
            f"SUBAGENT_ERROR role={spec.name} error={type(exc).__name__}: {exc} elapsed_ms={elapsed_ms}"
        )
        return {
            "success": False,
            "role": spec.name,
            "status": "error",
            "summary": f"子代理 {spec.name} 执行失败：{type(exc).__name__}",
            "tool_calls_count": sub_agent._total_tool_calls,
            "elapsed_ms": elapsed_ms,
        }


def register_subagent_tool(
    registry: ToolRegistry,
    specs: Dict[str, SubagentSpec],
    *,
    parent_agent: Any,
    llm_factory: Optional[Callable[[SubagentSpec], Any]] = None,
) -> bool:
    """当存在合法固定专家目录包时注册 delegate_subagent；空目录不注册，零开销。"""
    if not specs:
        return False

    allowed_roles = sorted(specs.keys())

    async def delegate_subagent(role: str, task: str, context_note: str = "") -> str:
        role_name = str(role or "").strip()
        spec = specs.get(role_name)
        if spec is None:
            return json.dumps(
                {
                    "success": False,
                    "error_type": "unknown_subagent_role",
                    "message": f"未注册的专家角色: {role_name}；允许的角色: {', '.join(allowed_roles)}",
                },
                ensure_ascii=False,
            )
        task_text = str(task or "").strip()
        if not task_text:
            return json.dumps(
                {
                    "success": False,
                    "error_type": "invalid_task",
                    "message": "task 不能为空",
                },
                ensure_ascii=False,
            )
        result = await run_subagent(
            spec,
            task_text,
            parent_agent=parent_agent,
            context_note=context_note,
            llm_factory=llm_factory,
        )
        return json.dumps(result, ensure_ascii=False)

    role_lines = "\n".join(f"- {name}: {specs[name].description}" for name in allowed_roles)
    registry.register(
        name=DELEGATE_SUBAGENT_TOOL_NAME,
        description=(
            "将专项检索或分析任务委派给预配置的固定专家子代理（独立上下文窗口与预算）。\n"
            f"可选专家角色：\n{role_lines}"
        ),
        parameters={
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "enum": allowed_roles,
                    "description": "预配置的固定专家角色名",
                },
                "task": {
                    "type": "string",
                    "description": "明确的任务目标与期望返回内容",
                },
                "context_note": {
                    "type": "string",
                    "description": "可选背景信息摘要（不超过 2000 字）",
                    "default": "",
                },
            },
            "required": ["role", "task"],
        },
        func=delegate_subagent,
    )
    return True
