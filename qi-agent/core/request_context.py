"""
请求上下文 — 通过 contextvars 在整个请求链路中传递，无需显式传参
每个 asyncio task 自动隔离，多用户并发安全
"""
import contextvars
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class RequestContext:
    """封装当前请求的所有参数，后续扩展字段即可"""
    session_id: str
    user_id: str
    trace_id: str = ""
    request_id: str = ""
    message: str = ""
    content_parts: Optional[List[Dict]] = None
    files: List[Dict[str, str]] = field(default_factory=list)
    mode: str = "auto"
    skills_path: str = ""
    requested_role: str = ""
    effective_role: str = ""
    effective_skill_scope: str = ""
    effective_skills_path: str = ""
    role_override_reason: str = ""
    workspace_path: str = ""
    active_skill_name: str = ""
    active_skill_dir: str = ""
    is_init_answer: bool = False
    enable_thinking: Optional[bool] = None
    model: str = ""
    allowed_document_paths: List[str] = field(default_factory=list)
    llm_call_seq: int = 0


# 请求级上下文变量，每个 asyncio task 独立副本
# Python 3.12 下自动跟随 run_in_executor 传播到线程池
current_request_context: contextvars.ContextVar[Optional[RequestContext]] = (
    contextvars.ContextVar("request_context", default=None)
)


def get_request_model() -> str:
    """返回当前请求显式指定的模型名；未指定时返回空字符串。"""
    ctx = current_request_context.get()
    if ctx is None:
        return ""
    return str(getattr(ctx, "model", "") or "").strip()


def get_request_log_prefix() -> str:
    """生成便于检索的请求日志前缀。"""
    ctx = current_request_context.get()
    if ctx is None:
        return ""

    parts = []
    if ctx.trace_id:
        parts.append(f"trace={ctx.trace_id}")
    if ctx.user_id:
        parts.append(f"user={ctx.user_id}")
    if ctx.session_id:
        parts.append(f"session={ctx.session_id}")
    if ctx.mode:
        parts.append(f"mode={ctx.mode}")
    if getattr(ctx, "effective_role", ""):
        parts.append(f"role={ctx.effective_role}")
    elif getattr(ctx, "requested_role", ""):
        parts.append(f"requested_role={ctx.requested_role}")
    if ctx.active_skill_name:
        parts.append(f"skill={ctx.active_skill_name}")
    return f"[{' '.join(parts)}] " if parts else ""
