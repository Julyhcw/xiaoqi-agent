"""轻量显式任务进度工具（update_plan）。

仅在需要 3 步以上工具协作的复杂任务中按需调用：
- 严格校验并裁剪步骤数量、标题长度和状态枚举，防止畸形输入污染上下文；
- 将最新计划写入 SessionContextState.active_plan（防上下文压缩丢失）；
- 通过既有 SSE status 事件（phase="plan_update"）向前端透出进度，零新增 SSE 事件类型。
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

UPDATE_PLAN_TOOL_NAME = "update_plan"
PLAN_MAX_STEPS = 12
PLAN_MAX_TITLE_CHARS = 80
PLAN_MAX_NOTE_CHARS = 160
PLAN_ALLOWED_STATUSES = ("pending", "in_progress", "done", "blocked")
_STATUS_SET = set(PLAN_ALLOWED_STATUSES)


def normalize_plan_steps(raw_steps: Any) -> List[Dict[str, str]]:
    """严格规范化计划步骤列表：裁剪数量/长度，非法状态回退为 pending。"""
    if not isinstance(raw_steps, list):
        return []
    normalized: List[Dict[str, str]] = []
    for item in raw_steps:
        if len(normalized) >= PLAN_MAX_STEPS:
            break
        if isinstance(item, str):
            title = item.strip()[:PLAN_MAX_TITLE_CHARS]
            status = "pending"
        elif isinstance(item, dict):
            title = str(item.get("title") or item.get("step") or "").strip()
            if len(title) > PLAN_MAX_TITLE_CHARS:
                title = title[:PLAN_MAX_TITLE_CHARS].rstrip() + "..."
            raw_status = str(item.get("status") or "pending").strip().lower()
            status = raw_status if raw_status in _STATUS_SET else "pending"
        else:
            continue
        if not title:
            continue
        normalized.append({"title": title, "status": status})
    return normalized


def is_plan_all_done(steps: List[Dict[str, str]]) -> bool:
    return bool(steps) and all(step.get("status") == "done" for step in steps)


def format_plan_status_message(steps: List[Dict[str, str]], note: str = "") -> str:
    total = len(steps)
    done = sum(1 for step in steps if step.get("status") == "done")
    current = next(
        (step["title"] for step in steps if step.get("status") == "in_progress"),
        "",
    )
    if not current:
        current = next(
            (step["title"] for step in steps if step.get("status") == "pending"),
            "",
        )
    if current:
        base = f"任务进度 ({done}/{total})：{current}"
    elif total > 0 and done == total:
        base = f"任务进度 ({done}/{total})：全部步骤已完成"
    else:
        base = f"任务进度 ({done}/{total})"
    cleaned_note = str(note or "").strip()[:PLAN_MAX_NOTE_CHARS]
    if cleaned_note:
        return f"{base} — {cleaned_note}"
    return base


def register_plan_tool(
    registry,
    *,
    on_plan_updated: Optional[Callable[[List[Dict[str, str]], str], None]] = None,
) -> None:
    """在当前 AgentLoop 的 ToolRegistry 注册 update_plan 工具。"""

    def update_plan(steps: List[Dict[str, Any]], note: str = "") -> str:
        normalized = normalize_plan_steps(steps)
        if not normalized:
            return json.dumps(
                {
                    "success": False,
                    "error_type": "invalid_plan",
                    "message": "steps 必须是非空数组，每项包含 title 与 status（pending/in_progress/done/blocked）",
                },
                ensure_ascii=False,
            )
        cleaned_note = str(note or "").strip()
        if len(cleaned_note) > PLAN_MAX_NOTE_CHARS:
            cleaned_note = cleaned_note[:PLAN_MAX_NOTE_CHARS].rstrip() + "..."
        if callable(on_plan_updated):
            on_plan_updated(normalized, cleaned_note)
        done = sum(1 for item in normalized if item["status"] == "done")
        return json.dumps(
            {
                "success": True,
                "total": len(normalized),
                "done": done,
                "all_done": is_plan_all_done(normalized),
                "steps": normalized,
                "note": cleaned_note,
            },
            ensure_ascii=False,
        )

    registry.register(
        name=UPDATE_PLAN_TOOL_NAME,
        description=(
            "更新当前复杂多步任务的执行计划清单（全量覆盖）。"
            "仅在需要 3 步及以上工具协作的任务中按需调用，用于跟踪进度并防止长对话遗忘步骤；"
            "简单问答或单步操作不要调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "有序步骤列表（最多 12 步）",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "简短步骤标题（不超过 80 字）"},
                            "status": {
                                "type": "string",
                                "enum": list(PLAN_ALLOWED_STATUSES),
                                "description": "步骤状态",
                            },
                        },
                        "required": ["title", "status"],
                    },
                },
                "note": {
                    "type": "string",
                    "description": "可选简短进度说明（不超过 160 字）",
                    "default": "",
                },
            },
            "required": ["steps"],
        },
        func=update_plan,
    )
