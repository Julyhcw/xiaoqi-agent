"""System prompt 与图片 prompt 相关的格式化辅助函数。"""
from typing import Any, Dict, List, Sequence


def format_system_prompt_tool_list(tools: Sequence[Any]) -> str:
    """将本轮可用工具以工具名摘要写入 system prompt（不重复 API tools schema）。"""
    tool_names = [
        str(getattr(tool, "name", "") or "").strip()
        for tool in (tools or [])
        if str(getattr(tool, "name", "") or "").strip()
    ]
    if not tool_names:
        return ""

    joined = ", ".join(f"`{name}`" for name in tool_names)
    return (
        f"\n\n## 本轮可用工具（共 {len(tool_names)} 个）\n"
        f"{joined}\n"
        "工具参数 schema 以 API tools 定义为准；只能调用上述工具，禁止编造。\n"
    )


def strip_system_prompt_tool_list(system_prompt: str) -> str:
    """direct/no_tools 模式下移除 system prompt 中的工具概览段，避免与 tools=[] 冲突。"""
    if not system_prompt:
        return system_prompt

    markers = ("## 可用工具", "## 本轮可用工具")
    for marker in markers:
        start = system_prompt.find(marker)
        if start == -1:
            continue
        end = len(system_prompt)
        for heading in ("\n## ", "\n---"):
            pos = system_prompt.find(heading, start + len(marker))
            if pos != -1:
                end = min(end, pos)
        stripped = (system_prompt[:start] + system_prompt[end:]).strip()
        return stripped

    return system_prompt


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(part.get("text", "")).strip()
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and str(part.get("text", "")).strip()
        ]
        return " ".join(parts).strip()
    return str(content or "").strip()


def format_conversation_context(
    messages: List[Dict],
    *,
    max_turns: int = 5,
    max_chars_per_turn: int = 500,
) -> str:
    """将最近对话格式化为纯文本，供纯图上传 prompt 使用。"""
    if not messages:
        return "（无历史对话，用户首次在本会话上传图片）"

    lines = []
    for msg in messages[-max(1, int(max_turns)):]:
        role = str(msg.get("role") or "").strip()
        if role not in {"user", "assistant"}:
            continue
        content = _extract_message_text(msg.get("content"))
        if not content:
            continue
        label = "用户" if role == "user" else "助手"
        lines.append(f"{label}: {content[:max(1, int(max_chars_per_turn))]}")

    if not lines:
        return "（无历史对话，用户首次在本会话上传图片）"
    return "\n".join(lines)


def format_active_task_context(active_task: Dict = None) -> str:
    """格式化 session.metadata.active_task，供纯图 prompt 使用。"""
    if not isinstance(active_task, dict) or not active_task:
        return "（无进行中的任务）"

    parts = []
    for key, label in (
        ("status", "状态"),
        ("skill_name", "Skill"),
        ("summary", "摘要"),
        ("pending_input", "等待输入"),
    ):
        value = str(active_task.get(key) or "").strip()
        if value:
            parts.append(f"{label}：{value[:800]}")

    if not parts:
        return "（无进行中的任务）"
    return "\n".join(parts)


def build_image_only_prompt(
    messages: List[Dict],
    session_metadata: Dict = None,
    *,
    image_count: int = 1,
    prompts_config: Dict = None,
) -> str:
    """纯图上传时，结合历史上下文生成服务端看图指令（非用户原话）。"""
    prompts_config = prompts_config or {}
    image_prompt_config = prompts_config.get("image_only_prompt") or {}
    template = str(image_prompt_config.get("template") or "").strip()
    if not template:
        template = (
            "用户本轮上传了 {image_count} 张图片，未附带文字说明。\n\n"
            "【近期对话】\n{conversation_context}\n\n"
            "【进行中任务（如有）】\n{active_task_context}\n\n"
            "请结合以上对话上下文理解用户上传的图片并回复。"
        )

    max_turns = int(image_prompt_config.get("max_turns") or 5)
    max_chars_per_turn = int(image_prompt_config.get("max_chars_per_turn") or 500)

    session_metadata = session_metadata or {}
    conversation_context = format_conversation_context(
        messages,
        max_turns=max_turns,
        max_chars_per_turn=max_chars_per_turn,
    )
    history_summary = str(session_metadata.get("history_summary") or "").strip()
    if history_summary:
        conversation_context = (
            f"[更早对话摘要]\n{history_summary[:1000]}\n\n"
            f"[近期对话]\n{conversation_context}"
        )

    active_task_context = format_active_task_context(session_metadata.get("active_task"))

    return template.format(
        conversation_context=conversation_context,
        active_task_context=active_task_context,
        image_count=max(1, int(image_count or 1)),
    )
