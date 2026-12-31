"""
用户配置工具 - 让模型可以保存用户偏好
"""
import re
from pathlib import Path
from typing import Dict, Optional

import config
from core.request_context import current_request_context
from storage.user_space import get_user_space


def _update_md_field(md_path: Path, field: str, value: str) -> bool:
    """更新 markdown 文件中指定字段的值（如 `- **Name:** old` → `- **Name:** new`）"""
    if not md_path.exists():
        return False
    content = md_path.read_text(encoding='utf-8')
    pattern = re.compile(rf'^([ \t]*-[ \t]*\*\*{re.escape(field)}:\*\*[ \t]*)(.*)$', re.MULTILINE)
    if pattern.search(content):
        def _replace(match):
            prefix = match.group(1)
            if prefix.endswith((" ", "\t")):
                return f"{prefix}{value}"
            return f"{prefix} {value}"

        new_content = pattern.sub(_replace, content)
        if new_content != content:
            md_path.write_text(new_content, encoding='utf-8')
            return True
    return False


def _default_user_md(nickname: str) -> str:
    return f"""# USER.md - User Profile

- **Name:** {nickname}
- **What to call them:** {nickname}
- **Pronouns:**
- **Timezone:** Asia/Shanghai
- **Notes:**
"""


def _default_identity_md(assistant_name: str, tone: str = "温暖", use_emoji: str = "是", response_length: str = "medium") -> str:
    return f"""# IDENTITY.md - Assistant Profile

- **Name:** {assistant_name}
- **Role:** AI 助手
- **Vibe:** {tone}
- **Emoji:** {use_emoji}
- **Response Length:** {response_length}
- **Avatar:**

---
"""


def save_user_config(
    user_id: str,
    user_nickname: str = None,
    assistant_name: str = None,
    style_tone: str = None,
    style_use_emoji: bool = None,
    notes: str = None
) -> str:
    """
    保存用户配置到 user.md / identity.md（不再使用 config.yaml）

    - 用户称呼 → user.md (Name)
    - 助手称呼 → identity.md (Name)
    - 风格 → identity.md (Vibe)
    - 是否用emoji → identity.md (Emoji)
    - 备注 → user.md (Notes)
    """
    # 与 save_memory 保持一致：请求上下文存在时，配置只能写入当前 Agent
    # 用户目录，避免模型把客户编号误当成 user_id 创建新目录。
    request_context = current_request_context.get()
    effective_user_id = (
        str(getattr(request_context, "user_id", "") or "").strip()
        or user_id
    )
    user_space = get_user_space()
    results = []

    user_md_path = user_space.get_user_path(effective_user_id) / "user.md"
    identity_md_path = user_space.get_user_path(effective_user_id) / "identity.md"

    # 确保 md 文件存在
    if not identity_md_path.exists():
        identity_md_path.write_text(_default_identity_md(assistant_name or ""), encoding='utf-8')

    # 更新 user.md
    if user_nickname:
        if user_md_path.exists():
            updated_name = _update_md_field(user_md_path, "Name", user_nickname)
            updated_call = _update_md_field(user_md_path, "What to call them", user_nickname)
            if updated_name or updated_call:
                results.append("user.md")
            else:
                with open(user_md_path, 'a', encoding='utf-8') as f:
                    f.write(f"\n- **Name:** {user_nickname}\n")
                results.append("user.md")
        else:
            user_md_path.write_text(_default_user_md(user_nickname), encoding='utf-8')
            results.append("user.md")

    if notes:
        if user_md_path.exists():
            _update_md_field(user_md_path, "Notes", notes)
        else:
            user_md_path.write_text(_default_user_md(user_nickname or "") + f"- **Notes:** {notes}\n", encoding='utf-8')

    # 更新 identity.md
    if assistant_name:
        _update_md_field(identity_md_path, "Name", assistant_name)
        results.append("identity.md")
    if style_tone:
        _update_md_field(identity_md_path, "Vibe", style_tone)
        results.append("identity.md")
    if style_use_emoji is not None:
        _update_md_field(identity_md_path, "Emoji", "是" if style_use_emoji else "否")
        results.append("identity.md")

    results = list(set(results))  # identity.md 去重
    return f"✅ 已保存到：{', '.join(results)}" if results else "✅ 无变更"


def register_user_tools(registry):
    """注册用户工具"""
    registry.register(
        name="save_user_config",
        description="保存用户的称呼和偏好到 user.md / identity.md。当用户提到自己的名字、给助手起名、表达风格偏好时使用。",
        parameters={
            "type": "object",
            "properties": {
                "user_id": {
                    "type": "string",
                    "description": "用户 ID"
                },
                "user_nickname": {
                    "type": "string",
                    "description": "用户希望的称呼"
                },
                "assistant_name": {
                    "type": "string",
                    "description": "助手希望的自称"
                },
                "style_tone": {
                    "type": "string",
                    "description": "交流风格：温暖/专业/幽默/简洁",
                    "enum": ["温暖", "专业", "幽默", "简洁"]
                },
                "style_use_emoji": {
                    "type": "boolean",
                    "description": "是否使用 emoji"
                },
                "notes": {
                    "type": "string",
                    "description": "其他偏好或备注"
                }
            },
            "required": ["user_id"]
        },
        func=lambda user_id, user_nickname=None, assistant_name=None, style_tone=None, style_use_emoji=None, notes=None: save_user_config(
            user_id, user_nickname, assistant_name, style_tone, style_use_emoji, notes
        )
    )

    if not getattr(config, "MEMORY_TOOLS_ENABLED", True):
        registry.unregister("save_memory")
    else:
        registry.register(
            name="save_memory",
            description="保存重要信息到长期记忆。当用户提到需要记住的事情、偏好或重要事实时使用。模型应主动判断是否有值得记住的信息。",
            parameters={
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "用户 ID"
                    },
                    "memory_type": {
                        "type": "string",
                        "description": "记忆类型",
                        "enum": ["preference", "fact", "conversation"]
                    },
                    "key": {
                        "type": "string",
                        "description": "偏好类型的键（如 'name', 'occupation'），仅在 memory_type=preference 时使用"
                    },
                    "value": {
                        "type": "string",
                        "description": "记忆内容（fact类型）或偏好值（preference类型）"
                    },
                    "importance": {
                        "type": "integer",
                        "description": "重要性 1-5，默认为1（普通），4-5表示重要不会被自动清理",
                        "minimum": 1,
                        "maximum": 5,
                        "default": 1
                    }
                },
                "required": ["user_id", "memory_type", "value"]
            },
            func=save_memory
        )


def save_memory(
    user_id: str,
    memory_type: str,
    value: str,
    key: str = None,
    importance: int = 1
) -> str:
    """
    保存记忆到长期记忆系统

    Args:
        user_id: 用户 ID
        memory_type: 记忆类型 (preference/fact/conversation)
        value: 记忆内容
        key: 偏好类型的键（仅 preference 类型）
        importance: 重要性 1-5

    Returns:
        保存结果
    """
    from storage.file_memory_manager import get_file_memory_manager

    # 记忆属于当前请求用户；模型提供的 user_id 仅保留作兼容参数，
    # 不得在带请求上下文时被用来定位另一套用户目录。
    request_context = current_request_context.get()
    effective_user_id = (
        str(getattr(request_context, "user_id", "") or "").strip()
        or user_id
    )
    manager = get_file_memory_manager()
    return manager.save_memory(
        user_id=effective_user_id,
        memory_type=memory_type,
        value=value,
        key=key,
        importance=importance,
    )
