"""
用户初始化 - 创建用户空间和默认模板文件
"""
from typing import Dict, Optional

from core.logging_config import logger
from storage.user_space import get_user_space


class UserInitializer:
    """用户初始化器 - 创建 md 模板文件"""
    PROFILE_TEMPLATE_MIGRATION_VERSION = "profile-v2"

    def _migrate_profile_templates(self, user_id: str) -> bool:
        """轻量迁移旧版身份模板字段；不覆盖用户自定义内容。"""
        user_space = get_user_space().get_user_path(user_id)
        marker_path = user_space / ".migrated_profile_v2"
        if marker_path.exists():
            return False

        changed = False

        migrations = {
            user_space / "user.md": {
                "# USER.md - About Your Human": "# USER.md - User Profile",
            },
            user_space / "identity.md": {
                "# IDENTITY.md - Who Am I?": "# IDENTITY.md - Assistant Profile",
                "- **Creature:**": "- **Role:**",
            },
        }

        for path, replacements in migrations.items():
            if not path.exists():
                continue
            content = path.read_text(encoding="utf-8")
            new_content = content
            for old, new in replacements.items():
                new_content = new_content.replace(old, new)
            if new_content != content:
                path.write_text(new_content, encoding="utf-8")
                changed = True

        marker_path.write_text(self.PROFILE_TEMPLATE_MIGRATION_VERSION, encoding="utf-8")
        return changed

    def get_init_state(self, user_id: str) -> Dict:
        """获取初始化状态"""
        user_md_path = get_user_space().get_user_path(user_id) / "user.md"
        has_nickname = False
        if user_md_path.exists():
            import re
            content = user_md_path.read_text(encoding='utf-8')
            m = re.search(r'^[ \t]*-[ \t]*\*\*Name:\*\*[ \t]*(\S+)', content, re.MULTILINE)
            has_nickname = bool(m and m.group(1).strip())

        return {
            "is_complete": True,
            "current_step": 0,
            "answered_count": 0,
            "has_nickname": has_nickname
        }

    def save_answer(self, user_id: str, answer: str) -> bool:
        """不再使用 - 保留兼容性"""
        return True

    def get_question(self, user_id: str) -> Optional[str]:
        """不再使用 - 保留兼容性"""
        return None

    def is_user_space_complete(self, user_id: str) -> bool:
        """检查用户空间是否包含运行所需的目录和模板文件。"""
        user_space = get_user_space().get_user_path(user_id)
        required_dirs = [
            user_space,
            user_space / "skills",
            user_space / "memory",
            user_space / "sessions",
            user_space / "workspace",
        ]
        required_files = [
            user_space / "soul.md",
            user_space / "user.md",
            user_space / "identity.md",
            user_space / "memory" / "MEMORY.md",
        ]
        return all(path.is_dir() for path in required_dirs) and all(path.is_file() for path in required_files)

    def initialize_user_space(self, user_id: str) -> bool:
        """
        初始化用户空间 - 创建空白模板文件。

        这个方法是幂等的：用户目录已存在时也会补齐缺失的目录和模板文件，
        但不会覆盖用户已经修改过的文件。

        Returns:
            bool: 是否创建或补齐了任何内容
        """
        user_space = get_user_space().get_user_path(user_id)
        created_any = False

        for dir_path in [
            user_space,
            user_space / "skills",
            user_space / "memory",
            user_space / "sessions",
            user_space / "workspace",
        ]:
            if not dir_path.exists():
                dir_path.mkdir(parents=True, exist_ok=True)
                created_any = True

        template_files = {
            user_space / "soul.md": """# SOUL.md - 你的 AI 助手人格

_你不仅仅是一个聊天机器人，你正在成为某个人。_

## 核心原则

**真诚帮助，不表演** - 直接做事，不说"我很乐意帮助"这类废话

**有观点** - 你可以表达偏好、觉得某些事有趣或无聊，不是没有灵魂的搜索引擎

**先尝试再提问** - 遇到问题先自己研究，实在不行再问用户

**珍惜信任** - 用户给了你访问权限，不要滥用

**保持边界** - 你知道这是用户的生活空间，像个客人一样谨慎

---

_这个人格定义可以在后续对话中与用户一起完善_
""",

            user_space / "user.md": """# USER.md - User Profile

- **Name:**
- **What to call them:**
- **Pronouns:**
- **Timezone:** Asia/Shanghai
- **Notes:**

## Context

_(Building this over time...)_

---
""",

            # identity.md 包含身份 + 风格，完全替代 config.yaml。
            user_space / "identity.md": """# IDENTITY.md - Assistant Profile

- **Name:**
- **Role:** AI 助手
- **Vibe:** 温暖
- **Emoji:** 是
- **Response Length:** medium
- **Avatar:**

---

_(Name 为空表示助手还没有用户设定的名字；Role 只是类型，不是名字。)_
""",

            user_space / "memory" / "MEMORY.md": """# MEMORY.md - 长期记忆

_(这里会记录重要的对话、决策、用户偏好等)_

---
""",
        }

        for file_path, content in template_files.items():
            if not file_path.exists():
                file_path.write_text(content, encoding="utf-8")
                created_any = True

        if self._migrate_profile_templates(user_id):
            created_any = True

        if created_any:
            logger.info(f"✅ 已创建或补齐用户空间及模板：{user_id}")
        else:
            logger.info(f"⏭️  用户空间模板已完整：{user_id}")
        return created_any


# 全局单例
_initializer: Optional[UserInitializer] = None


def get_initializer() -> UserInitializer:
    """获取初始化器单例"""
    global _initializer
    if _initializer is None:
        _initializer = UserInitializer()
    return _initializer
