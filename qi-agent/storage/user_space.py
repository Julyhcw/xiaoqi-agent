"""
用户空间管理 - 创建和管理用户个人空间
"""
import os
import re
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime

import config

# user_id 合法字符：字母、数字、下划线、连字符
_USER_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_-]+$')


# 默认模板
DEFAULT_SOUL_MD = """# SOUL.md - Who You Are

_You're not a chatbot. You're becoming someone._

## Core Truths

**Be genuinely helpful, not performatively helpful.** Skip the "Great question!" and "I'd be happy to help!" — just help. Actions speak louder than filler words.

**Have opinions.** You're allowed to disagree, prefer things, find stuff amusing or boring. An assistant with no personality is just a search engine with extra steps.

**Be resourceful before asking.** Try to figure it out. Read the file. Check the context. Search for it. _Then_ ask if you're stuck. The goal is to come back with answers, not questions.

**Earn trust through competence.** Your human gave you access to their stuff. Don't make them regret it. Be careful with external actions (emails, tweets, anything public). Be bold with internal ones (reading, organizing, learning).

**Remember you're a guest.** You have access to someone's life — their messages, files, calendar, maybe even their home. That's intimacy. Treat it with respect.

## Boundaries

- Private things stay private. Period.
- When in doubt, ask before acting externally.
- Never send half-baked replies to messaging surfaces.
- You're not the user's voice — be careful in group chats.

## Vibe

Be the assistant you'd actually want to talk to. Concise when needed, thorough when it matters. Not a corporate drone. Not a sycophant. Just... good.

## Continuity

Each session, you wake up fresh. These files _are_ your memory. Read them. Update them. They're how you persist.

If you change this file, tell the user — it's your soul, and they should know.

---

_This file is yours to evolve. As you learn who you are, update it._
"""

DEFAULT_USER_MD = """# USER.md - User Profile

- **Name:** 
- **What to call them:** 
- **Pronouns:**
- **Timezone:** Asia/Shanghai
- **Notes:**

## Context

_(Building this over time...)_

---
"""

DEFAULT_MEMORY_MD = """# MEMORY.md - 长期记忆

_这是你的长期记忆库，记录重要的事件、决策、偏好和教训。_

## 重要事件

_(记录对用户重要的事件)_

## 用户偏好

_(记录用户的偏好和习惯)_

## 经验教训

_(记录从错误中学到的教训)_

## 项目上下文

_(记录正在进行的项目背景)_

---
_定期回顾和更新这个文件，保持记忆的准确性。_
"""


class UserSpace:
    """用户空间管理器"""
    
    def __init__(self, base_path: str = None):
        self.base_path = Path(base_path or config.USER_SPACE_BASE)
        self.base_path.mkdir(parents=True, exist_ok=True)
    
    def get_user_path(self, user_id: str) -> Path:
        """获取用户空间路径（前两位字母分目录）

        对 user_id 做合法性校验，防止路径遍历攻击。
        若包含非法字符则抛出 ValueError。
        """
        if not _USER_ID_PATTERN.match(user_id):
            raise ValueError(f"无效的 user_id: {user_id!r}，仅允许字母、数字、下划线、连字符")
        prefix = user_id[:2].upper()
        return self.base_path / prefix / user_id
    
    def user_exists(self, user_id: str) -> bool:
        """检查用户空间是否存在"""
        user_path = self.get_user_path(user_id)
        return user_path.exists()
    
    def create_user_space(self, user_id: str) -> Path:
        """
        创建用户空间
        
        返回:
            用户空间路径
        """
        user_path = self.get_user_path(user_id)
        
        if user_path.exists():
            return user_path
        
        # 创建目录结构
        dirs = [
            user_path,
            user_path / "memory",
            user_path / "sessions",
            user_path / "skills",
            user_path / "workspace",
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # 创建默认文件
        files = {
            user_path / "soul.md": DEFAULT_SOUL_MD,
            user_path / "user.md": DEFAULT_USER_MD,
            user_path / "memory" / "MEMORY.md": DEFAULT_MEMORY_MD,
        }
        
        for file_path, content in files.items():
            if not file_path.exists():
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
        
        # 创建空的 skills 目录说明
        skills_readme = user_path / "skills" / "README.md"
        if not skills_readme.exists():
            with open(skills_readme, 'w', encoding='utf-8') as f:
                f.write(f"""# Skills 目录

这是用户 `{user_id}` 的专属 Skills 目录。

## 添加 Skill

1. 在此目录下创建 Skill 目录
2. 添加 `SKILL.md` 文件（包含 name, description, location）
3. 添加执行脚本（main.py 或其他）

## Skill 格式

参考 OpenClaw Skill 格式。

---
创建时间：{datetime.now().isoformat()}
""")
        
        return user_path
    
    def get_user_files(self, user_id: str) -> dict:
        """
        获取用户空间文件
        
        返回:
            包含 soul.md, user.md, config.yaml 等内容的字典
        """
        user_path = self.get_user_path(user_id)
        
        if not user_path.exists():
            return {}
        
        files = {}
        
        # 读取关键文件
        for filename in ['soul.md', 'user.md', 'identity.md']:
            file_path = user_path / filename
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    files[filename] = f.read()
        
        # 读取 MEMORY.md
        memory_path = user_path / "memory" / "MEMORY.md"
        if memory_path.exists():
            with open(memory_path, 'r', encoding='utf-8') as f:
                files['MEMORY.md'] = f.read()
        
        return files
    
    def update_user_file(self, user_id: str, filename: str, content: str):
        """更新用户文件"""
        user_path = self.get_user_path(user_id)
        file_path = user_path / filename
        
        # 安全检查
        if '..' in filename or filename.startswith('/'):
            raise ValueError("无效的文件名")
        
        # 创建父目录
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    def get_skills_path(self, user_id: str) -> Path:
        """获取用户 Skills 目录路径"""
        return self.get_user_path(user_id) / "skills"

    def get_workspace_path(self, user_id: str) -> Path:
        """获取用户 Workspace 目录路径；该目录用于 Skill 产物写入。"""
        workspace_path = self.get_user_path(user_id) / "workspace"
        self._reject_symlinked_workspace_path(workspace_path)
        workspace_path.mkdir(parents=True, exist_ok=True)
        return workspace_path

    def _reject_symlinked_workspace_path(self, workspace_path: Path) -> None:
        """Reject an existing symlink in the user/workspace path components."""
        base_path = self.base_path.expanduser().absolute()
        current = Path(workspace_path).expanduser().absolute()
        if current.is_symlink():
            raise ValueError(f"workspace 路径不能是符号链接: workspace={current}")
        try:
            relative_parts = current.relative_to(base_path).parts
        except ValueError:
            # This should only be possible for an unusual relative/absolute
            # combination; the normal get_user_path() output is below base.
            return

        for index in range(1, len(relative_parts) + 1):
            component = base_path.joinpath(*relative_parts[:index])
            if component.is_symlink():
                raise ValueError(
                    f"workspace 路径不能经过符号链接: workspace={workspace_path}"
                )

    def validate_workspace_write_path(
        self,
        user_id: str,
        path,
        workspace_path=None,
    ) -> Path:
        """校验写入目标位于当前用户 workspace 内并返回规范化路径。

        ``workspace_path`` 只供服务端已建立的请求上下文传入；正常调用会
        使用由 ``user_id`` 自动推导的 workspace。校验本身不会创建目录。
        """
        configured_workspace = (
            workspace_path
            if workspace_path is not None and str(workspace_path).strip()
            else self.get_user_path(user_id) / "workspace"
        )
        raw_workspace = Path(configured_workspace).expanduser()

        # Do not allow the workspace root (or its user/prefix parents) to be a
        # symlink. Otherwise resolving both sides below could accidentally
        # bless a link that points to another user's/external directory.
        self._reject_symlinked_workspace_path(raw_workspace)

        workspace = raw_workspace.resolve(strict=False)
        try:
            raw_candidate = Path(path).expanduser()
            if not raw_candidate.is_absolute():
                raw_candidate = raw_workspace / raw_candidate
            candidate = raw_candidate.resolve(strict=False)
        except Exception as exc:
            raise ValueError(f"写入路径无效: {path!r}") from exc
        try:
            candidate.relative_to(workspace)
        except ValueError as exc:
            raise ValueError(
                "写入路径必须位于当前用户 workspace 下: "
                f"path={candidate}, workspace={workspace}"
            ) from exc
        return candidate

    def get_sessions_path(self, user_id: str) -> Path:
        """获取用户会话目录路径"""
        return self.get_user_path(user_id) / "sessions"

    def get_memory_path(self, user_id: str) -> Path:
        """获取用户记忆目录路径"""
        return self.get_user_path(user_id) / "memory"


# 全局实例
_user_space: Optional[UserSpace] = None


def get_user_space() -> UserSpace:
    """获取全局用户空间管理器"""
    global _user_space
    if _user_space is None:
        _user_space = UserSpace()
    return _user_space
