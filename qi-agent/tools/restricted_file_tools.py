"""
受限文件操作工具 - 带权限校验和路径白名单
"""
import os
from pathlib import Path
from typing import Dict, List, Callable
from core.text_encoding import read_text_file
from permission import Permission, PathValidator, get_permission_service


class RestrictedFileTools:
    """
    受限文件工具 - 带权限校验

    特性：
    - 权限校验：无对应权限的操作会被拒绝
    - 路径白名单：只能操作用户自己的目录
    """

    def __init__(
        self,
        path_validator: PathValidator,
        permission_service=None
    ):
        self.validator = path_validator
        self.perms = permission_service or get_permission_service()

    def _check_permission(self, user_id: str, permission: str) -> bool:
        """检查用户权限"""
        return self.perms.check(user_id, permission)

    def _validate_path(self, user_id: str, path: str) -> tuple:
        """
        校验路径，返回 (is_valid, normalized_path, error_msg)
        相对路径自动拼接用户目录（与 parse_document 行为一致）。
        """
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = Path(self.validator.get_allowed_dir(user_id)) / path
        return self.validator.validate_and_get_path(user_id, str(candidate))

    def read_file(self, user_id: str, path: str, limit: int = 10000) -> str:
        """
        读取文件内容（受限）

        Args:
            user_id: 用户 ID
            path: 文件路径
            limit: 最大读取字符数

        Returns:
            文件内容或错误信息
        """
        # 1. 权限检查
        if not self._check_permission(user_id, Permission.FILE_READ):
            return "[错误] 无文件读取权限"

        # 2. 路径校验
        is_valid, normalized, err = self._validate_path(user_id, path)
        if not is_valid:
            return f"[错误] {err}"

        # 3. 执行读取
        try:
            if not os.path.exists(normalized):
                return f"[错误] 文件不存在：{normalized}"

            if not os.path.isfile(normalized):
                return f"[错误] 不是文件：{normalized}"

            max_chars = max(1, int(limit or 10000))
            max_bytes = max_chars * 4 + 4096
            decoded = read_text_file(Path(normalized), max_bytes=max_bytes)
            content = decoded.text[:max_chars]

            if len(decoded.text) > max_chars or os.path.getsize(normalized) > max_bytes:
                content += "\n... [内容已截断]"

            return content

        except PermissionError:
            return f"[错误] 无权限读取：{normalized}"
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"

    def write_file(self, user_id: str, path: str, content: str, mode: str = "w") -> str:
        """
        写入文件（受限）

        Args:
            user_id: 用户 ID
            path: 文件路径
            content: 文件内容
            mode: 写入模式 (w=覆盖，a=追加)

        Returns:
            成功/失败信息
        """
        # 1. 权限检查
        if not self._check_permission(user_id, Permission.FILE_WRITE):
            return "[错误] 无文件写入权限"

        # 2. 路径校验
        is_valid, normalized, err = self._validate_path(user_id, path)
        if not is_valid:
            return f"[错误] {err}"

        # 3. 执行写入
        try:
            # 创建父目录（如果不存在）
            parent_dir = os.path.dirname(normalized)
            if parent_dir and not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)

            with open(normalized, mode, encoding='utf-8') as f:
                f.write(content)

            return f"✅ 文件已写入：{normalized}"

        except PermissionError:
            return f"[错误] 无权限写入：{normalized}"
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"

    def list_directory(self, user_id: str, path: str, show_hidden: bool = False) -> str:
        """
        列出目录内容（受限）

        Args:
            user_id: 用户 ID
            path: 目录路径
            show_hidden: 是否显示隐藏文件

        Returns:
            目录内容列表
        """
        # 1. 权限检查
        if not self._check_permission(user_id, Permission.FILE_LIST):
            return "[错误] 无目录访问权限"

        # 2. 路径校验
        is_valid, normalized, err = self._validate_path(user_id, path)
        if not is_valid:
            return f"[错误] {err}"

        # 3. 执行列举
        try:
            if not os.path.exists(normalized):
                return f"[错误] 目录不存在：{normalized}"

            if not os.path.isdir(normalized):
                return f"[错误] 不是目录：{normalized}"

            items = []
            for entry in os.listdir(normalized):
                if not show_hidden and entry.startswith('.'):
                    continue

                entry_path = os.path.join(normalized, entry)
                if os.path.isdir(entry_path):
                    items.append(f"📁 {entry}/")
                else:
                    items.append(f"📄 {entry}")

            if not items:
                return "[空目录]"

            return "\n".join(sorted(items))

        except PermissionError:
            return f"[错误] 无权限访问：{normalized}"
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"

    def delete_file(self, user_id: str, path: str) -> str:
        """
        删除文件（受限）

        Args:
            user_id: 用户 ID
            path: 文件路径

        Returns:
            成功/失败信息
        """
        # 1. 权限检查
        if not self._check_permission(user_id, Permission.FILE_DELETE):
            return "[错误] 无文件删除权限"

        # 2. 路径校验
        is_valid, normalized, err = self._validate_path(user_id, path)
        if not is_valid:
            return f"[错误] {err}"

        # 3. 执行删除
        try:
            if not os.path.exists(normalized):
                return f"[错误] 文件不存在：{normalized}"

            if os.path.isdir(normalized):
                return f"[错误] 不能删除目录：{normalized}"

            os.remove(normalized)
            return f"✅ 文件已删除：{normalized}"

        except PermissionError:
            return f"[错误] 无权限删除：{normalized}"
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"


def create_restricted_file_tools(path_validator: PathValidator, permission_service=None) -> RestrictedFileTools:
    """工厂函数：创建受限文件工具"""
    return RestrictedFileTools(path_validator, permission_service)


def register_restricted_file_tools(
    registry,
    path_validator: PathValidator,
    permission_service,
    user_id: str
):
    """
    注册受限文件工具到注册表（按用户权限动态注册）

    Args:
        registry: 工具注册表
        path_validator: 路径校验器
        permission_service: 权限服务
        user_id: 当前用户 ID（用于权限检查）
    """
    tools = RestrictedFileTools(path_validator, permission_service)
    perms = permission_service.get_permissions(user_id)

    # 构建要注册的工具集合，全部成功后再写入 registry（避免中间状态）
    new_tools = {}

    if perms.get(Permission.FILE_READ):
        new_tools["read_file"] = {
            "name": "read_file",
            "description": (
                "读取用户 workspace/普通用户文件内容（仅用户目录）。"
                "不要用它读取 Skill 目录、references、scripts 或 assets；"
                "查看 Skill 说明和配套资源必须用 skill_view。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "普通用户文件路径；Skill 资源路径请改用 skill_view(skill_name, file_path)",
                    },
                    "limit": {"type": "integer", "description": "最大读取字符数，默认 10000", "default": 10000}
                },
                "required": ["path"]
            },
            "func": lambda path, limit=10000: tools.read_file(user_id, path, limit)
        }

    if perms.get(Permission.FILE_WRITE):
        new_tools["write_file"] = {
            "name": "write_file",
            "description": "写入文件（仅用户目录，创建或覆盖）",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "content": {"type": "string", "description": "文件内容"},
                    "mode": {"type": "string", "description": "写入模式：w=覆盖，a=追加", "default": "w"}
                },
                "required": ["path", "content"]
            },
            "func": lambda path, content, mode="w": tools.write_file(user_id, path, content, mode)
        }

    if perms.get(Permission.FILE_LIST):
        new_tools["list_directory"] = {
            "name": "list_directory",
            "description": "列出目录内容（仅用户目录）",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目录路径"},
                    "show_hidden": {"type": "boolean", "description": "是否显示隐藏文件", "default": False}
                },
                "required": ["path"]
            },
            "func": lambda path, show_hidden=False: tools.list_directory(user_id, path, show_hidden)
        }

    if perms.get(Permission.FILE_DELETE):
        new_tools["delete_file"] = {
            "name": "delete_file",
            "description": "删除文件（仅用户目录）",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"}
                },
                "required": ["path"]
            },
            "func": lambda path: tools.delete_file(user_id, path)
        }

    # 原子替换：先删除旧工具，再批量写入新工具
    for tool_name in ['read_file', 'write_file', 'list_directory', 'delete_file']:
        registry.tools.pop(tool_name, None)
    for name, tool_data in new_tools.items():
        from tools.base import Tool
        registry.tools[name] = Tool(
            name=tool_data["name"],
            description=tool_data["description"],
            parameters=tool_data["parameters"],
            func=tool_data["func"]
        )
