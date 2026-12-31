"""
权限系统 - 基于角色的访问控制
默认受限 + 例外覆盖模式
"""
import yaml
import json
import threading
from pathlib import Path
from typing import Dict, Set, Optional
from dataclasses import dataclass

# ============================================
# 权限定义
# ============================================

# 权限项（字符串常量）
class Permission:
    # 文件操作
    FILE_READ = "file:read"
    FILE_WRITE = "file:write"
    FILE_DELETE = "file:delete"
    FILE_LIST = "file:list"

    # 命令执行
    CMD_EXEC = "cmd:exec"
    CMD_EXEC_ADMIN = "cmd:exec:admin"  # 管理员：绕过命令白名单

    # Skills
    SKILL_USE = "skill:use"
    SKILL_CREATE = "skill:create"
    SKILL_DELETE = "skill:delete"


# 默认权限（业务员标准）
DEFAULT_PERMISSIONS = {
    Permission.FILE_READ: True,
    Permission.FILE_WRITE: True,
    Permission.FILE_DELETE: False,  # 默认禁止
    Permission.FILE_LIST: True,
    Permission.CMD_EXEC: False,     # 默认禁止
    Permission.SKILL_USE: True,
    Permission.SKILL_CREATE: False,  # 默认禁止
    Permission.SKILL_DELETE: False,  # 默认禁止
}


# ============================================
# 配置文件加载
# ============================================

def _load_permissions_config() -> Dict:
    """从 permissions.yaml 加载配置"""
    config_path = Path(__file__).parent / "permissions.yaml"

    if not config_path.exists():
        return {"default": {}, "overrides": {}}

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        return config
    except Exception as e:
        print(f"[权限系统] ⚠️ 加载 permissions.yaml 失败: {e}")
        return {"default": {}, "overrides": {}}


# 权限映射（配置文件 key -> Permission 常量）
_PERMISSION_KEYS = {
    "file_read": Permission.FILE_READ,
    "file_write": Permission.FILE_WRITE,
    "file_delete": Permission.FILE_DELETE,
    "file_list": Permission.FILE_LIST,
    "cmd_exec": Permission.CMD_EXEC,
    "skill_use": Permission.SKILL_USE,
    "skill_create": Permission.SKILL_CREATE,
    "skill_delete": Permission.SKILL_DELETE,
}


def _convert_config(config: Dict) -> tuple:
    """转换配置文件格式"""
    # 默认权限
    default_perms = DEFAULT_PERMISSIONS.copy()
    config_default = config.get("default", {})
    for key, perm_constant in _PERMISSION_KEYS.items():
        if key in config_default:
            default_perms[perm_constant] = bool(config_default[key])

    # 覆盖权限
    overrides = {}
    config_overrides = config.get("overrides") or {}
    for user_id, perms in config_overrides.items():
        user_perms = {}
        for key, perm_constant in _PERMISSION_KEYS.items():
            if key in perms:
                user_perms[perm_constant] = bool(perms[key])
        if user_perms:
            overrides[user_id] = user_perms

    return default_perms, overrides


# 加载配置
_config = _load_permissions_config()
_DEFAULT_PERMISSIONS, _OVERRIDE_PERMISSIONS = _convert_config(_config)

# 执行限制（全局默认值）
_DEFAULT_LIMITS = {
    "max_tool_calls": 30,
    "max_iterations": 10,
}
_LIMITS_CONFIG = _config.get("limits") or {}
_LIMITS = {**_DEFAULT_LIMITS, **_LIMITS_CONFIG}

_DEFAULT_SKILL_COMMANDS = {
    "enabled": False,
    "allowlist": [],
}
_SKILL_COMMANDS_CONFIG = {
    **_DEFAULT_SKILL_COMMANDS,
    **(_config.get("skill_commands") or {}),
}

_DEFAULT_SKILL_FILE_WRITE = {
    "enabled": False,
    "allowlist": [],
}
_SKILL_FILE_WRITE_CONFIG = {
    **_DEFAULT_SKILL_FILE_WRITE,
    **(_config.get("skill_file_write") or {}),
}
_PERMISSIONS_LOCK = threading.RLock()


def get_limits() -> dict:
    """获取执行限制配置"""
    with _PERMISSIONS_LOCK:
        return _LIMITS.copy()


def get_user_limits(user_id: str) -> dict:
    """获取用户执行限制（支持 overrides）"""
    # 目前 limits 不支持按用户覆盖，后续可扩展
    return get_limits()


def get_skill_commands_config() -> dict:
    """获取 Skill 专用 CLI 白名单配置。"""
    with _PERMISSIONS_LOCK:
        allowlist = _SKILL_COMMANDS_CONFIG.get("allowlist") or []
        return {
            "enabled": bool(_SKILL_COMMANDS_CONFIG.get("enabled", False)),
            "allowlist": [str(item).strip() for item in allowlist if str(item).strip()],
        }


def get_skill_file_write_config() -> dict:
    """获取允许使用 Skill 专用文件写入工具的 Skill 白名单配置。"""
    with _PERMISSIONS_LOCK:
        allowlist = _SKILL_FILE_WRITE_CONFIG.get("allowlist") or []
        return {
            "enabled": bool(_SKILL_FILE_WRITE_CONFIG.get("enabled", False)),
            "allowlist": [str(item).strip() for item in allowlist if str(item).strip()],
        }


# ============================================
# 权限服务
# ============================================

class PermissionService:
    """
    权限服务 - 缓存 + 回源

    设计：
    - 用户权限分为默认权限 + 覆盖权限
    - 只有需要"额外权限"的人才需要配置
    - 权限变更后自动失效缓存
    """

    def __init__(self):
        self._cache: Dict[str, Dict[str, bool]] = {}  # user_id -> permissions
        self._cache_timestamp: Dict[str, float] = {}  # 兼容旧测试/调用方；mtime 缓存为主
        self._cache_mtime: float = 0.0  # permissions.yaml 上次加载时的 mtime
        self._config_path = Path(__file__).parent / "permissions.yaml"

    def _get_config_mtime(self) -> float:
        try:
            return self._config_path.stat().st_mtime
        except OSError:
            return 0.0

    def get_permissions(self, user_id: str) -> Dict[str, bool]:
        """
        获取用户权限（默认 + 覆盖）。
        用 permissions.yaml 的 mtime 作缓存 key，文件变更后所有节点下次请求自动感知。
        """
        with _PERMISSIONS_LOCK:
            if user_id in self._cache and user_id in self._cache_timestamp:
                return self._cache[user_id].copy()

            current_mtime = self._get_config_mtime()
            if current_mtime != self._cache_mtime:
                # 文件已变更（任意节点修改均可感知），清空缓存并重新加载全局配置
                self.reload()
                self._cache_mtime = current_mtime

            if user_id in self._cache:
                return self._cache[user_id].copy()

            perms = _DEFAULT_PERMISSIONS.copy()
            if user_id in _OVERRIDE_PERMISSIONS:
                perms.update(_OVERRIDE_PERMISSIONS[user_id])

            self._cache[user_id] = perms
            return perms.copy()

    def check(self, user_id: str, permission: str) -> bool:
        """
        检查用户是否有某权限

        Args:
            user_id: 用户 ID
            permission: 权限代码

        Returns:
            True 有权限，False 无权限
        """
        perms = self.get_permissions(user_id)
        return perms.get(permission, False)

    def invalidate(self, user_id: str):
        """权限变更时清除缓存"""
        with _PERMISSIONS_LOCK:
            self._cache.pop(user_id, None)
            self._cache_timestamp.pop(user_id, None)

    def reload(self):
        """重新加载配置文件"""
        global _config, _DEFAULT_PERMISSIONS, _OVERRIDE_PERMISSIONS, _LIMITS, _SKILL_COMMANDS_CONFIG, _SKILL_FILE_WRITE_CONFIG
        with _PERMISSIONS_LOCK:
            _config = _load_permissions_config()
            _DEFAULT_PERMISSIONS, _OVERRIDE_PERMISSIONS = _convert_config(_config)
            _LIMITS = {**_DEFAULT_LIMITS, **(_config.get("limits") or {})}
            _SKILL_COMMANDS_CONFIG = {
                **_DEFAULT_SKILL_COMMANDS,
                **(_config.get("skill_commands") or {}),
            }
            _SKILL_FILE_WRITE_CONFIG = {
                **_DEFAULT_SKILL_FILE_WRITE,
                **(_config.get("skill_file_write") or {}),
            }
            self._cache.clear()
            self._cache_timestamp.clear()


# 全局实例
_permission_service: Optional[PermissionService] = None


def get_permission_service() -> PermissionService:
    """获取全局权限服务"""
    global _permission_service
    with _PERMISSIONS_LOCK:
        if _permission_service is None:
            _permission_service = PermissionService()
        return _permission_service


# ============================================
# 路径校验器
# ============================================

class PathValidator:
    """
    路径白名单校验器 - 防止用户逃逸到其他用户目录

    规则：所有文件操作必须在用户自己的目录内
    用户目录格式：{USER_SPACE_BASE}/{prefix}/{user_id}/
    """

    def __init__(self, user_space_base: str):
        self.user_space_base = Path(user_space_base).resolve()

    def _get_user_dir(self, user_id: str) -> Path:
        """计算用户目录路径（前两位字母分目录）"""
        prefix = user_id[:2].upper()
        return self.user_space_base / prefix / user_id

    def validate(self, user_id: str, path: str) -> bool:
        """
        校验路径是否在用户目录下

        Args:
            user_id: 用户 ID
            path: 要访问的路径

        Returns:
            True 合法，False 非法
        """
        requested = Path(path).resolve()
        user_dir = self._get_user_dir(user_id).resolve()

        # 禁止逃逸用户目录
        try:
            requested.relative_to(user_dir)
            return True
        except ValueError:
            return False

    def get_allowed_dir(self, user_id: str) -> str:
        """获取用户允许操作的根目录"""
        return str(self._get_user_dir(user_id))

    def validate_and_get_path(self, user_id: str, path: str) -> tuple:
        """
        校验路径并返回规范化路径

        Args:
            user_id: 用户 ID
            path: 要访问的路径

        Returns:
            (is_valid, normalized_path, error_message)
        """
        if not self.validate(user_id, path):
            return False, None, "路径不在允许范围内"

        normalized = str(Path(path).resolve())
        return True, normalized, None
