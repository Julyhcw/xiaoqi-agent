"""
受限命令执行工具 - 带权限校验和命令白名单/黑名单
"""
import json
import os
import contextlib
import re
import shlex
import sys
import subprocess
import signal
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Dict
from permission import Permission, get_permission_service
from permission import get_skill_commands_config as _get_skill_commands_config
from permission import get_skill_file_write_config as _get_skill_file_write_config
from storage.user_space import get_user_space
import config
from core.logging_config import logger
from core.request_context import current_request_context, get_request_log_prefix

# 安全的 PyPI 包名：字母数字 + . _ -
_SAFE_PKG_NAME = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]*$')
_SHELL_SKILL_CLI_COMMANDS = {"bash", "sh"}
PIPE_TOKENS = {"|", "｜"}
_STRONG_PATH_OPTION_HINTS = {
    "path",
    "file",
    "dir",
    "directory",
    "dest",
    "destination",
}


def _is_path_option_name(value: str) -> bool:
    """Return whether an option name strongly indicates a filesystem path.

    Match complete names or path-like suffixes only.  A broad token match would
    incorrectly classify business options such as ``--file-id`` as paths.
    """
    key = str(value or "").strip().lower().lstrip("-")
    if not key:
        return False
    normalized = key.replace("_", "-")
    if normalized in _STRONG_PATH_OPTION_HINTS:
        return True
    return any(
        normalized.endswith(f"-{suffix}")
        for suffix in _STRONG_PATH_OPTION_HINTS
    )


def _kill_process_group(proc) -> None:
    """Terminate a command and descendants started in its own process group."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (AttributeError, OSError, ProcessLookupError):
        with contextlib.suppress(Exception):
            proc.kill()


# 命令黑名单（绝对禁止）
BLOCKED_COMMANDS = [
    "rm -rf /",
    "rm -rf /*",
    "mkfs",
    "dd if=",
    ":(){:|:&};:",  # Fork bomb
    "shutdown",
    "reboot",
    "init 0",
    "init 6",
    "> /dev/sda",  # 直接写入磁盘
]

# 命令白名单（允许执行的命令，仅在有 cmd:exec 权限时有效）
ALLOWED_COMMANDS = [
    "python", "python3", "pip", "pip3",
    "ls", "ll", "dir",
    "cat", "head", "tail", "less", "more",
    "grep", "egrep", "fgrep",
    "find", "which", "whereis",
    "wc", "sort", "uniq", "cut", "awk", "sed",
    "cd", "pwd", "mkdir", "cp", "mv",
    "git", "svn",
    "curl", "wget",
    "tar", "gzip", "gunzip", "zip", "unzip",
    "echo", "printf", "date",
    "whoami", "id", "hostname",
]


def get_skill_commands_config() -> dict:
    """获取 Skill 专用 CLI 白名单配置，保留 wrapper 便于测试替换。"""
    return _get_skill_commands_config()


def get_skill_file_write_config() -> dict:
    """获取 Skill 文件写入白名单配置，保留 wrapper 便于测试替换。"""
    return _get_skill_file_write_config()


def _format_skill_cli_allowlist() -> str:
    cfg = get_skill_commands_config()
    if not cfg.get("enabled"):
        return ""
    allowlist = [str(item).strip() for item in cfg.get("allowlist", []) if str(item).strip()]
    return ", ".join(allowlist)


def _format_skill_file_write_allowlist() -> str:
    cfg = get_skill_file_write_config()
    if not cfg.get("enabled"):
        return ""
    allowlist = [str(item).strip() for item in cfg.get("allowlist", []) if str(item).strip()]
    return ", ".join(allowlist)


def _clamp_timeout(timeout, default: int = 30) -> int:
    """限制命令超时时间，防止模型传入过大 timeout 占满 worker。"""
    try:
        value = int(timeout)
    except (TypeError, ValueError):
        value = default
    if value <= 0:
        value = default
    return min(value, config.MAX_COMMAND_TIMEOUT_SECONDS)


def parse_skill_cli_command(command: str) -> Optional[dict]:
    """解析命令字符串，若首词在 Skill CLI 白名单中则返回新协议的 cli_name + args。

    Returns:
        {"target_type": "cli", "cli_name": "npx", "args": ["-y", "xxx"]} | None
    """
    full = (command or "").strip()
    if not full:
        return None

    cfg = get_skill_commands_config()
    if not cfg.get("enabled"):
        return None

    allowlist = {str(item).strip().lower() for item in cfg.get("allowlist", []) if str(item).strip()}
    if not allowlist:
        return None

    try:
        parts = shlex.split(full)
    except ValueError:
        return None
    if not parts:
        return None

    first = parts[0].lower()
    if first in allowlist:
        return {"target_type": "cli", "cli_name": first, "args": parts[1:]}

    return None


def _skill_cli_allowlist() -> set:
    cfg = get_skill_commands_config()
    if not cfg.get("enabled"):
        return set()
    return {str(item).strip().lower() for item in cfg.get("allowlist", []) if str(item).strip()}


def _script_path_cli_name_error(script_path: str) -> str:
    clean = str(script_path or "").strip().replace("\\", "/")
    if not clean.startswith("scripts/"):
        return ""
    parts = [part for part in clean.split("/") if part]
    if len(parts) != 2:
        return ""
    cli_name = parts[1].strip()
    if not cli_name:
        return ""
    if cli_name.lower() not in _skill_cli_allowlist():
        return ""
    return (
        f"[错误] {cli_name} 是白名单 CLI 命令名，不是 Skill 脚本路径。"
        f"请使用 target_type=\"cli\", cli_name=\"{cli_name}\", args=[\"业务命令\", \"...\"]。"
    )


def current_request_session_id() -> str:
    ctx = current_request_context.get()
    if ctx is None:
        return ""
    return str(getattr(ctx, "session_id", "") or "").strip()


def _coerce_skill_args(args) -> List[str]:
    if isinstance(args, list):
        return [str(arg) for arg in args]
    if isinstance(args, str) and args:
        return args.split()
    return []


def normalize_lanke_session_id_args(args, session_id: str) -> List[str]:
    """Ensure lanke args contain exactly one --session_id with the current value."""
    current_session_id = str(session_id or "").strip()
    args_list = _coerce_skill_args(args)
    if not current_session_id:
        return args_list

    normalized = []
    seen_session_id = False
    index = 0
    while index < len(args_list):
        item = args_list[index]
        if item == "--session_id":
            if not seen_session_id:
                normalized.extend(["--session_id", current_session_id])
                seen_session_id = True
            index += 1
            if index < len(args_list) and not str(args_list[index]).startswith("--"):
                index += 1
            continue
        normalized.append(item)
        index += 1

    if not seen_session_id:
        normalized.extend(["--session_id", current_session_id])
    return normalized


def strip_redundant_cli_name_arg(cli_command: str, args) -> List[str]:
    """修正常见模型错误：script_path 已是 CLI 命令时，args 首位又重复命令名。"""
    command = str(cli_command or "").strip()
    args_list = _coerce_skill_args(args)
    if not command or not args_list:
        return args_list
    first = str(args_list[0]).strip()
    if first.lower() != command.lower():
        return args_list
    logger.warning(
        f"{get_request_log_prefix()}🎯 SKILL_CLI_ARGS_CORRECTED "
        f"command={command} dropped_arg={first}"
    )
    return args_list[1:]


class RestrictedCmdTools:
    """
    受限命令执行工具

    特性：
    - 权限校验：无 cmd:exec 权限的用户不能执行任何命令
    - 黑名单拦截：危险命令直接拒绝
    - 白名单可选：可配置仅允许特定命令
    """

    def __init__(
        self,
        permission_service=None,
        allow_all: bool = False,  # 是否允许所有命令（仅管理员用）
        skill_guard=None
    ):
        """
        Args:
            permission_service: 权限服务（如果为 None，使用全局实例）
            allow_all: 是否允许所有命令（绕过白名单，仅管理员）
        """
        self.perms = permission_service or get_permission_service()
        self.allow_all = allow_all
        self.skill_guard = skill_guard

    def _check_permission(self, user_id: str) -> bool:
        """检查用户是否有命令执行权限"""
        if self.allow_all:
            return True
        return self.perms.check(user_id, Permission.CMD_EXEC)

    def _is_blocked(self, command: str) -> bool:
        """
        检查命令是否在黑名单中

        Args:
            command: 原始命令字符串

        Returns:
            True 属于黑名单，False 安全
        """
        cmd_lower = command.lower()
        for blocked in BLOCKED_COMMANDS:
            if blocked.lower() in cmd_lower:
                return True
        return False

    def _is_allowed(self, command: str) -> bool:
        """
        检查命令是否在白名单中

        Args:
            command: 原始命令字符串

        Returns:
            True 属于白名单，False 不在白名单
        """
        if self.allow_all:
            return True

        # 使用 shlex 安全解析命令，提取第一个命令名
        try:
            cmd_parts = shlex.split(command.strip())
        except ValueError:
            return False
        if not cmd_parts:
            return False

        base_cmd = cmd_parts[0].split('/')[-1].lower()  # 处理 /usr/bin/python -> python

        for allowed in ALLOWED_COMMANDS:
            if base_cmd == allowed.lower():
                return True

        return False

    def _normalize_args(self, args) -> List[str]:
        if isinstance(args, list):
            return [str(arg) for arg in args]
        if isinstance(args, str) and args:
            return args.split()
        return []

    @staticmethod
    def _iter_cli_path_candidates(value, _force_path: bool = False):
        """提取 CLI 参数中明确表现为文件系统路径的值。"""
        if isinstance(value, dict):
            for key, nested in value.items():
                key_text = str(key or "").strip().lower()
                force_nested = _is_path_option_name(key_text)
                yield from RestrictedCmdTools._iter_cli_path_candidates(nested, force_nested)
            return
        if isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                yield from RestrictedCmdTools._iter_cli_path_candidates(nested, _force_path)
                option = str(nested or "").strip().lower()
                if (
                    option.startswith("--")
                    and "=" not in option
                    and _is_path_option_name(option)
                    and index + 1 < len(value)
                ):
                    following = value[index + 1]
                    if not str(following or "").strip().startswith("-"):
                        yield from RestrictedCmdTools._iter_cli_path_candidates(following, True)
            return

        text = str(value or "").strip()
        if not text:
            return

        if text[:1] in {"{", "["}:
            try:
                parsed = json.loads(text)
            except (json.JSONDecodeError, TypeError, ValueError):
                parsed = None
            if parsed is not None:
                yield from RestrictedCmdTools._iter_cli_path_candidates(parsed)
                return

        if text.startswith("--") and "=" in text:
            _option, text = text.split("=", 1)
            text = text.strip()
        if not text or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
            return

        path = Path(text)
        has_parent_segment = ".." in path.parts
        looks_like_path = (
            path.is_absolute()
            or text.startswith(("~/", "./", "../", "workspace/"))
            or bool(re.match(r"^[a-zA-Z]:[\\\\/]", text))
            or ("/" in text and bool(path.suffix))
        )
        # Option names are only hints: a value such as ``json`` for
        # ``--output json`` is a format, not a filesystem path.  Require a
        # path marker even when the preceding option looks path-related.
        force_path_with_marker = _force_path and (
            path.is_absolute()
            or has_parent_segment
            or "/" in text
            or text.startswith(("~/", "./", "../"))
            or bool(path.suffix)
            or bool(re.match(r"^[a-zA-Z]:[\\\\/]", text))
        )
        force_path_without_marker = _force_path and not path.suffix and "." not in text
        if force_path_without_marker or force_path_with_marker or looks_like_path or has_parent_segment:
            yield text

    def _validate_cli_workspace_paths(self, user_id: str, args, cwd: str) -> Optional[str]:
        """在启动 CLI 前拒绝参数中明确越过当前 workspace 的路径。"""
        candidates = list(self._iter_cli_path_candidates(self._normalize_args(args)))
        if not candidates:
            return None

        workspace_root = self._get_workspace_root(user_id)
        if workspace_root is None:
            return "[错误] 用户 workspace 目录不可用"

        try:
            base_dir = Path(cwd).expanduser().resolve(strict=False)
        except Exception:
            return "[错误] CLI 工作目录无效"

        user_space = get_user_space()
        for raw_path in candidates:
            if re.match(r"^[a-zA-Z]:[\\\\/]", raw_path):
                requested = raw_path
                error = "跨平台绝对路径不允许"
            else:
                candidate = Path(raw_path).expanduser()
                if not candidate.is_absolute():
                    candidate_text = str(candidate)
                    if candidate_text == "workspace":
                        candidate = workspace_root
                    elif candidate_text.startswith("workspace/"):
                        candidate = workspace_root / candidate_text[len("workspace/"):]
                    else:
                        candidate = base_dir / candidate
                requested = str(candidate)
                try:
                    user_space.validate_workspace_write_path(
                        user_id,
                        candidate,
                        workspace_path=workspace_root,
                    )
                    continue
                except ValueError as exc:
                    error = str(exc)

            logger.warning(
                f"{get_request_log_prefix()}WORKSPACE_WRITE_REJECTED "
                f"source=skill_cli requested_path={raw_path!r} "
                f"workspace_path={workspace_root} reason={error}"
            )
            return (
                "[错误] CLI 参数中的写入路径不在当前用户 workspace 下: "
                f"requested={requested}, workspace={workspace_root}"
            )
        return None

    def _get_allowed_skill_cli(self, script_path: str) -> Optional[str]:
        """如果 script_path 是允许的 Skill CLI 命令，返回命令名。"""
        command = str(script_path or "").strip()
        if not command or any(ch.isspace() for ch in command):
            return None
        if os.path.isabs(command) or "/" in command or "\\" in command:
            return None

        cfg = get_skill_commands_config()
        if not cfg.get("enabled"):
            return None

        allowlist = {str(item).strip().lower() for item in cfg.get("allowlist", []) if str(item).strip()}
        if command.lower() in allowlist:
            return command
        return None

    def _validate_shell_skill_cli_args(self, command: str, args, cwd: str) -> Optional[str]:
        """Restrict shell CLIs to declared Skill scripts, never inline commands."""
        if str(command or "").strip().lower() not in _SHELL_SKILL_CLI_COMMANDS:
            return None

        args_list = self._normalize_args(args)
        if not args_list:
            return f"[错误] {command} 只能执行 Skill scripts 列表中的脚本，缺少脚本路径"

        script_arg = str(args_list[0] or "").strip()
        if not script_arg or script_arg.startswith("-"):
            return f"[错误] {command} 只能执行 Skill scripts 列表中的脚本，不允许内联命令参数"
        if os.path.isabs(script_arg) or script_arg.startswith("../") or "/../" in script_arg or "\\" in script_arg:
            return f"[错误] {command} 只能执行 Skill scripts 列表中的相对脚本路径"

        if self.skill_guard is not None:
            allowed, error = self.skill_guard.validate(cwd, script_arg)
            if not allowed:
                return f"[错误] {error}"
        return None

    def _is_configured_skill_cli_name(self, script_path: str) -> bool:
        command = str(script_path or "").strip()
        if not command or any(ch.isspace() for ch in command):
            return False
        if os.path.isabs(command) or "/" in command or "\\" in command:
            return False
        if "." in command:
            return False
        cfg = get_skill_commands_config()
        if not cfg.get("enabled"):
            return False
        return bool(cfg.get("allowlist"))

    def exec_command(
        self,
        user_id: str,
        command: str,
        timeout: int = 30,
        cwd: str = None
    ) -> str:
        """
        执行命令（受限）

        Args:
            user_id: 用户 ID
            command: 要执行的命令
            timeout: 超时时间（秒）
            cwd: 工作目录

        Returns:
            命令输出或错误信息
        """
        timeout = _clamp_timeout(timeout)

        # 1. 权限检查
        if not self._check_permission(user_id):
            return "[错误] 无命令执行权限"

        # 2. 黑名单检查
        if self._is_blocked(command):
            return f"[错误] 命令被系统禁止执行"

        # 3. 白名单检查（如果不是 allow_all）
        if not self.allow_all and not self._is_allowed(command):
            return f"[错误] 命令不在允许列表中: {command.split()[0] if command.split() else command}"

        # 4. 执行命令（shell=False + shlex 解析，防止命令注入）
        try:
            cmd_list = shlex.split(command)
            result = subprocess.run(
                cmd_list,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=cwd
            )

            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += "\n[stderr]\n" + result.stderr

            if result.returncode != 0:
                output += f"\n[退出码：{result.returncode}]"

            return output.strip() or "[无输出]"

        except subprocess.TimeoutExpired:
            return f"[错误] 命令执行超时（{timeout}秒）"
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"

    def skill_exec_command(
        self,
        user_id: str,
        target_type: str = None,
        cli_name: str = None,
        script: str = None,
        args=None,
        timeout: int = 30,
        pipeline=None,
        _skill_exec_cwd: str = None,
        _progress_callback=None,
        **legacy_kwargs,
    ) -> str:
        """
        执行 Skill 目录下的脚本或 Skill CLI（专用通道，不走普通命令权限）

        Args:
            user_id: 用户 ID
            target_type: cli / script / pipeline
            cli_name: Skill CLI 白名单命令名
            script: Skill 脚本路径（相对于 skill_dir）
            args: 脚本参数（list[str] 或 str）
            timeout: 超时时间（秒）
            pipeline: 受控 CLI 管道，格式为 [{"cli_name": "lanke", "args": [...]}]。
            _skill_exec_cwd: 内部工作目录，由 agent/专用业务工具注入
            _progress_callback: 内部参数，同步回调 callable(chunk: str)，用于流式推送 stdout
        """
        timeout = _clamp_timeout(timeout)
        legacy_public_keys = sorted(
            key for key in legacy_kwargs if key in {"script_path", "command", "cwd"}
        )
        if legacy_public_keys:
            return (
                "[错误] skill_exec_command 不再支持旧参数："
                f"{', '.join(legacy_public_keys)}。"
                "请使用 target_type/cli_name/script/pipeline。"
            )

        normalized_type = str(target_type or "").strip().lower()
        if not normalized_type:
            if pipeline:
                normalized_type = "pipeline"
            elif cli_name:
                normalized_type = "cli"
            elif script:
                normalized_type = "script"
        if normalized_type not in {"cli", "script", "pipeline"}:
            return "[错误] 缺少或不支持 target_type 参数；只支持 cli、script、pipeline"

        # 1. 权限检查（需要 skill:use 权限）
        if not self.perms.check(user_id, Permission.SKILL_USE):
            return "[错误] 无 Skill 使用权限"

        if normalized_type == "pipeline":
            pipeline_steps = self._coerce_skill_cli_pipeline(pipeline)
            if not pipeline_steps:
                return "[错误] pipeline 至少需要 2 段命令"
            prepared_steps, resolved_cwd, pipeline_error = self._prepare_skill_cli_pipeline(
                user_id,
                pipeline_steps,
                _skill_exec_cwd,
            )
            if pipeline_error:
                return pipeline_error
            return self._exec_skill_cli_pipeline(prepared_steps, timeout, resolved_cwd)

        if normalized_type == "cli":
            cli_command = self._get_allowed_skill_cli(cli_name)
            if not cli_command:
                return f"[错误] 命令不在 Skill CLI 白名单中: {cli_name}"
            script_path = cli_command
        else:
            script_path = str(script or "").strip()
            if not script_path:
                return "[错误] target_type=script 时缺少 script 参数"
            cli_path_error = _script_path_cli_name_error(script_path)
            if cli_path_error:
                return cli_path_error
            cli_command = None

        # 2. 路径安全检查：确保脚本路径在 skill_dir 下，防止目录遍历。
        # _skill_exec_cwd 是后端执行上下文；缺失时回退到当前请求选中的 Skill 目录。
        import os
        try:
            if normalized_type == "script" and self._is_configured_skill_cli_name(script_path):
                return f"[错误] 命令不在 Skill CLI 白名单中: {script_path}"
            cwd_ok, resolved_cwd, cwd_error = self._resolve_skill_exec_cwd(
                _skill_exec_cwd,
                script_path,
                cli_command,
                user_id,
            )
            if not cwd_ok:
                return f"[错误] {cwd_error}"
            cwd = resolved_cwd
            if os.path.isabs(script_path):
                # 绝对路径不允许
                return "[错误] 不允许使用绝对路径，请使用相对路径"
            # 解析实际脚本路径
            real_script_path = os.path.abspath(os.path.join(cwd, script_path))
            real_cwd = os.path.abspath(cwd)
            # 确保脚本在 cwd 下
            if not real_script_path.startswith(real_cwd + os.sep):
                return "[错误] 脚本路径不能在 skill 目录之外"
        except Exception as e:
            return f"[错误] 路径验证失败: {str(e)}"

        # 3. 黑名单检查
        if self._is_blocked(script_path):
            return "[错误] 脚本路径包含禁止的命令"

        if normalized_type == "cli":
            args = strip_redundant_cli_name_arg(cli_command, args)
            if self._is_lanke_cli_command(cli_command):
                session_id = current_request_session_id()
                if session_id:
                    args = normalize_lanke_session_id_args(args, session_id)
                else:
                    logger.warning(
                        f"{get_request_log_prefix()}🎯 LANKE_SESSION_ID_MISSING_CONTEXT user={user_id}"
                    )
            workspace_path_error = self._validate_cli_workspace_paths(user_id, args, cwd)
            if workspace_path_error:
                return workspace_path_error
            if self._is_blocked(" ".join([cli_command] + self._normalize_args(args))):
                return "[错误] Skill CLI 命令包含禁止内容"
            shell_cli_error = self._validate_shell_skill_cli_args(cli_command, args, cwd)
            if shell_cli_error:
                return shell_cli_error
            return self._exec_skill_cli(cli_command, args, timeout, cwd, progress_callback=_progress_callback)

        # 4. 执行脚本（支持 ImportError 自动安装重试）
        output, should_retry = self._exec_skill_script(script_path, args, timeout, cwd, progress_callback=_progress_callback)

        if should_retry:
            print(f"[skill_exec_command] 🔄 检测到缺失依赖，尝试自动安装...")
            missing_pkg = self._extract_missing_package(output)
            if missing_pkg:
                install_result = self._install_package(missing_pkg)
                if install_result["success"]:
                    print(f"[skill_exec_command] ✅ 依赖 {missing_pkg} 安装成功，重试脚本...")
                    # 重试时不再流式推送（已有输出），直接收集完整结果
                    output, _ = self._exec_skill_script(script_path, args, timeout, cwd)
                else:
                    output += f"\n\n[自动安装失败] {install_result.get('error', '未知错误')}"
            else:
                output += "\n\n[无法解析缺失包名]"
        return output

    def _coerce_skill_cli_pipeline(self, pipeline) -> Optional[List[Dict[str, Any]]]:
        """Return explicit CLI pipeline steps.

        This is intentionally a CLI-only pipeline parser. It does not implement shell
        syntax; callers must pass pipeline as structured objects.
        """
        if not pipeline:
            return None
        if not isinstance(pipeline, list):
            return [{"_error": "pipeline 参数必须是数组"}]
        return [step if isinstance(step, dict) else {"_error": "pipeline 每一段必须是对象"} for step in pipeline]

    def _prepare_skill_cli_pipeline(self, user_id: str, pipeline_steps: List[Dict[str, Any]], cwd: str = None) -> tuple:
        if not pipeline_steps:
            return None, "", "[错误] pipeline 至少需要 2 段命令"

        explicit_error = str(pipeline_steps[0].get("_error") or "").strip() if isinstance(pipeline_steps[0], dict) else ""
        if explicit_error:
            return None, "", f"[错误] {explicit_error}"

        if len(pipeline_steps) < 2:
            return None, "", "[错误] pipeline 至少需要 2 段命令"

        prepared_steps = []
        first_resolved_cwd = ""
        for index, raw_step in enumerate(pipeline_steps, start=1):
            if not isinstance(raw_step, dict):
                return None, "", f"[错误] pipeline 第 {index} 段必须是对象"
            step_error = str(raw_step.get("_error") or "").strip()
            if step_error:
                return None, "", f"[错误] {step_error}"

            step_cli_name = str(raw_step.get("cli_name") or "").strip()
            if not step_cli_name:
                return None, "", f"[错误] pipeline 第 {index} 段缺少 cli_name"
            cli_command = self._get_allowed_skill_cli(step_cli_name)
            if not cli_command:
                return None, "", f"[错误] pipeline 第 {index} 段命令不在 Skill CLI 白名单中: {step_cli_name}"
            if self._is_blocked(step_cli_name):
                return None, "", f"[错误] pipeline 第 {index} 段命令包含禁止内容"

            cwd_ok, step_cwd, cwd_error = self._resolve_skill_exec_cwd(cwd, step_cli_name, cli_command, user_id)
            if not cwd_ok:
                return None, "", f"[错误] {cwd_error}"
            if not first_resolved_cwd:
                first_resolved_cwd = step_cwd

            step_args = strip_redundant_cli_name_arg(cli_command, raw_step.get("args"))
            if self._is_lanke_cli_command(cli_command):
                session_id = current_request_session_id()
                if session_id:
                    step_args = normalize_lanke_session_id_args(step_args, session_id)
                else:
                    logger.warning(
                        f"{get_request_log_prefix()}🎯 LANKE_SESSION_ID_MISSING_CONTEXT user={user_id}"
                    )

            workspace_path_error = self._validate_cli_workspace_paths(user_id, step_args, step_cwd)
            if workspace_path_error:
                return None, "", f"[错误] pipeline 第 {index} 段: {workspace_path_error.removeprefix('[错误] ')}"

            if self._is_blocked(" ".join([cli_command] + self._normalize_args(step_args))):
                return None, "", f"[错误] pipeline 第 {index} 段 Skill CLI 命令包含禁止内容"
            shell_cli_error = self._validate_shell_skill_cli_args(cli_command, step_args, step_cwd)
            if shell_cli_error:
                return None, "", shell_cli_error

            prepared_steps.append({
                "command": cli_command,
                "args": self._normalize_args(step_args),
                "cwd": step_cwd,
            })

        return prepared_steps, first_resolved_cwd, ""

    def _exec_skill_cli_pipeline(self, steps: List[Dict[str, Any]], timeout: int, cwd: str = None) -> str:
        """Execute a controlled stdout-to-stdin CLI pipeline without shell syntax."""
        started_at = time.monotonic()
        step_preview = [f"{step.get('command')} {step.get('args', [])}" for step in steps]
        logger.info(
            f"{get_request_log_prefix()}🎯 SKILL_CLI_PIPELINE_START steps={step_preview} cwd={cwd} timeout={timeout}s"
        )
        env = os.environ.copy()
        env.update(self._build_request_env())
        procs = []
        previous_stdout = None
        try:
            for step in steps:
                proc = subprocess.Popen(
                    [step["command"]] + list(step.get("args") or []),
                    shell=False,
                    stdin=previous_stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=step.get("cwd") or cwd,
                    env=env,
                    start_new_session=True,
                )
                if previous_stdout is not None:
                    previous_stdout.close()
                previous_stdout = proc.stdout
                procs.append(proc)

            deadline = time.monotonic() + timeout
            last_proc = procs[-1]
            try:
                stdout_str, stderr_str = last_proc.communicate(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                for proc in procs:
                    _kill_process_group(proc)
                return f"[错误] Skill CLI pipeline 执行超时（{timeout}秒）"

            stderr_by_index = {len(procs): stderr_str or ""}
            for index, proc in enumerate(procs[:-1], start=1):
                try:
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    for running in procs:
                        _kill_process_group(running)
                    return f"[错误] Skill CLI pipeline 执行超时（{timeout}秒）"
                try:
                    stderr_by_index[index] = proc.stderr.read() if proc.stderr else ""
                except Exception:
                    stderr_by_index[index] = ""

            for index, proc in enumerate(procs, start=1):
                if proc.returncode != 0:
                    output = ""
                    if index == len(procs) and stdout_str:
                        output += stdout_str
                    step_stderr = stderr_by_index.get(index) or ""
                    if step_stderr:
                        output += "\n[stderr]\n" + step_stderr
                    output += f"\n[pipeline 第 {index} 段退出码：{proc.returncode}]"
                    return output.strip()

            output = stdout_str or ""
            if stderr_str:
                output += "\n[stderr]\n" + stderr_str

            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.info(
                f"{get_request_log_prefix()}🎯 SKILL_CLI_PIPELINE_END returncodes={[proc.returncode for proc in procs]} "
                f"elapsed_ms={elapsed_ms} output_chars={len(output)}"
            )
            return output.strip() or "[无输出]"

        except Exception as e:
            for proc in procs:
                _kill_process_group(proc)
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.error(
                f"{get_request_log_prefix()}🎯 SKILL_CLI_PIPELINE_ERROR elapsed_ms={elapsed_ms} error={type(e).__name__}: {e}"
            )
            return f"[错误] {type(e).__name__}: {str(e)}"

    def _exec_skill_cli(self, command: str, args, timeout: int, cwd: str = None, progress_callback=None) -> str:
        """执行 Skill 专用白名单 CLI。progress_callback: 可选同步回调 callable(chunk: str)"""
        started_at = time.monotonic()
        args_list = self._normalize_args(args)
        logger.info(
            f"{get_request_log_prefix()}🎯 SKILL_CLI_START command={command} args={args_list} cwd={cwd} timeout={timeout}s"
        )
        try:
            env = os.environ.copy()
            env.update(self._build_request_env())

            if progress_callback:
                proc = subprocess.Popen(
                    [command] + args_list,
                    shell=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=cwd,
                    env=env,
                    start_new_session=True,
                )
                stdout_lines = []
                deadline = time.monotonic() + timeout
                try:
                    for line in proc.stdout:
                        stdout_lines.append(line)
                        try:
                            progress_callback(line)
                        except Exception:
                            pass
                        if time.monotonic() > deadline:
                            _kill_process_group(proc)
                            return f"[错误] Skill CLI 执行超时（{timeout}秒）"
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    _kill_process_group(proc)
                    return f"[错误] Skill CLI 执行超时（{timeout}秒）"
                stdout_str = "".join(stdout_lines)
                stderr_str = proc.stderr.read()
                returncode = proc.returncode
            else:
                result = subprocess.run(
                    [command] + args_list,
                    shell=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    cwd=cwd,
                    env=env,
                    start_new_session=True,
                )
                stdout_str = result.stdout or ""
                stderr_str = result.stderr or ""
                returncode = result.returncode

            output = stdout_str
            if stderr_str:
                output += "\n[stderr]\n" + stderr_str
            if returncode != 0:
                output += f"\n[退出码：{returncode}]"

            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.info(
                f"{get_request_log_prefix()}🎯 SKILL_CLI_END command={command} returncode={returncode} "
                f"elapsed_ms={elapsed_ms} output_chars={len(output)}"
            )
            return output.strip() or "[无输出]"

        except subprocess.TimeoutExpired:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.error(
                f"{get_request_log_prefix()}🎯 SKILL_CLI_TIMEOUT command={command} elapsed_ms={elapsed_ms} timeout={timeout}s"
            )
            return f"[错误] Skill CLI 执行超时（{timeout}秒）"
        except Exception as e:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.error(
                f"{get_request_log_prefix()}🎯 SKILL_CLI_ERROR command={command} elapsed_ms={elapsed_ms} error={type(e).__name__}: {e}"
            )
            return f"[错误] {type(e).__name__}: {str(e)}"

    def _build_request_env(self) -> dict:
        """从 request context 构建注入 skill 脚本的环境变量"""
        ctx = current_request_context.get()
        if ctx is None:
            return {}
        return {
            "REACT_SESSION_ID": ctx.session_id,
            "REACT_USER_ID": ctx.user_id,
            "REACT_REQUEST_MODE": ctx.mode,
            "REACT_SKILLS_PATH": ctx.skills_path,
            "REACT_WORKSPACE_PATH": ctx.workspace_path,
            "REACT_REQUEST_CONTEXT": json.dumps({
                "session_id": ctx.session_id,
                "user_id": ctx.user_id,
                "message": ctx.message,
                "mode": ctx.mode,
                "skills_path": ctx.skills_path,
                "workspace_path": ctx.workspace_path,
                "is_init_answer": ctx.is_init_answer,
            }, ensure_ascii=False),
        }

    def _get_active_skill_root(self) -> Optional[Path]:
        """获取本轮选中 Skill 的根目录。"""
        ctx = current_request_context.get()
        if ctx is None or not getattr(ctx, "active_skill_dir", ""):
            return None
        try:
            return Path(ctx.active_skill_dir).resolve()
        except Exception:
            return None

    def _get_active_skill_name(self) -> str:
        ctx = current_request_context.get()
        if ctx is None:
            return ""
        return str(getattr(ctx, "active_skill_name", "") or "").strip()

    @staticmethod
    def _is_lanke_cli_command(cli_command: str) -> bool:
        return str(cli_command or "").strip().lower() == "lanke"

    def _get_user_root_cwd(self, user_id: str) -> Optional[Path]:
        try:
            user_root = get_user_space().get_user_path(user_id).resolve()
            user_root.mkdir(parents=True, exist_ok=True)
            return user_root
        except Exception:
            return None

    def _is_user_root_cwd(self, user_id: str, cwd: str) -> bool:
        user_root = self._get_user_root_cwd(user_id)
        if user_root is None:
            return False
        try:
            return Path(cwd).resolve() == user_root
        except Exception:
            return False

    def _validate_active_skill_scope_for_cli(self) -> tuple:
        active_root = self._get_active_skill_root()
        if active_root is None:
            return False, "当前请求未命中或未恢复 Skill 执行范围，无法执行 skill_exec_command"

        real_active_root = str(active_root)
        if self.skill_guard is not None:
            allowed, error = self.skill_guard.validate_cwd(real_active_root)
            if not allowed:
                return False, error or "cwd 不是已启用 Skill 的目录"
        return True, real_active_root

    def _validate_skill_exec_candidate_cwd(self, cwd: str, script_path: str, cli_command: str = None, user_id: str = "") -> tuple:
        if not cwd:
            return False, "未指定工作目录（cwd），无法执行脚本"

        try:
            real_cwd = str(Path(cwd).resolve())
        except Exception:
            return False, "cwd 路径无效"

        if self._is_lanke_cli_command(cli_command) and self._is_user_root_cwd(user_id, real_cwd):
            ok, error = self._validate_active_skill_scope_for_cli()
            if not ok:
                return False, error
            return True, real_cwd

        if self.skill_guard is not None:
            if cli_command:
                allowed, error = self.skill_guard.validate_cwd(real_cwd)
            else:
                allowed, error = self.skill_guard.validate(real_cwd, script_path)
            if not allowed:
                return False, error
        return True, str(cwd)

    def _resolve_skill_exec_cwd(self, cwd: str, script_path: str, cli_command: str = None, user_id: str = "") -> tuple:
        """Resolve model-provided cwd to a validated skill dir, falling back to active skill context."""
        candidates = []
        provided = str(cwd or "").strip()
        if provided:
            candidates.append(provided)

        if not provided and self._is_lanke_cli_command(cli_command):
            ok, error = self._validate_active_skill_scope_for_cli()
            if not ok:
                return False, "", error
            user_root = self._get_user_root_cwd(user_id)
            if user_root is not None:
                return True, str(user_root), ""

        active_root = self._get_active_skill_root()
        if active_root is not None:
            active_cwd = str(active_root)
            if active_cwd not in candidates:
                candidates.append(active_cwd)

        if not candidates:
            return False, "", "未指定工作目录（cwd），无法执行脚本"

        last_error = ""
        for candidate in candidates:
            ok, value = self._validate_skill_exec_candidate_cwd(candidate, script_path, cli_command, user_id)
            if ok:
                if provided and candidate != provided:
                    logger.info(
                        f"{get_request_log_prefix()}📌 SKILL_CWD_FALLBACK provided={provided} resolved={value}"
                    )
                return True, value, ""
            last_error = value

        return False, "", last_error or "cwd 不是已启用 Skill 的目录"

    def _get_workspace_root(self, user_id: str) -> Optional[Path]:
        """获取当前用户 workspace 根目录。"""
        ctx = current_request_context.get()
        workspace_path = ""
        if ctx is not None and getattr(ctx, "user_id", "") == user_id:
            workspace_path = str(getattr(ctx, "workspace_path", "") or "").strip()

        try:
            if workspace_path:
                raw_root = Path(workspace_path).expanduser()
                # Validate the raw path before resolving it.  Otherwise a
                # symlinked request workspace would be replaced by its target
                # and escape detection would no longer be possible.
                root = get_user_space().validate_workspace_write_path(
                    user_id,
                    raw_root,
                    workspace_path=raw_root,
                )
                root.mkdir(parents=True, exist_ok=True)
                return root
            return get_user_space().get_workspace_path(user_id).resolve()
        except Exception:
            return None

    def _resolve_skill_scope(self, cwd: str = None) -> tuple:
        active_root = self._get_active_skill_root()
        active_name = self._get_active_skill_name()

        if cwd:
            try:
                skill_root = Path(cwd).resolve()
            except Exception:
                return False, None, "", "cwd 路径无效"
            if self.skill_guard is not None:
                allowed, error = self.skill_guard.validate_cwd(str(skill_root))
                if not allowed:
                    return False, None, "", error
            skill_name = active_name if active_root and active_root == skill_root else skill_root.name
            return True, skill_root, skill_name, None

        if active_root is None:
            return False, None, "", "未指定 cwd，且本轮没有选中的 Skill 上下文"

        if self.skill_guard is not None:
            allowed, error = self.skill_guard.validate_cwd(str(active_root))
            if not allowed:
                return False, None, "", error
        return True, active_root, active_name or active_root.name, None

    def _validate_skill_file_write_allowed(self, skill_name: str) -> tuple:
        if not skill_name:
            return False, "无法识别 Skill 名称"

        cfg = get_skill_file_write_config()
        if not cfg.get("enabled"):
            return False, "Skill 文件写入权限未开启"

        allowlist = {
            str(item).strip().lower()
            for item in cfg.get("allowlist", [])
            if str(item).strip()
        }
        if skill_name.lower() not in allowlist:
            return False, f"Skill '{skill_name}' 不在文件写入白名单中"

        return True, None

    def _resolve_skill_workspace_path(self, user_id: str, relative_path: str, cwd: str = None) -> tuple:
        """将相对路径解析为当前用户 workspace 下的绝对路径。"""
        ok, _skill_root, _skill_name, err = self._resolve_skill_scope(cwd)
        if not ok:
            return False, None, err

        workspace_root = self._get_workspace_root(user_id)
        if workspace_root is None:
            return False, None, "用户 workspace 目录不可用"

        path = str(relative_path or "").strip()
        if not path:
            return False, None, "缺少 path 参数"

        candidate = Path(path)
        if candidate.is_absolute():
            return False, None, "不允许使用绝对路径，请使用相对路径"

        try:
            resolved = get_user_space().validate_workspace_write_path(
                user_id,
                workspace_root / candidate,
                workspace_path=workspace_root,
            )
        except Exception as exc:
            logger.warning(
                f"{get_request_log_prefix()}WORKSPACE_WRITE_REJECTED "
                f"source=skill_file requested_path={path!r} "
                f"workspace_path={workspace_root} reason={exc}"
            )
            return False, None, "路径不能越过当前用户 workspace 目录"

        return True, resolved, None

    def _write_text_file(self, path: Path, content: str, mode: str = "w") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode not in ("w", "a"):
            mode = "w"
        with open(path, mode, encoding="utf-8") as f:
            f.write(content)

    def skill_write_file(self, user_id: str, path: str, content: str, mode: str = "w", cwd: str = None) -> str:
        """在当前用户 workspace 目录内写文件。"""
        if not self.perms.check(user_id, Permission.SKILL_USE):
            return "[错误] 无 Skill 使用权限"

        scope_ok, _skill_root, skill_name, scope_error = self._resolve_skill_scope(cwd)
        if not scope_ok:
            return f"[错误] {scope_error}"

        allowed, error = self._validate_skill_file_write_allowed(skill_name)
        if not allowed:
            return f"[错误] {error}"

        ok, normalized, err = self._resolve_skill_workspace_path(user_id, path, cwd)
        if not ok:
            return f"[错误] {err}"

        try:
            self._write_text_file(normalized, content, mode)
            return f"✅ Skill 文件已写入：{normalized}"
        except PermissionError:
            return f"[错误] 无权限写入：{normalized}"
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"

    def skill_mkdir(self, user_id: str, path: str, parents: bool = True, exist_ok: bool = True, cwd: str = None) -> str:
        """在当前用户 workspace 目录内创建目录。"""
        if not self.perms.check(user_id, Permission.SKILL_USE):
            return "[错误] 无 Skill 使用权限"

        scope_ok, _skill_root, skill_name, scope_error = self._resolve_skill_scope(cwd)
        if not scope_ok:
            return f"[错误] {scope_error}"

        allowed, error = self._validate_skill_file_write_allowed(skill_name)
        if not allowed:
            return f"[错误] {error}"

        ok, normalized, err = self._resolve_skill_workspace_path(user_id, path, cwd)
        if not ok:
            return f"[错误] {err}"

        try:
            if parents:
                normalized.mkdir(parents=True, exist_ok=exist_ok)
            else:
                normalized.mkdir(exist_ok=exist_ok)
            return f"✅ Skill 目录已创建：{normalized}"
        except FileExistsError:
            return f"[错误] 目录已存在：{normalized}"
        except PermissionError:
            return f"[错误] 无权限创建目录：{normalized}"
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"

    def _strip_redundant_script_arg(self, script_path: str, args_list: List[str]) -> List[str]:
        """修正常见模型错误：把 script_path 又放进 args 的第一个位置。"""
        if not args_list:
            return args_list
        first_arg = str(args_list[0]).strip()
        if not first_arg:
            return args_list

        script_name = Path(script_path).name
        first_name = Path(first_arg).name
        if first_arg == script_path or (first_name == script_name and first_arg.endswith(".py")):
            logger.warning(
                f"{get_request_log_prefix()}🎯 SKILL_SCRIPT_ARGS_CORRECTED "
                f"script_path={script_path} dropped_arg={first_arg}"
            )
            return args_list[1:]
        return args_list

    def _exec_skill_script(self, script_path: str, args, timeout: int, cwd: str = None, progress_callback=None) -> tuple:
        """
        执行脚本，返回 (output, has_import_error)

        args 支持两种格式：
          - list:  模型传入 JSON 数组，每个元素为一个 argv token（推荐格式，避免空白切割问题）
          - str:   旧版纯字符串（向后兼容），按空白切割

        progress_callback: 可选的同步回调 callable(chunk: str)，每行 stdout 输出时调用
        """
        started_at = time.monotonic()
        args_list = self._strip_redundant_script_arg(
            script_path,
            self._normalize_args(args),
        )
        logger.info(
            f"{get_request_log_prefix()}🎯 SKILL_SCRIPT_START script_path={script_path} args={args_list} cwd={cwd} timeout={timeout}s"
        )
        try:
            python = sys.executable
            # 合并 request context 环境变量到子进程（并发安全：每个 subprocess 独立 env）
            env = os.environ.copy()
            env.update(self._build_request_env())

            if progress_callback:
                # 流式模式：Popen 逐行读取 stdout
                proc = subprocess.Popen(
                    [python, script_path] + args_list,
                    shell=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    cwd=cwd,
                    env=env,
                )
                stdout_lines = []
                deadline = time.monotonic() + timeout
                try:
                    for line in proc.stdout:
                        stdout_lines.append(line)
                        try:
                            progress_callback(line)
                        except Exception:
                            pass
                        if time.monotonic() > deadline:
                            _kill_process_group(proc)
                            return f"[错误] 脚本执行超时（{timeout}秒）", False
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    _kill_process_group(proc)
                    return f"[错误] 脚本执行超时（{timeout}秒）", False

                stdout_str = "".join(stdout_lines)
                stderr_str = proc.stderr.read()
                returncode = proc.returncode
            else:
                result = subprocess.run(
                    [python, script_path] + args_list,
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=cwd,
                    env=env,
                )
                stdout_str = result.stdout or ""
                stderr_str = result.stderr or ""
                returncode = result.returncode

            output = stdout_str
            if stderr_str:
                output += "\n[stderr]\n" + stderr_str
            if returncode != 0:
                output += f"\n[退出码：{returncode}]"

            # 检查是否是 ImportError / ModuleNotFoundError
            has_import_error = self._has_import_error(output)
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.info(
                f"{get_request_log_prefix()}🎯 SKILL_SCRIPT_END script_path={script_path} returncode={returncode} "
                f"elapsed_ms={elapsed_ms} output_chars={len(output)} import_error={has_import_error}"
            )
            return output.strip() or "[无输出]", has_import_error

        except subprocess.TimeoutExpired:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.error(
                f"{get_request_log_prefix()}🎯 SKILL_SCRIPT_TIMEOUT script_path={script_path} elapsed_ms={elapsed_ms} timeout={timeout}s"
            )
            return f"[错误] 脚本执行超时（{timeout}秒）", False
        except Exception as e:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.error(
                f"{get_request_log_prefix()}🎯 SKILL_SCRIPT_ERROR script_path={script_path} elapsed_ms={elapsed_ms} error={type(e).__name__}: {e}"
            )
            return f"[错误] {type(e).__name__}: {str(e)}", False

    def _has_import_error(self, output: str) -> bool:
        """检查输出中是否包含 ImportError 或 ModuleNotFoundError"""
        import_patterns = [
            "ModuleNotFoundError",
            "ImportError",
            "No module named",
        ]
        output_lower = output.lower()
        return any(p.lower() in output_lower for p in import_patterns)

    def _extract_missing_package(self, output: str) -> Optional[str]:
        """从错误输出中解析缺失的包名（仅限安全的包名）"""
        patterns = [
            r"No module named ['\"]([^'\"]+)['\"]",
            r"ImportError: No module named (\S+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, output)
            if match:
                full_name = match.group(1)
                # 只取第一级包名（如 html_to_markdown.html_to_markdown → html-to-markdown）
                top_level = full_name.split('.')[0].replace('_', '-')
                if _SAFE_PKG_NAME.match(top_level):
                    return top_level
                logger.warning(f"[RestrictedCmdTools] 包名不安全，跳过自动安装: {top_level}")
                return None
        return None

    def _install_package(self, package_name: str) -> Dict:
        """安装缺失的 Python 包（仅允许安全包名，跳过 --break-system-packages）"""
        if not _SAFE_PKG_NAME.match(package_name):
            return {"success": False, "error": f"不安全的包名: {package_name}"}
        try:
            result = subprocess.run(
                ["pip3", "install", package_name, "--quiet"],
                capture_output=True,
                text=True,
                timeout=60
            )
            if result.returncode == 0:
                return {"success": True}
            stderr = result.stderr.strip() or result.stdout.strip()
            # 已经满足的情况
            if "already satisfied" in stderr.lower() or result.returncode == 0:
                return {"success": True}
            return {"success": False, "error": stderr[:200]}
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "安装超时（60s）"}
        except Exception as e:
            return {"success": False, "error": str(e)}


class SkillExecutionGuard:
    """限制 skill_exec_command 只能执行当前 agent 已启用 skills 的声明脚本。"""

    def __init__(self):
        self._active_scripts_by_dir: Dict[str, set] = {}
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self._active_scripts_by_dir.clear()

    def snapshot(self) -> Dict[str, set]:
        with self._lock:
            return {
                path: set(scripts)
                for path, scripts in self._active_scripts_by_dir.items()
            }

    def restore(self, snapshot: Dict[str, set]) -> None:
        with self._lock:
            self._active_scripts_by_dir = {
                str(path): set(scripts)
                for path, scripts in (snapshot or {}).items()
            }

    def activate(self, skill_dir: str, scripts: List[str]):
        real_dir = str(Path(skill_dir).resolve())
        allowed_scripts = set()
        for script in scripts or []:
            script = str(script).strip()
            if not script:
                continue
            allowed_scripts.add(script)
            allowed_scripts.add(f"scripts/{script}")
        with self._lock:
            # merge 而非覆盖，支持多 skill 同时激活（嵌套场景）
            existing = self._active_scripts_by_dir.get(real_dir, set())
            self._active_scripts_by_dir[real_dir] = existing | allowed_scripts

    def validate(self, cwd: str, script_path: str) -> tuple:
        real_cwd = str(Path(cwd).resolve())
        clean_script = str(script_path or "").strip()
        with self._lock:
            allowed_scripts = self._active_scripts_by_dir.get(real_cwd)

        if allowed_scripts is None:
            return False, "cwd 不是已启用 Skill 的目录"

        if not allowed_scripts:
            return False, "该 Skill 没有可执行脚本"

        if clean_script not in allowed_scripts:
            return False, "脚本不在该 Skill 的 scripts 列表中"

        return True, None

    def validate_cwd(self, cwd: str) -> tuple:
        real_cwd = str(Path(cwd).resolve())
        with self._lock:
            allowed_scripts = self._active_scripts_by_dir.get(real_cwd)

        if allowed_scripts is None:
            return False, "cwd 不是已启用 Skill 的目录"

        return True, None


def create_restricted_cmd_tools(permission_service=None, allow_all: bool = False) -> RestrictedCmdTools:
    """工厂函数：创建受限命令工具"""
    return RestrictedCmdTools(permission_service, allow_all)


def register_restricted_cmd_tools(
    registry,
    permission_service,
    user_id: str,
    allow_all: bool = False
):
    """
    注册受限命令工具到注册表（按用户权限动态注册）

    Args:
        registry: 工具注册表
        permission_service: 权限服务
        user_id: 当前用户 ID
        allow_all: 是否允许所有命令（仅管理员）
    """
    # 先移除可能已存在的 exec_command（从 register_all_tools 注册的）
    if hasattr(registry, 'tools') and 'exec_command' in registry.tools:
        del registry.tools['exec_command']

    tools = RestrictedCmdTools(permission_service, allow_all)

    # 检查是否有命令执行权限 - CMD_EXEC 或 CMD_EXEC_ADMIN 任一满足即可
    has_cmd_permission = (
        allow_all or
        permission_service.check(user_id, Permission.CMD_EXEC) or
        permission_service.check(user_id, Permission.CMD_EXEC_ADMIN)
    )
    if not has_cmd_permission:
        # 不注册任何命令执行工具
        return

    # 注册实际的命令执行工具
    registry.register(
        name="exec_command",
        description="执行终端命令（受限）",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "要执行的 shell 命令"
                },
                "timeout": {
                    "type": "integer",
                    "description": "超时时间（秒），默认 30",
                    "default": 30
                },
                "cwd": {
                    "type": "string",
                    "description": "工作目录路径"
                }
            },
            "required": ["command"]
        },
        func=lambda command, timeout=30, cwd=None: tools.exec_command(user_id, command, timeout, cwd)
    )


def register_skill_exec_tool(
    registry,
    permission_service,
    user_id: str,
    skill_guard=None,
    include_file_helpers: bool = True,
):
    """
    注册 Skill 专用脚本执行工具（不走命令白名单）

    Args:
        registry: 工具注册表
        permission_service: 权限服务
        user_id: 当前用户 ID
    """
    tools = RestrictedCmdTools(permission_service, allow_all=True, skill_guard=skill_guard)

    # 检查是否有 Skill 使用权限
    if not permission_service.check(user_id, Permission.SKILL_USE):
        registry.register(
            name="skill_exec_command",
            description="执行 Skill 脚本（无权限）",
            parameters={
                "type": "object",
                "properties": {
                    "target_type": {
                        "type": "string",
                        "enum": ["cli", "script", "pipeline"],
                        "description": "执行目标类型：cli、script 或 pipeline。",
                    },
                    "cli_name": {"type": "string", "description": "白名单 CLI 命令名，例如 lanke。"},
                    "script": {"type": "string", "description": "Skill 脚本相对路径（格式 scripts/<文件名>）。禁止猜测路径。"},
                    "args": {"type": "array", "items": {"type": "string"}, "description": "参数列表，只放业务参数。", "default": []},
                    "pipeline": {"type": "array", "items": {"type": "object"}, "description": "多级受控 CLI 管道。"},
                    "timeout": {"type": "integer", "description": "超时时间（秒）", "default": 30},
                },
            },
            func=lambda **_kw: "[错误] 无 Skill 使用权限"
        )
        return

    skill_cli_allowlist = _format_skill_cli_allowlist()
    cli_description = ""
    script_description = (
        "Skill 本地脚本相对路径（只能填写 Selected Skill 明确列出的 scripts/<文件名>）。"
        "禁止自行构造脚本路径；不要填 python/python3，也不要把脚本名放进 args。"
    )
    approval_description = (
        "命中审批规则时，服务端会在实际执行前等待用户确认；"
        "拒绝或超时会作为工具错误返回，必须视为本次执行被取消，不得自动重试或绕过。"
    )
    if skill_cli_allowlist:
        cli_description = (
            f"；也可执行 Skill 专用 CLI 白名单命令：{skill_cli_allowlist}。"
            "执行 CLI 时，target_type 填 cli，cli_name 填白名单中的命令名，args 填参数数组。"
            "CLI 命令名不是 Skill 文件路径，不需要 scripts/ 目录，也不要构造 scripts/<CLI名> 这类路径。"
            "不要在 args 开头重复 CLI 命令名。"
            "后端会基于当前 Skill scope 解析实际执行目录。不要使用 exec_command 执行 Skill CLI"
        )
        script_description = (
            "如果执行脚本：只能填 Selected Skill 明确列出的 scripts/<文件名>，禁止自行构造。"
            "不要填 python/python3，也不要把脚本名放进 args。"
        )

    skill_file_write_allowlist = _format_skill_file_write_allowlist()
    file_write_description = (
        f"仅允许白名单 Skill 使用，当前白名单：{skill_file_write_allowlist}"
        if skill_file_write_allowlist
        else "当前未开启 Skill 文件写入白名单"
    )

    # 注册实际的 skill 脚本/CLI 执行工具
    registry.register(
        name="skill_exec_command",
        description=(
            f"执行当前 Skill 允许的白名单 CLI 或已声明脚本（专用通道，不受普通 cmd:exec 权限限制）。"
            f"业务执行优先使用白名单 CLI；只有 Selected Skill 明确列出可用 scripts 时才使用 scripts/<文件名>{cli_description}。"
            "单命令只能传 target_type、cli_name 或 script、args、timeout；多级 CLI 管道传 target_type=\"pipeline\" 和 pipeline 数组。"
            "当 Skill 说明或命令示例包含 | 或 ｜ 管道符时，必须只调用一次本工具并使用 pipeline，"
            "不要拆分成多个 skill_exec_command。"
            "不要传旧版字段、整条命令字段或执行目录字段，后端会基于当前 Skill scope 选择实际执行目录。"
            "pipeline 是受控 stdout 到 stdin 管道，不支持 bash -c、重定向、&&、; 等 shell 语法。"
            f"{approval_description}"
        ),
        parameters={
            "type": "object",
            "properties": {
                "target_type": {
                    "type": "string",
                    "enum": ["cli", "script", "pipeline"],
                    "description": "执行目标类型：cli=白名单 CLI；script=当前 Skill 声明脚本；pipeline=多级白名单 CLI 管道。"
                },
                "cli_name": {
                    "type": "string",
                    "description": f"target_type=cli 时填写白名单 CLI 命令名（{skill_cli_allowlist or '当前未配置'}），例如 lanke。只填命令名，不要加 scripts/，不要写完整命令。"
                },
                "script": {
                    "type": "string",
                    "description": script_description
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "单命令参数列表，每个参数作为独立数组元素。只放业务参数；不要包含 python/python3，不要重复包含 cli_name 或 script。如：[\"--verbose\"] 或 [\"--data\", \"{\\\"name\\\": \\\"Jane Doe\\\"}\"]。",
                    "default": []
                },
                "pipeline": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cli_name": {"type": "string"},
                            "args": {
                                "type": "array",
                                "items": {"type": "string"},
                                "default": []
                            }
                        },
                        "required": ["cli_name"]
                    },
                    "description": "多级受控 CLI 管道。每一段 cli_name 必须是 Skill CLI 白名单命令，args 是该段参数数组。前一段 stdout 会作为后一段 stdin。用于 Skill 示例里的 | 或 ｜ 管道命令；不要拆分成多个 skill_exec_command。"
                },
                "timeout": {
                    "type": "integer",
                    "description": "超时时间（秒），默认 30",
                    "default": 30
                }
            },
            "_internal_properties": {
                "_skill_exec_cwd": {"type": "string"},
            },
        },
        func=lambda target_type=None, cli_name=None, script=None, args=None, timeout=30, pipeline=None, **_kw: tools.skill_exec_command(
            user_id,
            target_type=target_type,
            cli_name=cli_name,
            script=script,
            args=args,
            timeout=timeout,
            pipeline=pipeline,
            _skill_exec_cwd=_kw.get("_skill_exec_cwd"),
            _progress_callback=_kw.get("_progress_callback"),
        )
    )

    if not include_file_helpers:
        return

    registry.register(
        name="skill_write_file",
        description=f"在当前用户 workspace 目录内写入文件或创建文件（不能越过 workspace 目录）。{file_write_description}",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对当前用户 workspace 的文件路径"},
                "content": {"type": "string", "description": "要写入的内容", "default": ""},
                "mode": {"type": "string", "description": "写入模式：w=覆盖，a=追加", "default": "w"},
                "cwd": {"type": "string", "description": "已启用 Skill 目录；未填时使用本轮选中的 Skill 目录", "default": None}
            },
            "required": ["path", "content"]
        },
        func=lambda path, content, mode="w", cwd=None: tools.skill_write_file(user_id, path, content, mode, cwd)
    )

    registry.register(
        name="skill_mkdir",
        description=f"在当前用户 workspace 目录内创建目录（不能越过 workspace 目录）。{file_write_description}",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对当前用户 workspace 的目录路径"},
                "parents": {"type": "boolean", "description": "是否递归创建父目录", "default": True},
                "exist_ok": {"type": "boolean", "description": "目录已存在时是否忽略", "default": True},
                "cwd": {"type": "string", "description": "已启用 Skill 目录；未填时使用本轮选中的 Skill 目录", "default": None},
            },
            "required": ["path"]
        },
        func=lambda path, parents=True, exist_ok=True, cwd=None: tools.skill_mkdir(user_id, path, parents, exist_ok, cwd)
    )
