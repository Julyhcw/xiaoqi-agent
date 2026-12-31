"""固定专家 Subagent 目录包加载器。

延续项目既有架构决策：
- 子 Agent 是预先配置好的固定专家角色，像 Skill 一样通过目录包扩展（subagents/<role>/AGENT.yaml + PROMPT.md），
  不通过修改核心代码或运行时动态自造角色；
- 严格受工具白名单、只读护栏、步数与超时预算约束，强禁嵌套委派与直接发卡；
- 当配置目录不存在或为空时返回空注册表，对主 AgentLoop 零开销、零影响。
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml

from core.logging_config import get_logger

logger = get_logger("subagent_loader")

_ROLE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# 任何 Subagent 都严禁持有的工具：防递归嵌套炸栈、防子 Agent 绕过主循环直接发卡或篡改主计划
FORBIDDEN_SUBAGENT_TOOLS = frozenset({
    "delegate_subagent",
    "emit_card",
    "update_plan",
})

# read_only=True 时强制剔除的写操作 / 命令执行 / 切 Skill 工具
WRITE_OR_EXEC_TOOLS = frozenset({
    "write_file",
    "delete_file",
    "exec_command",
    "skill_exec_command",
    "skill_write_file",
    "skill_mkdir",
    "save_memory",
    "save_user_config",
    "switch_skill",
})

DEFAULT_MAX_ITERATIONS = 6
HARD_MAX_ITERATIONS = 12
DEFAULT_MAX_TOOL_CALLS = 12
HARD_MAX_TOOL_CALLS = 30
DEFAULT_TIMEOUT_SECONDS = 60.0
HARD_MAX_TIMEOUT_SECONDS = 180.0


@dataclass(frozen=True)
class SubagentSpec:
    """经过白名单与预算护栏校验后的只读专家规格。"""

    name: str
    description: str
    prompt: str
    allowed_tools: Tuple[str, ...]
    allowed_skills: Tuple[str, ...] = ()
    read_only: bool = True
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    source_dir: str = ""


def _clamp_int(value, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _clamp_float(value, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _sanitize_tool_names(raw_tools, *, read_only: bool, role_name: str) -> Tuple[str, ...]:
    if not isinstance(raw_tools, list):
        return ()
    cleaned: List[str] = []
    seen = set()
    for item in raw_tools:
        tool_name = str(item or "").strip()
        if not tool_name or tool_name in seen:
            continue
        if tool_name in FORBIDDEN_SUBAGENT_TOOLS:
            logger.warning(
                f"SUBAGENT_FORBIDDEN_TOOL_STRIPPED role={role_name} tool={tool_name}"
            )
            continue
        if read_only and tool_name in WRITE_OR_EXEC_TOOLS:
            logger.warning(
                f"SUBAGENT_READ_ONLY_TOOL_STRIPPED role={role_name} tool={tool_name}"
            )
            continue
        seen.add(tool_name)
        cleaned.append(tool_name)
    return tuple(cleaned)


def _sanitize_skill_names(raw_skills) -> Tuple[str, ...]:
    if not isinstance(raw_skills, list):
        return ()
    cleaned: List[str] = []
    seen = set()
    for item in raw_skills:
        skill_name = str(item or "").strip()
        if skill_name and skill_name not in seen:
            seen.add(skill_name)
            cleaned.append(skill_name)
    return tuple(cleaned)


def load_subagent_spec(role_dir: Path, *, root_dir: Optional[Path] = None) -> Optional[SubagentSpec]:
    """校验并加载单个专家目录包（AGENT.yaml + PROMPT.md）。非法包返回 None。"""
    try:
        resolved_dir = role_dir.resolve()
        if root_dir is not None:
            resolved_root = root_dir.resolve()
            resolved_dir.relative_to(resolved_root)
    except (OSError, ValueError):
        logger.warning(f"SUBAGENT_DIR_ESCAPES_ROOT path={role_dir}")
        return None

    if not resolved_dir.is_dir():
        return None

    dir_name = role_dir.name
    if not _ROLE_NAME_RE.match(dir_name):
        logger.warning(f"SUBAGENT_INVALID_DIR_NAME dir={dir_name}")
        return None

    manifest_path = resolved_dir / "AGENT.yaml"
    if not manifest_path.is_file():
        manifest_path = resolved_dir / "AGENT.yml"
    prompt_path = resolved_dir / "PROMPT.md"
    if not manifest_path.is_file() or not prompt_path.is_file():
        logger.warning(f"SUBAGENT_PACKAGE_INCOMPLETE dir={dir_name}")
        return None

    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        prompt_text = prompt_path.read_text(encoding="utf-8").strip()
    except Exception as exc:
        logger.warning(f"SUBAGENT_LOAD_ERROR dir={dir_name} error={type(exc).__name__}: {exc}")
        return None

    if not isinstance(manifest, dict) or not prompt_text:
        logger.warning(f"SUBAGENT_INVALID_MANIFEST_OR_PROMPT dir={dir_name}")
        return None

    name = str(manifest.get("name") or "").strip()
    if not _ROLE_NAME_RE.match(name) or name != dir_name:
        logger.warning(f"SUBAGENT_NAME_MISMATCH dir={dir_name} manifest_name={name}")
        return None

    description = str(manifest.get("description") or "").strip()
    if not description:
        logger.warning(f"SUBAGENT_MISSING_DESCRIPTION role={name}")
        return None

    read_only_raw = manifest.get("read_only", True)
    read_only = bool(read_only_raw) if isinstance(read_only_raw, bool) else str(read_only_raw).strip().lower() != "false"

    allowed_tools = _sanitize_tool_names(manifest.get("allowed_tools") or [], read_only=read_only, role_name=name)
    allowed_skills = _sanitize_skill_names(manifest.get("allowed_skills") or [])
    max_iterations = _clamp_int(manifest.get("max_iterations"), DEFAULT_MAX_ITERATIONS, 1, HARD_MAX_ITERATIONS)
    max_tool_calls = _clamp_int(manifest.get("max_tool_calls"), DEFAULT_MAX_TOOL_CALLS, 1, HARD_MAX_TOOL_CALLS)
    timeout_seconds = _clamp_float(
        manifest.get("timeout_seconds"),
        DEFAULT_TIMEOUT_SECONDS,
        1.0,
        HARD_MAX_TIMEOUT_SECONDS,
    )

    return SubagentSpec(
        name=name,
        description=description[:300],
        prompt=prompt_text,
        allowed_tools=allowed_tools,
        allowed_skills=allowed_skills,
        read_only=read_only,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        timeout_seconds=timeout_seconds,
        source_dir=str(resolved_dir),
    )


class SubagentLoader:
    """带 mtime 签名缓存的固定专家 Subagent 目录包加载器。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[Tuple, Dict[str, SubagentSpec]]] = {}

    @staticmethod
    def _compute_signature(root: Path) -> Tuple:
        if not root.exists() or not root.is_dir():
            return ()
        entries = []
        try:
            for child in sorted(root.iterdir(), key=lambda p: p.name):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                for fname in ("AGENT.yaml", "AGENT.yml", "PROMPT.md"):
                    fpath = child / fname
                    if fpath.is_file():
                        st = fpath.stat()
                        entries.append((child.name, fname, st.st_mtime_ns, st.st_size))
        except OSError:
            return ()
        return tuple(entries)

    def load(self, subagents_dir: str, *, force: bool = False) -> Dict[str, SubagentSpec]:
        raw_dir = str(subagents_dir or "").strip()
        if not raw_dir:
            return {}
        root = Path(raw_dir)
        if not root.exists() or not root.is_dir():
            return {}

        cache_key = str(root.resolve())
        sig = self._compute_signature(root)
        with self._lock:
            cached = self._cache.get(cache_key)
            if not force and cached is not None and cached[0] == sig:
                return dict(cached[1])

        specs: Dict[str, SubagentSpec] = {}
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name.startswith("."):
                continue
            spec = load_subagent_spec(child, root_dir=root)
            if spec is not None:
                specs[spec.name] = spec

        with self._lock:
            self._cache[cache_key] = (sig, dict(specs))
        return specs

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()


def format_subagents_prompt(specs: Dict[str, SubagentSpec] | Iterable[SubagentSpec]) -> str:
    """格式化可用固定专家 Subagent 菜单，无角色时返回空字符串。"""
    items = list(specs.values()) if isinstance(specs, dict) else list(specs or [])
    if not items:
        return ""
    lines = [
        "## Available Subagents",
        "以下为预配置的固定专家子代理，仅在需要隔离上下文执行专项检索或分析时通过 `delegate_subagent` 委派：",
    ]
    for spec in sorted(items, key=lambda s: s.name):
        mode_tag = "[只读]" if spec.read_only else "[受控读写]"
        lines.append(f"- **{spec.name}** {mode_tag}: {spec.description}")
    return "\n".join(lines)


_subagent_loader: Optional[SubagentLoader] = None


def get_subagent_loader() -> SubagentLoader:
    global _subagent_loader
    if _subagent_loader is None:
        _subagent_loader = SubagentLoader()
    return _subagent_loader
