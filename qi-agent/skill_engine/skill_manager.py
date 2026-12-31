"""
Skill Manager - 三级延迟加载架构
基于 Gemini CLI 设计，针对 react-agent-server 优化（无需用户确认）
增强版：LRU 缓存 + Skills 依赖管理
"""
import os
import re
import time
import copy
from pathlib import Path

from storage.user_space import get_user_space
from storage.skill_experience import get_experience_manager
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
from collections import OrderedDict
import asyncio
import threading
import yaml

import config
from core.text_encoding import decode_text_bytes, is_probably_binary, read_text_file


SKILL_EXECUTION_MODES = {"legacy", "schema_only", "schema_and_raw", "raw_only"}
_CROSS_SKILL_TARGET_MAX_LENGTH = 100
_CROSS_SKILL_QUESTION_MAX_LENGTH = 500

# 进程级兼容 catalog。生产角色作用域会把最终共享目录作为 skills_path
# 直接扫描，避免单一 GLOBAL_SKILLS_PATH 跨渠道串用。
_global_catalog: Dict[str, "Skill"] = {}
_global_catalog_path = ""
_global_catalog_signature = ""
_global_catalog_checked_at = 0.0
_global_catalog_lock = threading.Lock()
_global_catalog_async_lock: Optional[asyncio.Lock] = None


class LRUCache:
    """
    简单的 LRU 缓存实现（无需外部依赖）

    特性：
    - 最大容量限制
    - 最近最少使用淘汰
    - 线程安全（使用 threading.Lock，兼容同步/异步上下文）
    """

    def __init__(self, maxsize: int = 100):
        self.maxsize = maxsize
        self._cache: OrderedDict = OrderedDict()
        self._lock = threading.Lock()  # 统一用 threading.Lock，同步/异步上下文均安全

    def get(self, key: str, default=None):
        """获取值，如果存在则移到末尾（最近使用）"""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return default

    def put(self, key: str, value):
        """放入缓存，如果已满则淘汰最老的"""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self.maxsize:
                    # 淘汰最老的（最前面的）
                    self._cache.popitem(last=False)
            self._cache[key] = value
    
    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._cache

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    def clear(self):
        """清空缓存"""
        with self._lock:
            self._cache.clear()

    def keys(self):
        with self._lock:
            return list(self._cache.keys())


@dataclass
class Skill:
    """Skill 元数据（Level 1 - 始终加载）"""
    name: str
    description: str
    location: str  # SKILL.md 路径
    user_id: str = ""
    is_active: bool = False
    is_builtin: bool = False
    # 懒加载字段（Level 2 - 准备后加载）
    body: Optional[str] = None
    scripts: List[str] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    assets: List[str] = field(default_factory=list)

    # 依赖管理
    depends_on: List[str] = field(default_factory=list)  # 依赖的技能列表

    # 本地路由触发词
    triggers: List[str] = field(default_factory=list)

    # 输出模式：strict=原样输出 | guided=按步骤说明 | ""=自由发挥
    output_mode: str = ""

    # 执行工具暴露策略；未配置时保持历史行为。
    execution_mode: str = "legacy"
    execution_mode_error: str = ""
    # Skill 级副作用声明；仅接受 execution.side_effect 的布尔值。
    side_effect: bool = False

    # 允许仅基于用户输入/Skill 说明直接返回文本；默认仍要求原有工具校验。
    allow_no_tool_response: bool = False

    # Skill 的预置推荐问题；提供 target_skill 时用于双 Skill 定向互荐，
    # 不提供时在该 Skill 被选为推荐目标时替代模型生成的问题。
    cross_skill_recommendations: List[Dict] = field(default_factory=list)
    cross_skill_recommendations_configured: bool = False
    cross_skill_recommendations_error: str = ""

    # Skill 来源：user（用户目录）或 global（共享只读目录）。
    # 同名 Skill 只保留一个最终来源，不做文件级合并。
    source: str = "user"

    def to_dict(self) -> Dict:
        """转换为字典（用于调试）"""
        return {
            "name": self.name,
            "description": self.description,
            "location": self.location,
            "is_active": self.is_active,
            "is_builtin": self.is_builtin,
            "source": self.source,
            "scripts": self.scripts,
            "references": self.references,
            "assets": self.assets,
            "triggers": self.triggers,
            "execution_mode": self.execution_mode,
            "execution_mode_error": self.execution_mode_error,
            "side_effect": self.side_effect,
            "allow_no_tool_response": self.allow_no_tool_response,
            "cross_skill_recommendations": copy.deepcopy(self.cross_skill_recommendations),
            "cross_skill_recommendations_configured": self.cross_skill_recommendations_configured,
            "cross_skill_recommendations_error": self.cross_skill_recommendations_error,
        }


class SkillManager:
    """
    Skill 管理器 - 支持三级延迟加载

    Level 1: 会话启动时仅加载 metadata (name + description)
    Level 2: 准备时加载 SKILL.md body
    Level 3: 按需加载 references/ 文件

    用户隔离：每个用户独立的 SkillManager 实例

    增强特性：
    - LRU 缓存：防止内存泄漏
    - 依赖管理：自动加载依赖的技能
    - skills_path 追踪：支持热重载和路径变化检测
    - 线程安全：discover_skills 操作加锁保护
    """

    def __init__(
        self,
        user_id: str,
        skills_path: str = None,
        global_skills_path: str = None,
        *,
        use_legacy_global: bool = True,
    ):
        self.user_id = user_id
        self.skills_path = skills_path  # 追踪当前 skills 路径，支持热重载
        self.use_legacy_global = bool(use_legacy_global)
        if not self.use_legacy_global:
            self.global_skills_path = ""
        elif global_skills_path is not None:
            self.global_skills_path = str(global_skills_path).strip()
        else:
            self.global_skills_path = str(
                getattr(config, "GLOBAL_SKILLS_PATH", "") or ""
            ).strip()
        self.skills: Dict[str, Skill] = {}
        self.active_skills: set = set()
        self._discover_lock: Optional[asyncio.Lock] = None  # 懒初始化，避免在 sync 上下文中创建
        self._disabled_skills: Set[str] = set()  # 禁用的 skills
        self._discovered = False  # 标记是否已完成 discover（即使 skills 为空也设为 True）
        self._skills_signature: Optional[str] = None  # 轻量目录签名，用于感知运行中新增/修改/删除 skill
        self._last_signature_check_at = 0.0
        self._signature_ttl_hits = 0
        self._signature_check_count = 0
        self._full_discovery_count = 0
        self._last_signature_check_ms = 0
        self._requirements_install_cache: Dict[str, str] = {}  # requirements.txt 路径 -> mtime/size 签名
        self._requirements_install_lock: Optional[asyncio.Lock] = None

        # LRU 缓存（防止内存泄漏）
        self._body_cache = LRUCache(maxsize=100)  # 最多缓存 100 个 body
        self._reference_cache = LRUCache(maxsize=500)  # 最多缓存 500 个 references

        # 兼容旧接口
        self.body_cache = {}
        self.loaded_references = {}

    def set_disabled_skills(self, disabled_skills: List[str]):
        """设置禁用的 skills 列表（全局禁用）"""
        self._disabled_skills = set(disabled_skills)
        print(f"[SkillManager] 🚫 已禁用 {len(self._disabled_skills)} 个 skills: {disabled_skills}")

    def get_disabled_skills(self) -> Set[str]:
        """获取当前禁用的 skills 列表"""
        return self._disabled_skills.copy()

    def filter_skills(self, skills: List[Skill] = None, exclude_disabled: bool = True) -> List[Skill]:
        """过滤 skills 列表

        Args:
            skills: 要过滤的列表，None 时使用所有 skills
            exclude_disabled: 是否排除禁用的 skills

        Returns:
            过滤后的 skills 列表
        """
        if skills is None:
            skills = list(self.skills.values())

        if exclude_disabled:
            skills = [s for s in skills if s.name not in self._disabled_skills]

        return skills
    
    def _get_body_cache_key(self, skill_md_path: str) -> str:
        """生成 body 缓存 key"""
        return skill_md_path

    def _get_reference_cache_key(self, skill_name: str, ref_name: str) -> str:
        """生成 reference 缓存 key"""
        return f"{skill_name}/{ref_name}"

    async def _async_read_file(self, path: str) -> str:
        """异步读取文件（在线程池中执行，避免阻塞事件循环）"""
        return await asyncio.to_thread(self._sync_read_file, path)

    def _sync_read_file(self, path: str) -> str:
        """同步读取文件（供线程池调用）"""
        return read_text_file(Path(path)).text

    async def _async_scan_directory(self, dir_path: Path) -> List[str]:
        """异步扫描目录（在线程池中执行）"""
        return await asyncio.to_thread(self._scan_directory, dir_path)

    async def _build_skills_signature(self, skills_path: str) -> str:
        """构建轻量目录签名，只 stat SKILL.md 和资源文件名/mtime，不读取完整 body。"""
        return await asyncio.to_thread(self._build_skills_signature_sync, Path(skills_path))

    def _build_skills_signature_sync(self, skills_dir: Path) -> str:
        if not skills_dir.exists() or not skills_dir.is_dir():
            return "missing"

        parts = []
        for entry in sorted(skills_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith('.') or entry.name == 'README.md':
                continue

            skill_md = entry / "SKILL.md"
            if skill_md.exists() and skill_md.is_file():
                stat = skill_md.stat()
                parts.append(f"{entry.name}/SKILL.md:{stat.st_mtime_ns}:{stat.st_size}")
            else:
                parts.append(f"{entry.name}/SKILL.md:missing")

            for schema_name in (
                "tool_schema.yaml",
                "tool_schema.yml",
                "card_schema.yaml",
                "card_schema.yml",
            ):
                schema_file = entry / schema_name
                if schema_file.exists() and schema_file.is_file():
                    stat = schema_file.stat()
                    parts.append(f"{entry.name}/{schema_name}:{stat.st_mtime_ns}:{stat.st_size}")
                else:
                    parts.append(f"{entry.name}/{schema_name}:missing")

            for resource_dir_name in ("scripts", "references", "assets"):
                resource_dir = entry / resource_dir_name
                if not resource_dir.exists() or not resource_dir.is_dir():
                    parts.append(f"{entry.name}/{resource_dir_name}:missing")
                    continue
                for resource in sorted(resource_dir.rglob("*"), key=lambda p: p.relative_to(resource_dir).as_posix()):
                    if resource.is_file():
                        stat = resource.stat()
                        resource_name = resource.relative_to(resource_dir).as_posix()
                        parts.append(
                            f"{entry.name}/{resource_dir_name}/{resource_name}:{stat.st_mtime_ns}:{stat.st_size}"
                        )

        return "|".join(parts)

    @staticmethod
    def _clone_skill(skill: Skill, user_id: str = "") -> Skill:
        """复制 metadata 快照，确保全局 catalog 不被单个用户请求修改。"""
        cloned = copy.deepcopy(skill)
        if user_id:
            cloned.user_id = user_id
        return cloned

    def _configured_global_skills_path(self, override: str = None) -> str:
        """返回服务端配置的全局目录；客户端不能通过请求参数覆盖它。"""
        if not self.use_legacy_global:
            return ""
        value = override if override is not None else getattr(config, "GLOBAL_SKILLS_PATH", "")
        raw = str(value or "").strip()
        if not raw:
            return ""
        try:
            global_path = Path(raw).expanduser().resolve()
            user_base = Path(getattr(config, "USER_SPACE_BASE", "")).expanduser().resolve()
            if global_path == user_base or user_base in global_path.parents:
                print(
                    f"[SkillManager] ❌ 拒绝将用户空间内部目录作为全局 Skills: {global_path}"
                )
                return ""
            return str(global_path)
        except Exception:
            print(f"[SkillManager] ❌ 全局 Skills 路径无效: {raw}")
            return ""

    async def _get_global_skills_snapshot(self, global_skills_path: str, force: bool = False) -> tuple:
        """获取进程级全局 Skill metadata 快照。

        返回 ``(skills_by_name, signature)``。catalog 在 TTL 内直接复用，TTL 到期
        才重新 stat/解析 NAS；强制 reload 会立即刷新。
        """
        global _global_catalog_async_lock, _global_catalog_path, _global_catalog_signature, _global_catalog_checked_at
        if not global_skills_path:
            return {}, "disabled"

        if _global_catalog_async_lock is None:
            _global_catalog_async_lock = asyncio.Lock()

        async with _global_catalog_async_lock:
            now = time.monotonic()
            discovery_ttl = max(
                0.0,
                float(getattr(config, "SKILL_DISCOVERY_SIGNATURE_TTL_SECONDS", 30) or 0),
            )
            with _global_catalog_lock:
                cached_path = _global_catalog_path
                cached_checked_at = _global_catalog_checked_at
                cached_skills = dict(_global_catalog)
                cached_signature = _global_catalog_signature

            if (
                not force
                and cached_path == global_skills_path
                and cached_checked_at > 0
                and discovery_ttl > 0
                and now - cached_checked_at < discovery_ttl
            ):
                return {
                    name: self._clone_skill(skill, self.user_id)
                    for name, skill in cached_skills.items()
                }, cached_signature

            signature = await self._build_skills_signature(global_skills_path)
            if not force:
                with _global_catalog_lock:
                    if (
                        _global_catalog_path == global_skills_path
                        and _global_catalog_signature == signature
                        and _global_catalog_checked_at > 0
                    ):
                        _global_catalog_checked_at = now
                        cached_skills = dict(_global_catalog)
                        return {
                            name: self._clone_skill(skill, self.user_id)
                            for name, skill in cached_skills.items()
                        }, signature

            discovered: Dict[str, Skill] = {}
            global_dir = Path(global_skills_path)
            if global_dir.exists() and global_dir.is_dir():
                entries = await asyncio.to_thread(lambda: list(global_dir.iterdir()))
                for entry in entries:
                    if not entry.is_dir() or entry.name.startswith('.') or entry.name == 'README.md':
                        continue
                    skill_md = entry / "SKILL.md"
                    if not await asyncio.to_thread(skill_md.is_file):
                        continue
                    skill = await self._parse_skill_metadata(str(skill_md))
                    if skill is None:
                        # 全局目录中的坏包不应阻止其他 Skill，但要记录日志。
                        print(f"[SkillManager] ⚠️ 跳过无效全局 Skill: {entry}")
                        continue
                    skill.source = "global"
                    discovered[skill.name] = skill

            with _global_catalog_lock:
                _global_catalog.clear()
                _global_catalog.update(discovered)
                _global_catalog_path = global_skills_path
                _global_catalog_signature = signature
                _global_catalog_checked_at = time.monotonic()

            return {
                name: self._clone_skill(skill, self.user_id)
                for name, skill in discovered.items()
            }, signature
    
    async def discover_skills(
        self,
        skills_path: str,
        force: bool = False,
        global_skills_path: str = None,
    ) -> List[Skill]:
        """
        发现技能（仅加载 metadata - Level 1）

        Args:
            skills_path: 用户 Skills 目录路径
            force: 是否强制重新发现（忽略缓存）
            global_skills_path: 仅供服务端内部使用的全局只读目录；不接受客户端值

        Returns:
            发现的 Skill 列表
        """
        if self._discover_lock is None:
            self._discover_lock = asyncio.Lock()
        async with self._discover_lock:
            now = time.monotonic()
            skills_path = str(skills_path or "").strip()
            configured_global_path = self._configured_global_skills_path(global_skills_path)
            same_path = (
                skills_path == self.skills_path
                and configured_global_path == self.global_skills_path
            )
            discovery_ttl = max(
                0.0,
                float(getattr(config, "SKILL_DISCOVERY_SIGNATURE_TTL_SECONDS", 30) or 0),
            )

            # A warm manager can serve its in-memory snapshot without touching NAS.
            # The per-manager lock makes concurrent requests share the same snapshot.
            if (
                not force
                and same_path
                and self._discovered
                and discovery_ttl > 0
                and self._last_signature_check_at > 0
                and now - self._last_signature_check_at < discovery_ttl
            ):
                self._signature_ttl_hits += 1
                return list(self.skills.values())

            current_signature = None
            if not force:
                signature_started_at = time.monotonic()
                local_signature = (
                    await self._build_skills_signature(skills_path)
                    if skills_path
                    else "disabled"
                )
                # 全局目录通过进程级 catalog 复用；这里只在 catalog TTL 到期时
                # 触发一次 NAS signature 检查。
                _, global_signature = (
                    await self._get_global_skills_snapshot(
                        configured_global_path,
                        force=False,
                    )
                    if self.use_legacy_global
                    else ({}, "disabled")
                )
                current_signature = (
                    f"scope:{'legacy' if self.use_legacy_global else 'single'}"
                    f"|user:{local_signature}|global:{global_signature}"
                    f"|global_path:{configured_global_path}"
                )
                self._signature_check_count += 1
                self._last_signature_check_ms = int(
                    (time.monotonic() - signature_started_at) * 1000
                )

            # 如果路径和目录签名都没变且已 discover 过，跳过
            if not force and same_path and self._discovered:
                if current_signature == self._skills_signature:
                    self._last_signature_check_at = time.monotonic()
                    print(f"[SkillManager] ℹ️ Skills 路径和签名未变化，使用缓存的 {len(self.skills)} 个 skills")
                    return list(self.skills.values())
                print(f"[SkillManager] 🔄 Skills 目录签名变化，重新扫描（当前缓存 {len(self.skills)} 个）")

            # 路径变了、强制刷新或目录签名变化，清空旧数据
            if self._discovered:
                print(f"[SkillManager] 🔄 清空旧 Skills 数据（{len(self.skills)} 个）")
                self.skills.clear()
                self.active_skills.clear()
                self._discovered = False
                self.clear_cache()

            self.skills_path = skills_path
            self.global_skills_path = configured_global_path

            # 新作用域模式只扫描调用方传入的最终目录；旧兼容模式继续保留
            # “用户目录优先、单一全局目录回退”的历史行为。
            global_skills, global_signature = ({}, "disabled")
            if self.use_legacy_global:
                global_skills, global_signature = await self._get_global_skills_snapshot(
                    configured_global_path,
                    force=force,
                )
            user_skills: Dict[str, Skill] = {}
            blocked_global_names: Set[str] = set()
            skills_dir = Path(skills_path) if skills_path else None
            entries = []
            if skills_dir is not None and await asyncio.to_thread(skills_dir.is_dir):
                print(f"[SkillManager] 🔍 扫描用户 Skills: {skills_path}")
                entries = await asyncio.to_thread(lambda: list(skills_dir.iterdir()))
                print(f"[SkillManager] DEBUG: 用户目录内容共 {len(entries)} 项: {[e.name for e in entries]}")
            elif skills_path:
                print(f"[SkillManager] ❌ 用户 Skills 目录不存在：{skills_path}")

            for entry in entries:
                if not entry.is_dir() or entry.name.startswith('.') or entry.name == 'README.md':
                    continue

                skill_md = entry / "SKILL.md"
                if not await asyncio.to_thread(skill_md.is_file):
                    continue

                skill = await self._parse_skill_metadata(str(skill_md))
                if skill is None:
                    # 用户目录中已有同名包但内容损坏时，不静默回退到全局版本，
                    # 避免用户以为正在运行自己的 Skill。
                    blocked_global_names.add(entry.name)
                    print(f"[SkillManager] ⚠️ 用户 Skill 无效，屏蔽同名全局 Skill: {entry.name}")
                    continue
                skill.user_id = self.user_id
                skill.source = "user"
                if skill.name in user_skills:
                    print(f"[SkillManager] ⚠️ 用户目录存在重复 Skill 名称，后者覆盖前者: {skill.name}")
                user_skills[skill.name] = skill
                print(f"[SkillManager] ✅ 发现用户 Skill: {skill.name}")

            if self.use_legacy_global:
                effective_skills = dict(global_skills)
                for blocked_name in blocked_global_names:
                    effective_skills.pop(blocked_name, None)
                effective_skills.update(user_skills)
            else:
                effective_skills = user_skills
                for skill in effective_skills.values():
                    skill.source = "shared" if str(skills_path).strip() != str(
                        get_user_space().get_skills_path(self.user_id)
                    ).strip() else "user"
            self.skills = effective_skills

            print(
                f"[SkillManager] 📦 共发现 {len(self.skills)} 个有效 skills "
                f"（当前目录 {len(user_skills)}，兼容全局 {len(global_skills)}）"
            )
            if current_signature is None:
                signature_started_at = time.monotonic()
                local_signature = (
                    await self._build_skills_signature(skills_path)
                    if skills_path
                    else "disabled"
                )
                current_signature = (
                    f"scope:{'legacy' if self.use_legacy_global else 'single'}"
                    f"|user:{local_signature}|global:{global_signature}"
                    f"|global_path:{configured_global_path}"
                )
                self._signature_check_count += 1
                self._last_signature_check_ms = int(
                    (time.monotonic() - signature_started_at) * 1000
                )
            self._skills_signature = current_signature
            self._discovered = True
            self._full_discovery_count += 1
            self._last_signature_check_at = time.monotonic()
            return list(self.skills.values())

    async def _parse_skill_metadata(self, skill_md_path: str) -> Optional[Skill]:
        """仅解析 SKILL.md 的 frontmatter（Level 1）"""
        try:
            # 异步读取文件，避免阻塞事件循环
            content = await self._async_read_file(skill_md_path)

            # 兼容 UTF-8 BOM
            if content.startswith("\ufeff"):
                content = content[1:]

            # 提取 YAML frontmatter
            match = re.match(r'^---\s*\n(.*?)\n---\s*\n', content, re.DOTALL)
            if not match:
                print(f"[SkillManager] 无效的 SKILL.md 格式：{skill_md_path}")
                return None

            yaml_content = match.group(1)

            # 尝试 YAML 解析
            metadata = None
            try:
                metadata = yaml.safe_load(yaml_content)
            except yaml.YAMLError as e:
                print(f"[SkillManager] ⚠️ YAML 解析失败，尝试正则提取: {e}")

            # 如果 YAML 解析失败或缺少必需字段，尝试正则提取
            if not metadata or 'name' not in metadata or 'description' not in metadata:
                name_match = re.search(r'^name:\s*(.+)$', yaml_content, re.MULTILINE)
                desc_match = re.search(r'^description:\s*(.+)$', yaml_content, re.MULTILINE)

                if name_match and desc_match:
                    print(f"[SkillManager] 🔧 使用正则提取 metadata")
                    metadata = {
                        'name': name_match.group(1).strip(),
                        'description': desc_match.group(1).strip()
                    }
                else:
                    print(f"[SkillManager] 缺少必需字段 (name/description): {skill_md_path}")
                    return None

            # 异步扫描资源目录（不加载内容），避免阻塞事件循环
            skill_dir = Path(skill_md_path).parent
            scripts = await self._async_scan_directory(skill_dir / 'scripts')
            references = await self._async_scan_directory(skill_dir / 'references')
            assets = await self._async_scan_directory(skill_dir / 'assets')

            is_builtin = 'builtin' in str(skill_md_path).lower()

            # 解析依赖列表
            provider_metadata = metadata.get('metadata', {})
            if not isinstance(provider_metadata, dict):
                provider_metadata = {}
            qwenpaw_metadata = provider_metadata.get('qwenpaw', {})
            if not isinstance(qwenpaw_metadata, dict):
                qwenpaw_metadata = {}

            depends_on = metadata.get('depends_on', qwenpaw_metadata.get('depends_on', []))
            if isinstance(depends_on, str):
                depends_on = [d.strip() for d in depends_on.split(',') if d.strip()]

            # 解析本地路由触发词
            triggers = metadata.get('triggers', qwenpaw_metadata.get('triggers', []))
            if isinstance(triggers, str):
                triggers = [t.strip() for t in triggers.split(',') if t.strip()]
            elif not isinstance(triggers, list):
                triggers = []
            triggers = [str(t).strip() for t in triggers if str(t).strip()]

            output_mode = metadata.get('output_mode', qwenpaw_metadata.get('output_mode', ''))
            allow_no_tool_response = metadata.get(
                'allow_no_tool_response',
                qwenpaw_metadata.get('allow_no_tool_response', False),
            )
            if not isinstance(allow_no_tool_response, bool):
                allow_no_tool_response = False
            cross_skill_configured = False
            cross_skill_raw = None
            if 'cross_skill_recommendations' in metadata:
                cross_skill_configured = True
                cross_skill_raw = metadata.get('cross_skill_recommendations')
            elif 'cross_skill_recommendations' in qwenpaw_metadata:
                cross_skill_configured = True
                cross_skill_raw = qwenpaw_metadata.get('cross_skill_recommendations')
            (
                cross_skill_recommendations,
                cross_skill_recommendations_error,
            ) = self._normalize_cross_skill_recommendations(
                cross_skill_raw,
                configured=cross_skill_configured,
            )
            execution_mode = "legacy"
            execution_mode_error = ""
            side_effect = False
            execution_config = metadata.get("execution")
            if execution_config is not None:
                if not isinstance(execution_config, dict):
                    execution_mode = "invalid"
                    execution_mode_error = "execution 必须是对象"
                else:
                    configured_side_effect = execution_config.get("side_effect")
                    if isinstance(configured_side_effect, bool):
                        side_effect = configured_side_effect
                    configured_mode = str(execution_config.get("mode") or "").strip().lower()
                    if configured_mode:
                        if configured_mode in SKILL_EXECUTION_MODES:
                            execution_mode = configured_mode
                        else:
                            execution_mode = "invalid"
                            execution_mode_error = (
                                f"不支持的 execution.mode: {configured_mode}；"
                                f"只允许: {', '.join(sorted(SKILL_EXECUTION_MODES))}"
                            )

            return Skill(
                name=metadata['name'],
                description=metadata['description'],
                location=str(skill_md_path),
                scripts=scripts,
                references=references,
                assets=assets,
                is_builtin=is_builtin,
                depends_on=depends_on,
                triggers=triggers,
                output_mode=output_mode,
                execution_mode=execution_mode,
                execution_mode_error=execution_mode_error,
                side_effect=side_effect,
                allow_no_tool_response=allow_no_tool_response,
                cross_skill_recommendations=cross_skill_recommendations,
                cross_skill_recommendations_configured=cross_skill_configured,
                cross_skill_recommendations_error=cross_skill_recommendations_error,
            )

        except Exception as e:
            print(f"[SkillManager] 解析 SKILL.md 失败：{skill_md_path} - {e}")
            return None

    @staticmethod
    def _normalize_cross_skill_recommendations(value, *, configured: bool) -> tuple[List[Dict], str]:
        """Validate a single directed pair or a question bank for this Skill."""
        if not configured:
            return [], ""
        if isinstance(value, dict):
            entry = value
        elif isinstance(value, list):
            if len(value) != 1:
                return [], "cross_skill_recommendations 必须恰好配置一个目标或问题集"
            entry = value[0]
        else:
            return [], "cross_skill_recommendations 必须是一个对象或单对象数组"
        if not isinstance(entry, dict):
            return [], "cross_skill_recommendations 条目必须是对象"
        target_is_configured = "target_skill" in entry
        target_skill = entry.get("target_skill", "")
        questions = entry.get("questions")
        if target_is_configured and (
            not isinstance(target_skill, str)
            or not target_skill.strip()
            or len(target_skill.strip()) > _CROSS_SKILL_TARGET_MAX_LENGTH
        ):
            return [], "cross_skill_recommendations.target_skill 无效"
        if not isinstance(questions, list) or not questions:
            if not target_is_configured:
                return [{"target_skill": "", "questions": []}], (
                    "cross_skill_recommendations.questions 必须是非空数组"
                )
            return [], "cross_skill_recommendations.questions 必须是非空数组"

        normalized_questions = []
        seen = set()
        for question in questions:
            if (
                not isinstance(question, str)
                or not question.strip()
                or len(question.strip()) > _CROSS_SKILL_QUESTION_MAX_LENGTH
                or any(ord(char) < 32 or ord(char) == 127 for char in question)
            ):
                if not target_is_configured:
                    return [{"target_skill": "", "questions": []}], (
                        "cross_skill_recommendations.questions 包含无效问题"
                    )
                return [], "cross_skill_recommendations.questions 包含无效问题"
            normalized = re.sub(r"\s+", " ", question).strip().casefold()
            if normalized in seen:
                if not target_is_configured:
                    return [{"target_skill": "", "questions": []}], (
                        "cross_skill_recommendations.questions 不能重复"
                    )
                return [], "cross_skill_recommendations.questions 不能重复"
            seen.add(normalized)
            normalized_questions.append(question.strip())

        return [{
            "target_skill": target_skill.strip() if target_is_configured else "",
            "questions": normalized_questions,
        }], ""
    
    _EXTRA_RESOURCE_DIRS = frozenset({
        "examples",
        "reference",
        "themes",
        "templates",
        "docs",
        "prompts",
        "schemas",
        "cards",
    })
    _EXTRA_VIEWABLE_EXTENSIONS = frozenset({
        ".md", ".markdown", ".txt", ".yaml", ".yml", ".json",
        ".toml", ".xml", ".html", ".css", ".csv", ".tsv",
        ".py", ".sh", ".js", ".ts", ".sql",
    })
    _ROOT_DOC_EXTENSIONS = frozenset({
        ".md", ".markdown", ".txt", ".yaml", ".yml", ".json",
    })
    _CORE_MANIFEST_FILES = frozenset({
        "SKILL.md",
        "tool_schema.yaml",
        "tool_schema.yml",
        "card_schema.yaml",
        "card_schema.yml",
    })
    _BLOCKED_RESOURCE_DIR_NAMES = frozenset({
        "__pycache__", "node_modules", "venv", ".venv",
    })
    _BLOCKED_SECRET_FILE_RE = re.compile(
        r"(?:^|[._-])(?:env|secret|secrets|credential|credentials|password|token|private[_-]?key)(?:[._-]|$)",
        re.IGNORECASE,
    )

    def _is_safe_extra_resource(self, skill_root: Path, file_path: Path, allowed_extensions: frozenset) -> Optional[str]:
        if not file_path.is_file():
            return None
        try:
            resolved = file_path.resolve()
            rel = resolved.relative_to(skill_root)
        except Exception:
            return None
        parts = rel.parts
        if not parts:
            return None
        if any(part.startswith(".") or part in self._BLOCKED_RESOURCE_DIR_NAMES for part in parts):
            return None
        if file_path.suffix.lower() not in allowed_extensions:
            return None
        if self._BLOCKED_SECRET_FILE_RE.search(file_path.stem):
            return None
        return rel.as_posix()

    def _scan_extra_viewable_files(self, skill_root: Path) -> List[str]:
        """扫描 Agent Skills 常见辅助文档目录（examples/reference/themes/docs 等）与根目录安全说明文档。"""
        discovered: List[str] = []
        seen: Set[str] = set()
        if not skill_root.exists() or not skill_root.is_dir():
            return discovered

        for entry in sorted(skill_root.iterdir(), key=lambda p: p.name):
            if entry.is_file() and entry.name not in self._CORE_MANIFEST_FILES:
                rel = self._is_safe_extra_resource(skill_root, entry, self._ROOT_DOC_EXTENSIONS)
                if rel and rel not in seen:
                    seen.add(rel)
                    discovered.append(rel)

        for dirname in sorted(self._EXTRA_RESOURCE_DIRS):
            subdir = skill_root / dirname
            if not subdir.exists() or not subdir.is_dir():
                continue
            for entry in sorted(subdir.rglob("*"), key=lambda p: p.relative_to(skill_root).as_posix()):
                rel = self._is_safe_extra_resource(skill_root, entry, self._EXTRA_VIEWABLE_EXTENSIONS)
                if rel and rel not in seen:
                    seen.add(rel)
                    discovered.append(rel)

        return discovered

    def _scan_directory(self, dir_path: Path) -> List[str]:
        """扫描目录中的文件列表"""
        if not dir_path.exists() or not dir_path.is_dir():
            return []

        return [
            f.relative_to(dir_path).as_posix()
            for f in sorted(dir_path.rglob("*"), key=lambda p: p.relative_to(dir_path).as_posix())
            if f.is_file()
        ]

    def _refresh_skill_resources(self, skill: Skill) -> None:
        """刷新当前 Skill 资源清单，避免运行中新文件被旧快照误拦截。"""
        skill_root = Path(skill.location).parent
        skill.scripts = self._scan_directory(skill_root / "scripts")
        skill.references = self._scan_directory(skill_root / "references")
        skill.assets = self._scan_directory(skill_root / "assets")
    
    def get_skill(self, name: str) -> Optional[Skill]:
        """获取 Skill（Level 1 metadata）"""
        return self.skills.get(name)
    
    def get_all_skills(self) -> List[Skill]:
        """获取所有 Skills（Level 1 metadata）"""
        return list(self.skills.values())

    @staticmethod
    def _strip_frontmatter_body(content: str) -> str:
        """移除 SKILL.md frontmatter，只保留正文。"""
        if content.startswith("\ufeff"):
            content = content[1:]
        match = re.match(r'^---\s*\n(.*?)\n---\s*\n(.*)', content, re.DOTALL)
        return match.group(2) if match else content

    def list_skills(self) -> List[Dict]:
        """返回可暴露给模型的轻量 Skill 菜单。"""
        return [
            {
                "name": skill.name,
                "description": skill.description,
                "triggers": skill.triggers,
                "is_active": self.is_skill_active(skill.name),
                "source": skill.source,
                "cross_skill_recommendations": copy.deepcopy(skill.cross_skill_recommendations),
                "cross_skill_recommendations_configured": skill.cross_skill_recommendations_configured,
                "cross_skill_recommendations_error": skill.cross_skill_recommendations_error,
            }
            for skill in self.get_all_skills()
        ]

    def view_skill(self, name: str, file_path: str = None) -> Dict:
        """安全查看 Skill 详情或 Skill 目录内的指定文件。"""
        skill = self.get_skill(name)
        if not skill:
            return self._make_error_response(
                error_type="skill_not_found",
                error=f"Skill '{name}' not found",
                available_skills=list(self.skills.keys()),
                retryable=False,
            )

        skill_root = Path(skill.location).parent.resolve()
        self._refresh_skill_resources(skill)
        extra_files = self._scan_extra_viewable_files(skill_root)
        linked_files = (
            [f"scripts/{item}" for item in skill.scripts]
            + [f"references/{item}" for item in skill.references]
            + [f"assets/{item}" for item in skill.assets]
            + extra_files
        )
        readable_files = {
            *self._CORE_MANIFEST_FILES,
            *linked_files,
        }

        if file_path:
            raw_path = str(file_path or "").strip()
            candidate = Path(raw_path)
            if not raw_path:
                return {
                    "success": False,
                    "error_type": "invalid_file_path",
                    "error": "file_path 不能为空",
                    "retryable": False,
                }
            if candidate.is_absolute():
                return {
                    "success": False,
                    "error_type": "invalid_file_path",
                    "error": "file_path 必须是相对 Skill 目录的路径",
                    "retryable": False,
                }

            try:
                target = (skill_root / candidate).resolve()
                normalized_path = target.relative_to(skill_root).as_posix()
            except Exception:
                return {
                    "success": False,
                    "error_type": "path_escape",
                    "error": "file_path 不能越过当前 Skill 目录",
                    "retryable": False,
                }
            if normalized_path not in readable_files:
                return {
                    "success": False,
                    "error_type": "file_not_allowed",
                    "error": "file_path 不在当前 Skill 声明的可读资源清单中",
                    "available_files": sorted(readable_files),
                    "retryable": False,
                }

            if not target.is_file():
                return {
                    "success": False,
                    "error_type": "file_not_found",
                    "error": f"文件不存在: {raw_path}",
                    "available_files": linked_files,
                    "retryable": False,
                }

            raw_bytes = target.read_bytes()
            if is_probably_binary(raw_bytes):
                return {
                    "success": False,
                    "error_type": "binary_file",
                    "error": "该文件不是文本文件，skill_view 不返回二进制内容",
                    "file": raw_path,
                    "file_type": target.suffix,
                    "retryable": False,
                }
            decoded = decode_text_bytes(raw_bytes)
            content = decoded.text

            return {
                "success": True,
                "name": skill.name,
                "file": raw_path,
                "file_type": target.suffix,
                "encoding": decoded.encoding,
                "encoding_had_errors": decoded.had_errors,
                "content": content,
            }

        raw_content = read_text_file(Path(skill.location)).text

        body = self._strip_frontmatter_body(raw_content)

        return {
            "success": True,
            "name": skill.name,
            "description": skill.description,
            "triggers": skill.triggers,
            "output_mode": skill.output_mode,
            "execution_mode": skill.execution_mode,
            "execution_mode_error": skill.execution_mode_error,
            "side_effect": skill.side_effect,
            "allow_no_tool_response": skill.allow_no_tool_response,
            "source": skill.source,
            "cross_skill_recommendations": copy.deepcopy(skill.cross_skill_recommendations),
            "cross_skill_recommendations_configured": skill.cross_skill_recommendations_configured,
            "cross_skill_recommendations_error": skill.cross_skill_recommendations_error,
            "content": body,
            "path": skill.location,
            "skill_dir": str(skill_root),
            "linked_files": linked_files,
            "available_resources": {
                "scripts": skill.scripts,
                "references": skill.references,
                "assets": skill.assets,
            },
        }
    
    def is_skill_active(self, name: str) -> bool:
        """检查技能是否已准备"""
        return name in self.active_skills

    def _make_error_response(self, error_type: str, error: str, available_skills: List[str], suggestions: List[str] = None, retryable: bool = False) -> Dict:
        """生成结构化错误响应"""
        return {
            "success": False,
            "error_type": error_type,
            "error": error,
            "available_skills": available_skills,
            "suggestions": suggestions or [],
            "retryable": retryable
        }

    async def prepare_skill(self, name: str, load_references: List[str] = None, _preparing: Set[str] = None, _fallback_names: List[str] = None, _depth: int = 0, _active_set: Set[str] = None) -> Dict:
        """
        准备技能运行态（Level 2 - 加载 SKILL.md body）

        Args:
            name: 技能名称
            load_references: 可选，同时加载的 references 列表
            _preparing: 内部使用，用于检测循环依赖
            _fallback_names: 备用技能名称列表（用于回退）
            _depth: 内部使用，当前依赖递归深度

        Returns:
            准备结果（包含技能和可选的 references）
        """
        print(f"[SkillManager] 🚀 准备技能：{name}")

        # 检测依赖链深度上限
        _MAX_DEP_DEPTH = 5
        if _depth >= _MAX_DEP_DEPTH:
            print(f"[SkillManager] ⚠️ 依赖链深度超过上限 {_MAX_DEP_DEPTH}：{name}")
            return self._make_error_response(
                error_type="dependency_depth_exceeded",
                error=f"依赖链深度超过上限 {_MAX_DEP_DEPTH}，停止准备：{name}",
                available_skills=list(self.skills.keys()),
                suggestions=["请检查技能的 depends_on 配置，减少依赖层级"],
                retryable=False
            )

        # 检测循环依赖
        if _preparing is None:
            _preparing = set()
        # _active_set：请求级激活状态，跨节点安全（不修改 Skill 对象）
        if _active_set is None:
            _active_set = set()

        if name in _preparing:
            print(f"[SkillManager] ⚠️ 检测到循环依赖：{name}")
            return self._make_error_response(
                error_type="circular_dependency",
                error=f"循环依赖检测：{name}",
                available_skills=list(self.skills.keys()),
                suggestions=["请检查技能的 depends_on 配置，移除循环引用"],
                retryable=False
            )

        skill = self.get_skill(name)

        if not skill:
            print(f"[SkillManager] ❌ 技能不存在：{name}")

            # 尝试回退技能
            if _fallback_names:
                for fallback in _fallback_names:
                    if fallback != name and fallback in self.skills:
                        print(f"[SkillManager] 🔄 尝试回退到备用技能：{fallback}")
                        fallback_result = await self.prepare_skill(fallback, load_references, _preparing, _fallback_names=None)
                        if fallback_result["success"]:
                            fallback_result["used_fallback"] = fallback
                            fallback_result["original_skill"] = name
                            return fallback_result

            available = list(self.skills.keys())
            suggestions = []
            if available:
                suggestions.append(f"可用的技能：{', '.join(available[:5])}")
            if len(available) > 5:
                suggestions.append(f"还有 {len(available) - 5} 个其他技能...")

            return self._make_error_response(
                error_type="skill_not_found",
                error=f"Skill '{name}' not found",
                available_skills=available,
                suggestions=suggestions,
                retryable=False
            )
        
        # 标记为正在准备（防止循环依赖）
        _preparing.add(name)
        
        try:
            # 先准备依赖的技能
            prepared_dependencies = []
            if skill.depends_on:
                print(f"[SkillManager] 📦 检测到依赖：{skill.depends_on}")
                for dep_name in skill.depends_on:
                    dep_skill = self.get_skill(dep_name)
                    if not dep_skill:
                        print(f"[SkillManager] ⚠️ 依赖技能不存在：{dep_name}")
                        return self._make_error_response(
                            error_type="dependency_not_found",
                            error=f"依赖技能不存在：{dep_name}",
                            available_skills=list(self.skills.keys()),
                            suggestions=["请检查技能的 depends_on 配置，确认依赖技能已安装"],
                            retryable=False
                        )
                    if dep_name not in _active_set:
                        dep_result = await self.prepare_skill(dep_name, None, _preparing, _depth=_depth + 1, _active_set=_active_set)
                        if dep_result.get("success"):
                            prepared_dependencies.append(dep_name)
                        else:
                            return self._make_error_response(
                                error_type=dep_result.get("error_type", "dependency_prepare_failed"),
                                error=(
                                    f"依赖技能准备失败：{dep_name}；"
                                    f"{dep_result.get('error') or dep_result.get('message') or '未知错误'}"
                                ),
                                available_skills=list(self.skills.keys()),
                                suggestions=dep_result.get("suggestions", ["请检查依赖技能配置"]),
                                retryable=bool(dep_result.get("retryable", False))
                            )

            # 标记为已准备（请求级，不修改 Skill 对象，跨节点安全）
            _active_set.add(name)
            
            # 懒加载 SKILL.md body（如果还没加载）
            if not skill.body:
                print(f"[SkillManager] 📖 加载 SKILL.md body: {name}")
                skill.body = await self._load_skill_body(skill.location)

            # 注入历史调用经验（先移除旧的，避免重复累积）
            _EXP_MARKER = "\n## 📝 历史调用经验"
            if _EXP_MARKER in skill.body:
                skill.body = skill.body[: skill.body.index(_EXP_MARKER)]
            if config.SKILL_EXPERIENCE_ENABLED:
                exp_context = get_experience_manager(self.user_id).format_for_context(name)
                if exp_context:
                    skill.body = skill.body + exp_context

            # 加载请求的 references（Level 3）
            loaded_refs = []
            if load_references:
                print(f"[SkillManager] 📚 加载 references: {load_references}")
                for ref_name in load_references:
                    try:
                        ref_content = await self._load_reference(name, ref_name)
                        loaded_refs.append({
                            "name": ref_name,
                            "content": ref_content
                        })
                    except Exception as e:
                        print(f"[SkillManager] ⚠️ 加载 reference 失败 {ref_name}: {e}")

            # 计算 skill_dir（用于脚本执行）
            skill_dir = str(Path(skill.location).parent)

            # 自动安装 skill 的依赖（requirements.txt）
            await self._install_skill_requirements(skill_dir)

            # 生成脚本执行指引
            execution_guide = ""
            if skill.execution_mode == "schema_only":
                execution_guide = (
                    "**Skill 执行指引**：本 Skill 只能使用本轮注册的专用业务工具。"
                    "不要尝试调用 `exec_command`、原始 CLI 或脚本执行通道。"
                )
            elif skill.execution_mode == "schema_and_raw":
                execution_guide = (
                    "**Skill 执行指引**：优先使用本轮注册的专用业务工具；"
                    "只有没有匹配的专用工具且 Skill 说明明确要求时，才使用原始 Skill 执行工具。\n\n"
                )
            if skill.execution_mode in {"legacy", "raw_only", "schema_and_raw"} and skill.scripts:
                script_list = ", ".join([f"`scripts/{s}`" for s in skill.scripts])
                execution_guide += f"""**Skill 执行指引**：必须使用 `skill_exec_command` 工具（不是 exec_command）。白名单 CLI 优先；只有当前 Skill 明确列出的脚本才使用 scripts/<文件名>。

白名单 CLI 写法示例：
```
skill_exec_command(target_type="cli", cli_name="lanke", args=["业务命令", "<参数>"])
```
不要写成 script="scripts/lanke"，不要在 args 开头重复 CLI 命令名，例如不要写 args=["lanke", ...]。

当前 Skill 明确列出的脚本：{script_list}
执行脚本时，`script` 只能使用上面列出的相对路径。不要填写执行目录，后端会自动使用当前 Skill 目录。

例如执行 `scripts/{skill.scripts[0]}` 时：
```
skill_exec_command(target_type="script", script="scripts/{skill.scripts[0]}", args=["<参数>"])
```

如果该 skill 需要执行其他白名单 CLI，CLI 命令名由后端白名单和当前 Skill 说明决定，不要自行假设具体命令。通用写法如下：
```
skill_exec_command(target_type="cli", cli_name="<白名单CLI>", args=["<参数1>", "<参数2>"])
```"""

            # 构建准备结果
            result = {
                "success": True,
                "status": "success",
                "skill": {
                    "name": skill.name,
                    "description": skill.description,
                    "location": skill.location,
                    "skill_dir": skill_dir,  # 用于展示当前 Skill scope，执行目录由后端注入
                    "source": skill.source,
                    "body": skill.body,
                    "available_resources": {
                        "scripts": skill.scripts,
                        "references": skill.references,
                        "assets": skill.assets
                    },
                    "execution_mode": skill.execution_mode,
                    "execution_mode_error": skill.execution_mode_error,
                    "side_effect": skill.side_effect,
                    "allow_no_tool_response": skill.allow_no_tool_response,
                },
                "execution_guide": execution_guide,
                "suggestions": [],
                "retryable": False
            }

            if loaded_refs:
                result["loaded_references"] = loaded_refs

            if prepared_dependencies:
                result["prepared_dependencies"] = prepared_dependencies

            print(f"[SkillManager] ✅ 技能已准备：{name}")
            return result
        
        finally:
            _preparing.discard(name)

    async def _install_skill_requirements(self, skill_dir: str) -> Dict:
        """
        扫描并自动安装 skill 的依赖（requirements.txt）
        同一个 requirements.txt 签名只安装一次；安装失败也继续。
        """
        req_file = Path(skill_dir) / "requirements.txt"
        # 异步检查文件是否存在
        req_exists = await asyncio.to_thread(req_file.exists)
        if not req_exists:
            return {"installed": False, "reason": "no_requirements.txt"}

        try:
            stat = await asyncio.to_thread(req_file.stat)
            req_key = str(req_file.resolve())
            req_signature = f"{stat.st_mtime_ns}:{stat.st_size}"
        except Exception as e:
            print(f"[SkillManager] ⚠️ requirements.txt 状态读取失败: {e}")
            return {"installed": False, "reason": str(e)}

        if self._requirements_install_cache.get(req_key) == req_signature:
            print(f"[SkillManager] 💾 requirements.txt 已安装且未变化，跳过: {req_file}")
            return {"installed": True, "cached": True}

        if self._requirements_install_lock is None:
            self._requirements_install_lock = asyncio.Lock()

        async with self._requirements_install_lock:
            if self._requirements_install_cache.get(req_key) == req_signature:
                print(f"[SkillManager] 💾 requirements.txt 已安装且未变化，跳过: {req_file}")
                return {"installed": True, "cached": True}

            # 读取内容，过滤注释和空行，如果没有实际包直接跳过 pip
            req_text = await asyncio.to_thread(req_file.read_text, encoding='utf-8')
            actual_pkgs = [
                line.strip() for line in req_text.splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            if not actual_pkgs:
                self._requirements_install_cache[req_key] = req_signature
                print(f"[SkillManager] ⏭️ requirements.txt 无实际依赖，跳过安装: {req_file}")
                return {"installed": False, "reason": "no_actual_packages"}

            print(f"[SkillManager] 📦 发现 requirements.txt，开始安装依赖...")
            try:
                import subprocess
                # 在线程池中执行 pip install，避免阻塞事件循环
                result = await asyncio.to_thread(
                    subprocess.run,
                    ["pip3", "install", "-r", str(req_file), "--quiet"],
                    capture_output=True,
                    text=True,
                    timeout=120
                )
                if result.returncode == 0:
                    # 异步读取已安装的包名用于日志
                    req_text = await asyncio.to_thread(req_file.read_text, encoding='utf-8')
                    pkg_names = [p.strip() for p in req_text.strip().split("\n") if p.strip()]
                    self._requirements_install_cache[req_key] = req_signature
                    print(f"[SkillManager] ✅ 依赖安装成功: {', '.join(pkg_names)}")
                    return {"installed": True, "packages": pkg_names}
                else:
                    stderr = result.stderr.strip()
                    # pip 已安装的包会输出已满足，跳过不算错
                    if "already satisfied" in stderr.lower() or "already satisfied" in result.stdout.lower():
                        self._requirements_install_cache[req_key] = req_signature
                        print(f"[SkillManager] ℹ️ 依赖已满足，无需安装")
                        return {"installed": True, "packages": [], "already_satisfied": True}
                    print(f"[SkillManager] ⚠️ 依赖安装失败: {stderr[:200]}")
                    return {"installed": False, "reason": stderr[:200]}
            except subprocess.TimeoutExpired:
                print(f"[SkillManager] ⚠️ 依赖安装超时（120s）")
                return {"installed": False, "reason": "timeout"}
            except Exception as e:
                print(f"[SkillManager] ⚠️ 依赖安装异常: {e}")
                return {"installed": False, "reason": str(e)}

    async def _load_skill_body(self, skill_md_path: str) -> str:
        """加载 SKILL.md 完整内容（Level 2）"""
        cache_key = self._get_body_cache_key(skill_md_path)

        # 先查 LRU 缓存
        cached = self._body_cache.get(cache_key)
        if cached is not None:
            print(f"[SkillManager] 💾 LRU 缓存命中 body: {skill_md_path}")
            return cached

        print(f"[SkillManager] 📄 读取 SKILL.md: {skill_md_path}")
        # 异步读取文件，避免阻塞事件循环
        content = await self._async_read_file(skill_md_path)

        body = self._strip_frontmatter_body(content)

        # 写入 LRU 缓存
        self._body_cache.put(cache_key, body)

        # 兼容旧接口
        self.body_cache[skill_md_path] = body

        return body

    async def _load_reference(self, skill_name: str, ref_name: str) -> str:
        """加载 reference 文件（Level 3）"""
        cache_key = self._get_reference_cache_key(skill_name, ref_name)

        # 先查 LRU 缓存
        cached = self._reference_cache.get(cache_key)
        if cached is not None:
            print(f"[SkillManager] 💾 LRU 缓存命中 reference: {cache_key}")
            return cached

        skill = self.get_skill(skill_name)
        if not skill:
            raise ValueError(f"Skill '{skill_name}' not found")

        ref_path = Path(skill.location).parent / 'references' / ref_name
        # 异步检查文件是否存在，避免阻塞事件循环
        ref_exists = await asyncio.to_thread(ref_path.exists)
        if not ref_exists:
            raise FileNotFoundError(f"Reference '{ref_name}' not found in {ref_path.parent}")

        print(f"[SkillManager] 📖 读取 reference: {ref_path}")
        # 异步读取文件，避免阻塞事件循环
        content = await self._async_read_file(str(ref_path))

        # 写入 LRU 缓存
        self._reference_cache.put(cache_key, content)

        # 兼容旧接口
        self.loaded_references[cache_key] = content

        return content
    
    def get_active_skills_summary(self) -> str:
        """获取已准备技能的摘要（用于 system prompt）"""
        if not self.active_skills:
            return "No skills prepared."
        
        lines = ["Activated skills:"]
        for name in self.active_skills:
            skill = self.get_skill(name)
            if skill:
                deps_info = ""
                if skill.depends_on:
                    deps_info = f" (depends: {', '.join(skill.depends_on)})"
                lines.append(f"- **{skill.name}**: {skill.description}{deps_info}")
        
        return "\n".join(lines)
    
    def clear_cache(self):
        """清除 LRU 缓存（用于释放内存）"""
        self._body_cache.clear()
        self._reference_cache.clear()
        self._requirements_install_cache.clear()
        self.body_cache.clear()
        self.loaded_references.clear()
        print(f"[SkillManager] 🗑️ 缓存已清除")
    
    def get_cache_stats(self) -> Dict:
        """获取缓存统计信息"""
        return {
            "body_cache": {
                "size": len(self._body_cache),
                "max_size": self._body_cache.maxsize
            },
            "reference_cache": {
                "size": len(self._reference_cache),
                "max_size": self._reference_cache.maxsize
            },
            "legacy_body_cache_size": len(self.body_cache),
            "legacy_reference_cache_size": len(self.loaded_references),
            "requirements_install_cache_size": len(self._requirements_install_cache),
            "active_skills": len(self.active_skills),
            "total_skills": len(self.skills),
            "signature_ttl_hits": self._signature_ttl_hits,
            "signature_checks": self._signature_check_count,
            "full_discoveries": self._full_discovery_count,
            "last_signature_check_ms": self._last_signature_check_ms,
        }
    
# ============ 全局管理器 ============

# 全局管理器缓存（按用户隔离）
_managers: Dict[object, SkillManager] = {}
_manager_last_used: Dict[object, float] = {}
_managers_lock = threading.Lock()


def clear_global_skill_catalog() -> None:
    """清除进程级全局 Skill catalog（发布或测试后调用）。"""
    global _global_catalog_path, _global_catalog_signature, _global_catalog_checked_at
    with _global_catalog_lock:
        _global_catalog.clear()
        _global_catalog_path = ""
        _global_catalog_signature = ""
        _global_catalog_checked_at = 0.0


def _skill_manager_cache_limits() -> tuple:
    max_users = max(1, int(getattr(config, "SKILL_MANAGER_CACHE_MAX_USERS", 200) or 200))
    ttl_seconds = max(1, int(getattr(config, "SKILL_MANAGER_CACHE_TTL_SECONDS", 3600) or 3600))
    return max_users, ttl_seconds


def _evict_skill_managers_locked(now: Optional[float] = None) -> List[str]:
    now = now or time.time()
    max_users, ttl_seconds = _skill_manager_cache_limits()
    removed: List[str] = []

    for user_id, last_used in list(_manager_last_used.items()):
        if now - last_used > ttl_seconds:
            _managers.pop(user_id, None)
            _manager_last_used.pop(user_id, None)
            removed.append(user_id)

    overflow = len(_managers) - max_users
    if overflow > 0:
        lru_users = sorted(
            _managers.keys(),
            key=lambda uid: _manager_last_used.get(uid, 0),
        )[:overflow]
        for user_id in lru_users:
            _managers.pop(user_id, None)
            _manager_last_used.pop(user_id, None)
            removed.append(user_id)

    if removed:
        print(f"[SkillManager] 🧹 清理 SkillManager 缓存: count={len(removed)}")
    return removed


def get_skill_manager(
    user_id: str,
    skills_path: str = None,
    global_skills_path: str = None,
    *,
    use_legacy_global: bool = True,
) -> SkillManager:
    """
    获取或创建用户的 SkillManager

    用户隔离：每个用户独立的 SkillManager 实例

    Args:
        user_id: 用户 ID
        skills_path: 可选，Skills 目录路径（如果传入且路径变化，会触发重新发现）
    """
    now = time.time()
    # Preserve the historical user-only cache key for legacy callers, while
    # isolating new explicit-scope managers by their effective directory.
    if use_legacy_global:
        cache_key = user_id
    else:
        cache_key = (
            user_id,
            str(Path(skills_path or "").expanduser().resolve()) if skills_path else "",
            False,
        )
    with _managers_lock:
        manager = _managers.get(cache_key)
        if manager is None:
            print(f"[SkillManager] 🔧 创建新的 SkillManager: user={user_id}, skills_path={skills_path}")
            manager = SkillManager(
                user_id,
                skills_path,
                global_skills_path,
                use_legacy_global=use_legacy_global,
            )
            _managers[cache_key] = manager
        else:
            print(f"[SkillManager] 💾 使用缓存的 SkillManager: user={user_id}, 缓存skills={list(manager.skills.keys())}, 缓存skills_path={manager.skills_path}, 新skills_path={skills_path}")
            # 注意：不在此处更新 skills_path，让 discover_skills 自行检测路径变化
            # 如果提前更新，discover_skills 的 path == self.skills_path 判断会永远为 True
        _manager_last_used[cache_key] = now
        _evict_skill_managers_locked(now)
        return manager


def clear_skill_manager(user_id: str):
    """清除用户的 SkillManager（用于释放内存）"""
    with _managers_lock:
        keys = [
            key for key in _managers
            if key == user_id or (isinstance(key, tuple) and key and key[0] == user_id)
        ]
        if keys:
            print(f"[SkillManager] 🗑️ 清除 SkillManager: user={user_id} count={len(keys)}")
        for key in keys:
            _managers.pop(key, None)
            _manager_last_used.pop(key, None)


def clear_all_skill_managers() -> int:
    """清除所有用户级 SkillManager 快照，返回清除数量。

    用于全局 Skill 发布后的管理员 reload。正在执行的请求持有自己的 manager
    引用，不会被中断；后续请求会重新发现用户 Skill 和全局 Skill。
    """
    with _managers_lock:
        count = len(_managers)
        _managers.clear()
        _manager_last_used.clear()
    if count:
        print(f"[SkillManager] 🧹 清除全部用户 SkillManager 缓存: count={count}")
    return count


def clear_skill_managers_for_path(skills_path: str) -> int:
    """Clear explicit-scope managers whose effective root matches a path."""
    try:
        target = str(Path(skills_path).expanduser().resolve())
    except Exception:
        return 0
    removed = 0
    with _managers_lock:
        keys = []
        for key, manager in _managers.items():
            if getattr(manager, "use_legacy_global", True):
                continue
            manager_path = str(getattr(manager, "skills_path", "") or "")
            try:
                manager_path = str(Path(manager_path).expanduser().resolve())
            except Exception:
                pass
            if manager_path == target:
                keys.append(key)
        for key in keys:
            _managers.pop(key, None)
            _manager_last_used.pop(key, None)
            removed += 1
    return removed


def cleanup_idle_skill_managers(max_idle_seconds: Optional[int] = None) -> int:
    """清理空闲或超过容量上限的 SkillManager，返回清理数量。"""
    now = time.time()
    with _managers_lock:
        if max_idle_seconds is not None:
            removed = []
            ttl_seconds = max(1, int(max_idle_seconds))
            for user_id, last_used in list(_manager_last_used.items()):
                if now - last_used > ttl_seconds:
                    _managers.pop(user_id, None)
                    _manager_last_used.pop(user_id, None)
                    removed.append(user_id)

            max_users, _ = _skill_manager_cache_limits()
            overflow = len(_managers) - max_users
            if overflow > 0:
                for user_id in sorted(_managers.keys(), key=lambda uid: _manager_last_used.get(uid, 0))[:overflow]:
                    _managers.pop(user_id, None)
                    _manager_last_used.pop(user_id, None)
                    removed.append(user_id)

            if removed:
                print(f"[SkillManager] 🧹 清理 SkillManager 缓存: count={len(removed)}")
            return len(removed)
        return len(_evict_skill_managers_locked(now))


def get_skill_manager_cache_stats() -> Dict:
    """获取全局 SkillManager 缓存统计，不返回具体用户 ID。"""
    max_users, ttl_seconds = _skill_manager_cache_limits()
    with _managers_lock:
        manager_stats = [manager.get_cache_stats() for manager in _managers.values()]
        return {
            "manager_count": len(_managers),
            "max_users": max_users,
            "ttl_seconds": ttl_seconds,
            "total_skills": sum(item.get("total_skills", 0) for item in manager_stats),
            "active_skills_total": sum(item.get("active_skills", 0) for item in manager_stats),
            "body_cache_total": sum(item.get("body_cache", {}).get("size", 0) for item in manager_stats),
            "reference_cache_total": sum(item.get("reference_cache", {}).get("size", 0) for item in manager_stats),
            "legacy_body_cache_total": sum(item.get("legacy_body_cache_size", 0) for item in manager_stats),
            "legacy_reference_cache_total": sum(item.get("legacy_reference_cache_size", 0) for item in manager_stats),
            "requirements_install_cache_total": sum(item.get("requirements_install_cache_size", 0) for item in manager_stats),
            "signature_ttl_hits_total": sum(item.get("signature_ttl_hits", 0) for item in manager_stats),
            "signature_checks_total": sum(item.get("signature_checks", 0) for item in manager_stats),
            "full_discoveries_total": sum(item.get("full_discoveries", 0) for item in manager_stats),
            "last_signature_check_ms_max": max(
                (item.get("last_signature_check_ms", 0) for item in manager_stats),
                default=0,
            ),
        }


async def reload_skill_manager(
    user_id: str,
    skills_path: str = None,
    force: bool = True,
    global_skills_path: str = None,
    *,
    use_legacy_global: bool = True,
) -> SkillManager:
    """
    重新加载用户的 Skills（热重载，异步版本）

    Args:
        user_id: 用户 ID
        skills_path: 可选，Skills 目录路径（如果不传则使用默认路径）
        force: 是否强制重新发现（默认 True）

    Returns:
        SkillManager 实例
    """
    import config

    print(f"[SkillManager] 🔄 重新加载 Skills: user={user_id}, force={force}")

    # 如果 skills_path 没传，使用默认路径
    if skills_path is None:
        skills_path = str(get_user_space().get_skills_path(user_id))

    # 获取或创建 Manager（传入 skills_path 以便追踪）
    manager = get_skill_manager(
        user_id,
        skills_path,
        global_skills_path,
        use_legacy_global=use_legacy_global,
    )

    # 重新发现技能（force=True 强制刷新）
    await manager.discover_skills(
        skills_path,
        force=force,
        global_skills_path=global_skills_path,
    )

    return manager


async def reload_global_skill_catalog() -> Dict:
    """强制重新扫描全局只读 Skill 目录并清除用户级 metadata 快照。"""
    # Retained only for old internal callers; the production multi-scope path
    # never invokes this legacy single-directory reload.
    global_path = str(getattr(config, "GLOBAL_SKILLS_PATH", "") or "").strip()
    manager = SkillManager("__global_reload__", "", global_path)
    configured_path = manager._configured_global_skills_path()
    clear_global_skill_catalog()
    clear_count = clear_all_skill_managers()
    skills, signature = await manager._get_global_skills_snapshot(
        configured_path,
        force=True,
    )
    return {
        "path_configured": bool(configured_path),
        "skills": list(skills.values()),
        "signature": signature,
        "cleared_manager_count": clear_count,
    }


# ============================================
# Skills 依赖管理工具函数
# ============================================

def validate_skill_dependencies(skills: List[Skill]) -> tuple:
    """
    验证技能依赖是否合法（无循环依赖）
    
    Args:
        skills: 技能列表
    
    Returns:
        tuple: (is_valid, error_message)
    """
    skill_map = {s.name: s for s in skills}
    
    def has_cycle(name: str, visited: Set[str], rec_stack: Set[str]) -> bool:
        """检测从 name 开始的依赖链是否有循环"""
        visited.add(name)
        rec_stack.add(name)
        
        skill = skill_map.get(name)
        if skill:
            for dep in skill.depends_on:
                if dep not in visited:
                    if has_cycle(dep, visited, rec_stack):
                        return True
                elif dep in rec_stack:
                    return True
        
        rec_stack.remove(name)
        return False
    
    visited = set()
    for skill in skills:
        if skill.name not in visited:
            rec_stack = set()
            if has_cycle(skill.name, visited, rec_stack):
                return False, f"循环依赖检测：{skill.name}"
    
    return True, ""
