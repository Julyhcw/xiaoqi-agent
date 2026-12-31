"""
Skill 调用经验管理
- 后台异步记录 skill 脚本调用的成功/失败经验
- 去重：相同经验不重复记录
- 按 skill 名称组织，存储在用户 memory 目录下
"""
import os
import fcntl
import json
import hashlib
import asyncio
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List
from loguru import logger


# 经验文件最大保留条数
MAX_EXPERIENCES = 20
# 注入上下文时成功/失败各展示条数
DISPLAY_COUNT = 5


class SkillExperience:
    """单条调用经验"""

    def __init__(
        self,
        exp_type: str,
        script_path: str,
        args: str,
        cwd: str,
        error_pattern: str = "",
        output_summary: str = "",
        timestamp: str = None,
    ):
        self.type = exp_type  # "success" | "failure"
        self.script_path = script_path
        self.args = args
        self.cwd = cwd
        self.error_pattern = error_pattern[:200]
        self.output_summary = output_summary[:200]
        self.timestamp = timestamp or datetime.now().isoformat()

    def compute_hash(self) -> str:
        raw = f"{self.type}:{self.script_path}:{self.args}"
        if self.type == "failure":
            raw += f":{self.error_pattern}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    def to_dict(self) -> Dict:
        return {
            "type": self.type,
            "script_path": self.script_path,
            "args": self.args,
            "cwd": self.cwd,
            "error_pattern": self.error_pattern,
            "output_summary": self.output_summary,
            "timestamp": self.timestamp,
            "hash": self.compute_hash(),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "SkillExperience":
        return cls(
            exp_type=d["type"],
            script_path=d["script_path"],
            args=d["args"],
            cwd=d["cwd"],
            error_pattern=d.get("error_pattern", ""),
            output_summary=d.get("output_summary", ""),
            timestamp=d.get("timestamp", ""),
        )


class SkillExperienceManager:
    """Skill 经验管理器 — 每个 user_id 一个实例"""

    def __init__(self, user_id: str, user_space_base: str = None):
        self.user_id = user_id
        from storage.user_space import get_user_space

        user_space = get_user_space()
        self.memory_path = user_space.get_memory_path(user_id)
        self.experience_dir = self.memory_path / "skill-experiences"

    @contextmanager
    def _get_lock(self, skill_name: str):
        """跨进程/节点文件锁（fcntl.flock，共享存储安全）。"""
        self.experience_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.experience_dir / f".{self._safe_filename(skill_name)}.lock"
        fd = open(lock_path, "w")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            fd.close()

    def _safe_filename(self, skill_name: str) -> str:
        safe = "".join(c for c in skill_name if c.isalnum() or c in "_-")
        return safe or "unknown"

    def _get_experience_file(self, skill_name: str) -> Path:
        self.experience_dir.mkdir(parents=True, exist_ok=True)
        return self.experience_dir / f"{self._safe_filename(skill_name)}.json"

    # ─── 异步记录入口（由 agent 后台调用）───────────────────────────

    async def record_async(self, skill_name: str, experience: SkillExperience):
        """异步记录经验，不阻塞事件循环"""
        try:
            await asyncio.to_thread(self._record_sync, skill_name, experience)
        except Exception as e:
            logger.warning(f"[SkillExperience] 记录失败: user_id={self.user_id}, skill={skill_name}, error={e}")

    # ─── 同步写入（在线程池中执行）─────────────────────────────────

    def _record_sync(self, skill_name: str, experience: SkillExperience):
        lock = self._get_lock(skill_name)
        with lock:
            file_path = self._get_experience_file(skill_name)
            existing = self._load_file(file_path)
            experiences = existing.get("experiences", [])

            exp_hash = experience.compute_hash()
            for exp in experiences:
                if exp.get("hash") == exp_hash:
                    return  # 已存在，跳过

            experiences.append(experience.to_dict())

            # 超出上限时淘汰最旧的
            if len(experiences) > MAX_EXPERIENCES:
                experiences = experiences[-MAX_EXPERIENCES:]

            existing["skill_name"] = skill_name
            existing["experiences"] = experiences
            existing["updated_at"] = datetime.now().isoformat()

            self._write_file(file_path, existing)

    # ─── 读取 ─────────────────────────────────────────────────────

    def load_experiences(self, skill_name: str) -> Optional[Dict]:
        file_path = self._get_experience_file(skill_name)
        if not file_path.exists():
            return None
        return self._load_file(file_path)

    def format_for_context(self, skill_name: str) -> str:
        """格式化经验为 LLM 可读的上下文，注入到 skill instructions 中"""
        data = self.load_experiences(skill_name)
        if not data or not data.get("experiences"):
            return ""

        experiences = data["experiences"]
        lines = [
            "",
            "## 📝 历史调用经验（从过往调用中学习的正确/错误方式）",
            "",
        ]

        successes = [e for e in experiences if e["type"] == "success"]
        if successes:
            lines.append("### ✅ 已验证的成功调用方式（优先参考）")
            for exp in successes[-DISPLAY_COUNT:]:
                lines.append(
                    f"- `skill_exec_command(script_path=\"{exp['script_path']}\", "
                    f"args=\"{exp['args']}\", cwd=\"{exp['cwd']}\")`"
                )
                summary = self._compact_summary(exp.get("output_summary", ""))
                if summary:
                    lines.append(f"  输出摘要：{summary}")
            lines.append("")

        failures = [e for e in experiences if e["type"] == "failure"]
        if failures:
            lines.append("### ⚠️ 已知会失败的调用方式（避免重复犯错）")
            for exp in failures[-DISPLAY_COUNT:]:
                err = exp.get("error_pattern", "")[:100]
                lines.append(
                    f"- ❌ `skill_exec_command(script_path=\"{exp['script_path']}\", "
                    f"args=\"{exp['args']}\")` → {err}"
                )
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _compact_summary(summary: str) -> str:
        return " | ".join(line.strip() for line in summary.splitlines() if line.strip())[:160]

    # ─── 工具方法 ─────────────────────────────────────────────────

    @staticmethod
    def _load_file(file_path: Path) -> Dict:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {"skill_name": "", "experiences": [], "updated_at": ""}

    @staticmethod
    def _write_file(file_path: Path, data: Dict):
        tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, file_path)  # 原子替换，避免写入中途被读到


def get_experience_manager(user_id: str) -> SkillExperienceManager:
    """工厂函数：获取指定用户的经验管理器"""
    return SkillExperienceManager(user_id)
