"""
文件型长期记忆管理器。

Markdown 文件是记忆的真实数据源：
- MEMORY.md: 精选长期记忆
- YYYY-MM-DD.md: 每日对话/事件日志
- legacy-structured-memory.md: 旧 memory.json 的只读迁移快照
"""
from __future__ import annotations

import fcntl
import json
import math
import re
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import config
from core.logging_config import logger
from storage.user_space import get_user_space


DEFAULT_MEMORY_MD = """# MEMORY.md - 长期记忆

_这是精选长期记忆，只保留跨会话仍然有价值的事实、偏好、决策和经验。_

## 用户偏好

## 重要事实

## 重要事件

## 经验教训

## 项目上下文
"""


@dataclass
class MemorySearchResult:
    path: str
    line_start: int
    line_end: int
    score: float
    content: str


class FileMemoryManager:
    """以用户 memory 目录中的 Markdown 文件作为长期记忆。"""

    _CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
    _CJK_RUN_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]+")
    _WORD_RE = re.compile(r"[a-zA-Z0-9_./:-]+")
    _CN_STOP_CHARS = frozenset(
        "的了在是我你他她它们有这那一个不和就都而及与也很到说要去会着没看好"
        "请帮问下吗呢啊吧呀么怎什哪谁给把被让对从为以可能想做用来过还再又但如因所"
    )
    _EN_STOPWORDS = frozenset({
        "the", "is", "are", "was", "were", "to", "of", "in", "a", "an",
        "for", "on", "at", "and", "or", "it", "this", "that", "be", "as", "by", "with",
    })

    def __init__(self):
        pass

    @contextmanager
    def _get_lock(self, user_id: str):
        """\u8de8\u8fdb\u7a0b/\u8282\u70b9\u6587\u4ef6\u9501\uff08fcntl.flock\uff0c\u5171\u4eab\u5b58\u50a8\u5b89\u5168\uff09\u3002"""
        lock_path = self.memory_dir(user_id) / ".write.lock"
        fd = open(lock_path, "w")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            fd.close()

    def memory_dir(self, user_id: str) -> Path:
        path = get_user_space().get_memory_path(user_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def memory_path(self, user_id: str) -> Path:
        return self.memory_dir(user_id) / "MEMORY.md"

    def daily_log_path(self, user_id: str, date: str = None) -> Path:
        date = date or datetime.now().strftime("%Y-%m-%d")
        return self.memory_dir(user_id) / f"{date}.md"

    def ensure_memory_file(self, user_id: str) -> Path:
        path = self.memory_path(user_id)
        if not path.exists():
            path.write_text(DEFAULT_MEMORY_MD, encoding="utf-8")
        return path

    def migrate_structured_memory_once(self, user_id: str) -> Optional[Path]:
        """将旧 memory.json 快照成 Markdown，保证 search 不丢历史数据。"""
        memory_dir = self.memory_dir(user_id)
        json_path = memory_dir / "memory.json"
        marker = memory_dir / ".structured_memory_migrated"
        legacy_path = memory_dir / "legacy-structured-memory.md"
        if marker.exists() or not json_path.exists():
            return legacy_path if legacy_path.exists() else None

        lock = self._get_lock(user_id)
        with lock:
            if marker.exists():
                return legacy_path if legacy_path.exists() else None
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning(f"结构化记忆迁移失败: user={user_id} error={exc}")
                marker.write_text(datetime.now().isoformat(), encoding="utf-8")
                return None

            lines = [
                "# legacy-structured-memory.md",
                "",
                "_由旧 memory.json 自动迁移生成；作为检索资料保留，不再作为主写入源。_",
                "",
            ]
            preferences = data.get("preferences") or {}
            if isinstance(preferences, dict) and preferences:
                lines.extend(["## 用户偏好", ""])
                for key, value in preferences.items():
                    lines.append(f"- {key}: {value}")
                lines.append("")

            facts = data.get("important_facts") or []
            if isinstance(facts, list) and facts:
                lines.extend(["## 重要事实", ""])
                for item in facts:
                    if isinstance(item, dict):
                        content = str(item.get("content") or "").strip()
                        created = str(item.get("created_at") or "").strip()
                        importance = item.get("importance", "")
                        prefix = f"[{created[:10]}] " if created else ""
                        suffix = f"（重要性:{importance}）" if importance else ""
                        if content:
                            lines.append(f"- {prefix}{content}{suffix}")
                    elif str(item).strip():
                        lines.append(f"- {item}")
                lines.append("")

            summaries = data.get("conversation_summaries") or []
            if isinstance(summaries, list) and summaries:
                lines.extend(["## 历史对话摘要", ""])
                for item in summaries[-50:]:
                    content = item.get("content") if isinstance(item, dict) else item
                    content = str(content or "").strip()
                    if content:
                        lines.append(f"- {content}")
                lines.append("")

            legacy_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
            marker.write_text(datetime.now().isoformat(), encoding="utf-8")
            return legacy_path

    def append_daily_log(
        self,
        user_id: str,
        *,
        session_id: str,
        user_message: str,
        assistant_response: str,
        tool_calls: List[Dict] = None,
        skill_calls: List[Dict] = None,
        date: str = None,
    ) -> None:
        self.append_daily_logs(
            user_id,
            [{
                "session_id": session_id,
                "user_message": user_message,
                "assistant_response": assistant_response,
                "tool_calls": tool_calls or [],
                "skill_calls": skill_calls or [],
            }],
            date=date,
        )

    def append_daily_logs(
        self,
        user_id: str,
        entries: List[Dict],
        *,
        date: str = None,
    ) -> None:
        """一次文件锁和一次 open 追加多轮可重建的每日记忆。"""
        if not entries:
            return
        lock = self._get_lock(user_id)
        with lock:
            path = self.daily_log_path(user_id, date)
            if not path.exists():
                title = datetime.now().strftime("%Y年%m月%d日")
                path.write_text(f"# {title}\n\n", encoding="utf-8")

            all_lines = []
            for entry in entries:
                timestamp = str(entry.get("timestamp") or datetime.now().strftime("%H:%M"))
                tool_calls = entry.get("tool_calls") or []
                skill_calls = entry.get("skill_calls") or []
                lines = [
                    f"### [{timestamp}] Session: {entry.get('session_id', '')}",
                    "",
                    f"**用户**: {self._compact(entry.get('user_message', ''), 500)}",
                    "",
                    f"**助手**: {self._compact(entry.get('assistant_response', ''), 800)}",
                    "",
                ]
                if tool_calls:
                    lines.append("**工具调用:**")
                    for item in tool_calls[:10]:
                        lines.append(f"- `{item.get('name', 'unknown')}`: {str(item.get('input', '{}'))[:160]}")
                    lines.append("")
                if skill_calls:
                    lines.append("**Skill 调用:**")
                    for item in skill_calls[:10]:
                        lines.append(f"- `{item.get('name', 'unknown')}`: {str(item.get('input', '{}'))[:160]}")
                    lines.append("")
                lines.append("---")
                lines.append("")
                all_lines.extend(lines)
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(all_lines) + "\n")

    def save_memory(
        self,
        user_id: str,
        memory_type: str,
        value: str,
        key: str = None,
        importance: int = 1,
    ) -> str:
        memory_type = str(memory_type or "").strip()
        value = str(value or "").strip()
        key = str(key or "").strip()
        if not value:
            return "❌ 记忆内容不能为空"
        if memory_type == "preference" and not key:
            return "❌ 保存偏好需要指定 key"

        if memory_type == "preference":
            section = "用户偏好"
            item = f"{key}: {value}"
            self.upsert_section_key(user_id, section, key, value)
            self.append_memory_note(user_id, f"用户偏好 - {item}")
            return f"✅ 已保存偏好：{item}"

        if memory_type == "fact":
            section = "重要事实" if int(importance or 1) >= 4 else "项目上下文"
            item = f"{value}（重要性:{importance}）"
            self.append_to_section(user_id, section, item)
            self.append_memory_note(user_id, f"事实 - {item}")
            return f"✅ 已保存重要事实（重要性:{importance}）：{value[:100]}"

        if memory_type == "conversation":
            self.append_memory_note(user_id, f"对话摘要 - {value}")
            return f"✅ 已保存对话摘要：{value[:100]}"

        return f"❌ 未知记忆类型：{memory_type}"

    def append_memory_note(self, user_id: str, note: str) -> None:
        """显式记忆工具产生的事件也进入当日日志，供后续检索/整理。"""
        path = self.daily_log_path(user_id)
        lock = self._get_lock(user_id)
        with lock:
            if not path.exists():
                title = datetime.now().strftime("%Y年%m月%d日")
                path.write_text(f"# {title}\n\n", encoding="utf-8")
            timestamp = datetime.now().strftime("%H:%M")
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"### [{timestamp}] 记忆记录\n\n- {note}\n\n")

    def upsert_section_key(self, user_id: str, section: str, key: str, value: str) -> None:
        """在指定小节按 key 原地覆盖更新 `- key: value`，避免新旧偏好冲突行并存。"""
        clean_key = str(key or "").strip()
        clean_value = str(value or "").strip()
        if not clean_key or not clean_value:
            return
        new_line = f"- {clean_key}: {clean_value}"
        key_pattern = re.compile(rf"^\s*-\s*{re.escape(clean_key)}\s*[:：]", re.IGNORECASE)
        header = f"## {section}"

        lock = self._get_lock(user_id)
        with lock:
            path = self.ensure_memory_file(user_id)
            lines = path.read_text(encoding="utf-8").splitlines()
            output: List[str] = []
            in_section = False
            section_found = False
            replaced = False

            for idx, raw in enumerate(lines):
                stripped = raw.strip()
                if stripped.startswith("## "):
                    if in_section and not replaced:
                        output.append(new_line)
                        replaced = True
                    in_section = stripped == header
                    if in_section:
                        section_found = True
                    output.append(raw)
                    continue

                if in_section and key_pattern.match(raw):
                    if not replaced:
                        output.append(new_line)
                        replaced = True
                    # 丢弃同 key 重复旧行
                    continue

                output.append(raw)

            if section_found and not replaced:
                if output and output[-1].strip() == header:
                    output.append("")
                output.append(new_line)
            elif not section_found:
                if output and output[-1].strip():
                    output.append("")
                output.extend([header, "", new_line])

            path.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")

    def append_to_section(self, user_id: str, section: str, item: str) -> None:
        lock = self._get_lock(user_id)
        with lock:
            path = self.ensure_memory_file(user_id)
            content = path.read_text(encoding="utf-8")
            line = f"- {item.strip()}"
            if line in content:
                return

            header = f"## {section}"
            lines = content.splitlines()
            output: List[str] = []
            inserted = False
            found = False
            for idx, raw in enumerate(lines):
                output.append(raw)
                if raw.strip() == header:
                    found = True
                    next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
                    if next_line:
                        output.append(line)
                    else:
                        output.append("")
                        output.append(line)
                    inserted = True
            if not found:
                if output and output[-1].strip():
                    output.append("")
                output.extend([header, "", line])
                inserted = True
            if inserted:
                path.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")

    def search(
        self,
        user_id: str,
        query: str,
        max_results: int = None,
        min_score: float = None,
    ) -> List[MemorySearchResult]:
        self.ensure_memory_file(user_id)
        self.migrate_structured_memory_once(user_id)

        query = str(query or "").strip()
        if not query:
            return []
        max_results = max(1, int(max_results or config.MEMORY_SEARCH_MAX_RESULTS))
        min_score = float(config.MEMORY_AUTO_SEARCH_MIN_SCORE if min_score is None else min_score)
        terms = self._tokenize(query)
        if not terms:
            return []
        unique_query_terms = list(dict.fromkeys(terms))[:50]
        query_lower = query.lower().strip()

        docs: List[tuple[str, int, int, str, List[str]]] = []
        df: Counter = Counter()
        total_len = 0
        for path in self._iter_memory_markdown_files(user_id):
            try:
                text = path.read_text(encoding="utf-8")
            except Exception:
                continue
            rel = path.relative_to(self.memory_dir(user_id)).as_posix()
            for start, end, chunk in self._iter_chunks(text):
                doc_tokens = self._tokenize(chunk)
                if not doc_tokens:
                    continue
                docs.append((rel, start, end, chunk, doc_tokens))
                total_len += len(doc_tokens)
                for token in set(doc_tokens):
                    df[token] += 1

        if not docs:
            return []

        n_docs = len(docs)
        avgdl = max(1.0, total_len / n_docs)
        k1 = 1.2
        b = 0.75
        idfs = {
            term: math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            for term in unique_query_terms
        }
        ideal_dl = max(len(unique_query_terms), 1)
        ideal_denom = 1.0 + k1 * (1.0 - b + b * (ideal_dl / avgdl))
        max_bm25 = sum(idfs[term] * (k1 + 1.0) / ideal_denom for term in unique_query_terms) or 1.0

        candidates: List[MemorySearchResult] = []
        for rel, start, end, chunk, doc_tokens in docs:
            tf_map = Counter(doc_tokens)
            dl = len(doc_tokens)
            matched_terms = 0
            raw_bm25 = 0.0
            for term in unique_query_terms:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                matched_terms += 1
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                raw_bm25 += idfs[term] * (tf * (k1 + 1.0)) / denom

            chunk_lower = chunk.lower()
            exact_phrase_hit = len(query_lower) >= 3 and query_lower in chunk_lower
            if matched_terms == 0 and not exact_phrase_hit:
                continue
            if len(unique_query_terms) >= 3 and matched_terms < 2 and not exact_phrase_hit:
                continue

            score = raw_bm25 / max_bm25
            if exact_phrase_hit:
                score += 0.15
            if rel == "MEMORY.md":
                score += 0.03
            score = min(score, 1.0)
            if score >= min_score:
                candidates.append(MemorySearchResult(
                    path=rel,
                    line_start=start,
                    line_end=end,
                    score=round(score, 4),
                    content=chunk.strip(),
                ))

        candidates.sort(key=lambda item: (item.score, item.path == "MEMORY.md"), reverse=True)
        return candidates[:max_results]

    def search_text(
        self,
        user_id: str,
        query: str,
        max_results: int = None,
        min_score: float = None,
    ) -> str:
        results = self.search(user_id, query, max_results=max_results, min_score=min_score)
        if not results:
            return "未找到相关记忆。"
        lines = [f"找到 {len(results)} 条相关记忆："]
        for idx, item in enumerate(results, 1):
            lines.extend([
                "",
                f"{idx}. `{item.path}:{item.line_start}` score={item.score:.2f}",
                item.content,
            ])
        return "\n".join(lines)

    def get_recent_daily_logs(self, user_id: str, days: int = 7) -> List[Dict[str, str]]:
        """读取最近 N 天存在的每日日志（按从近到远顺序）。"""
        logs: List[Dict[str, str]] = []
        memory_dir = self.memory_dir(user_id)
        for offset in range(max(0, int(days or 0))):
            date = (datetime.now() - timedelta(days=offset)).strftime("%Y-%m-%d")
            path = memory_dir / f"{date}.md"
            if not path.is_file():
                continue
            try:
                logs.append({"date": date, "content": path.read_text(encoding="utf-8")})
            except OSError:
                continue
        return logs

    def cleanup_old_daily_logs(self, user_id: str, retention_days: int = None) -> None:
        retention_days = int(retention_days or config.MEMORY_DAILY_LOG_RETENTION_DAYS)
        cutoff = datetime.now() - timedelta(days=retention_days)
        for path in self.memory_dir(user_id).glob("????-??-??.md"):
            try:
                if datetime.strptime(path.stem, "%Y-%m-%d") < cutoff:
                    path.unlink()
            except ValueError:
                continue

    def _iter_memory_markdown_files(self, user_id: str) -> Iterable[Path]:
        memory_dir = self.memory_dir(user_id)
        files = []
        for path in memory_dir.glob("*.md"):
            if path.is_file():
                files.append(path)
        files.sort(key=lambda p: (p.name != "MEMORY.md", p.name), reverse=False)
        return files

    def _iter_chunks(self, text: str) -> Iterable[tuple[int, int, str]]:
        lines = text.splitlines()
        current: List[str] = []
        start = 1
        last_nonempty = 1

        def flush():
            if current and any(line.strip() for line in current):
                return (start, last_nonempty, "\n".join(current).strip())
            return None

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            is_boundary = stripped.startswith("#") or (not stripped and len(current) >= 4)
            if current and is_boundary:
                item = flush()
                if item:
                    yield item
                current = []
                start = idx
            if stripped or current:
                current.append(line)
                if stripped:
                    last_nonempty = idx
            if len(current) >= 14:
                item = flush()
                if item:
                    yield item
                current = []
                start = idx + 1
        item = flush()
        if item:
            yield item

    def _tokenize(self, text: str) -> List[str]:
        """中英文词元化：英文/数字保留词项，中文抽取去停用词双字 bigram，避免单字噪音。"""
        tokens: List[str] = []
        raw = str(text or "")
        for match in self._WORD_RE.finditer(raw.lower()):
            token = match.group(0).strip()
            if not token or token in self._EN_STOPWORDS:
                continue
            if len(token) >= 2 or token.isdigit():
                tokens.append(token)

        for match in self._CJK_RUN_RE.finditer(raw):
            run = match.group(0)
            if len(run) == 1:
                if run not in self._CN_STOP_CHARS:
                    tokens.append(run)
                continue
            # 生成双字 bigram；剔除两字全为停用字的组合，避免“这个/怎么/一下”泛滥匹配
            run_bigrams = []
            for idx in range(len(run) - 1):
                bg = run[idx : idx + 2]
                if bg[0] in self._CN_STOP_CHARS and bg[1] in self._CN_STOP_CHARS:
                    continue
                run_bigrams.append(bg)
            if run_bigrams:
                tokens.extend(run_bigrams)
            else:
                # 兜底：若整段全由停用字组成，不产出噪音词元
                continue
        return tokens

    def _score(self, query: str, terms: List[str], chunk: str) -> float:
        unique_terms = list(dict.fromkeys(terms))
        if not unique_terms:
            return 0.0
        chunk_tokens = set(self._tokenize(chunk))
        matched = sum(1 for term in unique_terms if term in chunk_tokens)
        haystack = chunk.lower()
        query_lower = query.lower().strip()
        exact_hit = len(query_lower) >= 3 and query_lower in haystack
        if len(unique_terms) >= 3 and matched < 2 and not exact_hit:
            return 0.0
        score = matched / len(unique_terms)
        if exact_hit:
            score += 0.2
        if "## " in chunk or chunk.startswith("#"):
            score += 0.03
        return min(score, 1.0)

    @staticmethod
    def _compact(text: str, limit: int) -> str:
        text = " ".join(str(text or "").split())
        if len(text) <= limit:
            return text
        return text[:limit] + "..."


_file_memory_manager: Optional[FileMemoryManager] = None


def get_file_memory_manager() -> FileMemoryManager:
    global _file_memory_manager
    if _file_memory_manager is None:
        _file_memory_manager = FileMemoryManager()
    return _file_memory_manager
