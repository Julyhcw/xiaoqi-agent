"""
异步日志管理器 - 批量写入优化
减少频繁的文件 IO 操作
"""
import os
import asyncio
from pathlib import Path

from storage.user_space import get_user_space
from datetime import datetime
from typing import Dict, List, Optional
from collections import defaultdict
import threading


class AsyncLogWriter:
    """
    异步日志写入器 - 批量写入优化
    
    特性：
    - 内存队列缓冲
    - 批量写入（减少 IO）
    - 定时刷新
    - 线程安全
    """
    
    def __init__(
        self,
        flush_interval_seconds: float = 5.0,
        max_queue_size: int = 100
    ):
        self.flush_interval = flush_interval_seconds
        self.max_queue_size = max_queue_size
        
        # 待写入队列（按用户分组）
        self._pending_logs: Dict[str, List[str]] = defaultdict(list)
        self._queue_lock = threading.Lock()
        
        # 后台任务
        self._task: Optional[asyncio.Task] = None
        self._stop_event = threading.Event()
    
    def start(self):
        """启动后台写入任务"""
        if self._task is not None:
            return
        
        def _run():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            async def _flush_periodically():
                while not self._stop_event.is_set():
                    await asyncio.sleep(self.flush_interval)
                    self._do_flush()
            
            try:
                loop.run_until_complete(_flush_periodically())
            finally:
                loop.close()
        
        self._task = threading.Thread(target=_run, daemon=True)
        self._task.start()
        print(f"[AsyncLogWriter] ✅ 已启动（flush_interval={self.flush_interval}s）")
    
    def stop(self):
        """停止后台写入任务"""
        if self._task is None:
            return
        
        self._stop_event.set()
        self._task.join(timeout=10)
        self._task = None
        self._stop_event.clear()
        
        # 最后一次刷新
        self._do_flush()
        print("[AsyncLogWriter] ✅ 已停止")
    
    def append(self, user_id: str, log_entry: str):
        """
        添加日志条目（先入队列）
        
        Args:
            user_id: 用户 ID
            log_entry: 日志内容
        """
        with self._queue_lock:
            self._pending_logs[user_id].append(log_entry)
            
            # 如果队列太长，强制刷新
            if len(self._pending_logs[user_id]) >= self.max_queue_size:
                self._do_flush_user(user_id)
    
    def _do_flush(self):
        """刷新所有用户的待写入日志"""
        with self._queue_lock:
            user_ids = list(self._pending_logs.keys())
        
        for user_id in user_ids:
            self._do_flush_user(user_id)
    
    def _do_flush_user(self, user_id: str):
        """刷新单个用户的日志"""
        with self._queue_lock:
            if user_id not in self._pending_logs or not self._pending_logs[user_id]:
                return
            
            logs_to_write = self._pending_logs[user_id]
            self._pending_logs[user_id] = []
        
        if not logs_to_write:
            return
        
        # 写入文件
        try:
            log_dir = get_user_space().get_memory_path(user_id)
            log_dir.mkdir(parents=True, exist_ok=True)
            
            today = datetime.now().strftime("%Y-%m-%d")
            log_file = log_dir / f"{today}.md"
            
            with open(log_file, 'a', encoding='utf-8') as f:
                for log in logs_to_write:
                    f.write(log + "\n")
            
            print(f"[AsyncLogWriter] ✅ 写入 {len(logs_to_write)} 条日志：user={user_id}")
        
        except Exception as e:
            print(f"[AsyncLogWriter] ❌ 写入失败：user={user_id}, error={e}")

    def get_stats(self) -> Dict:
        """获取内存队列统计，不包含具体用户 ID。"""
        with self._queue_lock:
            user_count = len(self._pending_logs)
            non_empty_user_count = sum(1 for logs in self._pending_logs.values() if logs)
            pending_log_count = sum(len(logs) for logs in self._pending_logs.values())
        return {
            "started": self._task is not None,
            "pending_user_count": user_count,
            "non_empty_user_count": non_empty_user_count,
            "pending_log_count": pending_log_count,
            "flush_interval_seconds": self.flush_interval,
            "max_queue_size": self.max_queue_size,
        }


# 全局实例
_log_writer: Optional[AsyncLogWriter] = None


def get_async_log_writer() -> AsyncLogWriter:
    """获取异步日志写入器"""
    global _log_writer
    if _log_writer is None:
        _log_writer = AsyncLogWriter(
            flush_interval_seconds=5.0,  # 每 5 秒刷新一次
            max_queue_size=50  # 队列满 50 条强制刷新
        )
        _log_writer.start()
    return _log_writer


def get_async_log_writer_stats() -> Dict:
    """获取全局异步日志写入器统计；未启用时不创建实例。"""
    if _log_writer is None:
        return {
            "started": False,
            "pending_user_count": 0,
            "non_empty_user_count": 0,
            "pending_log_count": 0,
        }
    return _log_writer.get_stats()


# ============================================
# 日志格式化工具
# ============================================

def format_conversation_log(
    user_id: str,
    session_id: str,
    user_message: str,
    assistant_response: str,
    tool_calls: List[Dict] = None,
    skill_calls: List[Dict] = None
) -> str:
    """
    格式化对话日志
    
    Args:
        user_id: 用户 ID
        session_id: 会话 ID
        user_message: 用户消息
        assistant_response: 助手回复
        tool_calls: 工具调用列表
        skill_calls: Skill 调用列表
    
    Returns:
        格式化的日志字符串
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    lines = [
        f"## [{timestamp}] 会话: {session_id}",
        f"",
        f"**用户**: {user_message[:200]}{'...' if len(user_message) > 200 else ''}",
        f"",
        f"**助手**: {assistant_response[:200]}{'...' if len(assistant_response) > 200 else ''}",
    ]
    
    if tool_calls:
        lines.append("")
        lines.append(f"**工具调用** ({len(tool_calls)}):")
        for tc in tool_calls[:5]:  # 最多显示 5 个
            lines.append(f"- `{tc.get('name', 'unknown')}`")
        if len(tool_calls) > 5:
            lines.append(f"- ...还有 {len(tool_calls) - 5} 个")
    
    if skill_calls:
        lines.append("")
        lines.append(f"**Skill 调用** ({len(skill_calls)}):")
        for sc in skill_calls[:5]:
            lines.append(f"- `{sc.get('name', 'unknown')}`")
        if len(skill_calls) > 5:
            lines.append(f"- ...还有 {len(skill_calls) - 5} 个")
    
    lines.append("")
    lines.append("---")
    lines.append("")
    
    return "\n".join(lines)


def format_daily_summary(
    user_id: str,
    date: str,
    conversation_count: int,
    total_tokens: int,
    active_skills: List[str] = None
) -> str:
    """
    格式化每日摘要
    
    Args:
        user_id: 用户 ID
        date: 日期
        conversation_count: 对话次数
        total_tokens: 总 token 数
        active_skills: 使用的技能列表
    
    Returns:
        格式化的摘要字符串
    """
    lines = [
        f"## {date} 每日摘要",
        f"",
        f"- 对话次数: {conversation_count}",
        f"- Token 使用: {total_tokens:,}",
    ]
    
    if active_skills:
        lines.append(f"- 使用技能: {', '.join(active_skills)}")
    
    lines.append("")
    
    return "\n".join(lines)
