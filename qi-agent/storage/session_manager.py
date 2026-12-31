"""
会话管理 - 简化版：直接读写文件 + 列表缓存
跨节点安全：用 fcntl.flock 文件锁替代 threading.Lock，共享存储上跨进程互斥。
"""
import os
import json
import hashlib
import fcntl
import contextlib
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Callable, Dict, List, Optional, Any
from dataclasses import dataclass, field, fields as dataclass_fields
import threading
import time
import itertools
from loguru import logger

import config
from core.request_context import get_request_log_prefix
from storage.user_space import get_user_space
from core.execution_facts import render_execution_facts, strip_execution_fact_blocks
from core.file_io_executor import run_file_io


class SessionCorruptError(RuntimeError):
    """Existing session file cannot be decoded safely."""


def _storage_detail_enabled() -> bool:
    return bool(getattr(config, "DETAILED_FLOW_LOG_ENABLED", False))


def _storage_slow_threshold_ms() -> int:
    try:
        return max(0, int(getattr(config, "STORAGE_SLOW_LOG_THRESHOLD_MS", 1000)))
    except (TypeError, ValueError):
        return 1000


def _storage_stuck_threshold_ms() -> int:
    try:
        return max(0, int(getattr(config, "STORAGE_IN_PROGRESS_WARN_MS", 5000)))
    except (TypeError, ValueError):
        return 5000


def _storage_log(
    event: str,
    phase_cn: str,
    *,
    level: str = "info",
    log_prefix: str = "",
    **fields,
) -> None:
    parts = [event, f"phase_cn={phase_cn}"]
    for key, value in fields.items():
        if value is None:
            continue
        parts.append(f"{key}={value}")
    log_method = getattr(logger, level, logger.info)
    log_method(f"{log_prefix or get_request_log_prefix()}" + " ".join(parts))


_storage_watch_lock = threading.Lock()
_storage_active_stages: Dict[int, Dict[str, Any]] = {}
_storage_stage_ids = itertools.count(1)
_storage_watchdog_started = False


def _storage_watchdog_loop() -> None:
    while True:
        time.sleep(0.5)
        threshold_ms = _storage_stuck_threshold_ms()
        if threshold_ms <= 0:
            continue
        now = time.monotonic()
        stuck = []
        with _storage_watch_lock:
            for stage in _storage_active_stages.values():
                elapsed_ms = int((now - stage["started_at"]) * 1000)
                if not stage["warned"] and elapsed_ms >= threshold_ms:
                    stage["warned"] = True
                    stuck.append((dict(stage), elapsed_ms))
        for stage, elapsed_ms in stuck:
            _storage_log(
                f"{stage['category']}_STORAGE_STUCK",
                stage["phase_cn"],
                level="warning",
                log_prefix=stage["log_prefix"],
                phase=stage["event"].lower(),
                **stage["context"],
                elapsed_ms=elapsed_ms,
                threshold_ms=threshold_ms,
                status="in_progress",
            )


def _ensure_storage_watchdog() -> None:
    global _storage_watchdog_started
    with _storage_watch_lock:
        if _storage_watchdog_started:
            return
        _storage_watchdog_started = True
        thread = threading.Thread(
            target=_storage_watchdog_loop,
            name="session-storage-watchdog",
            daemon=True,
        )
        thread.start()


class _StorageStageWatch:
    """记录一个可能阻塞的存储阶段，并在长时间未返回时发出一次告警。"""

    def __init__(
        self,
        event: str,
        phase_cn: str,
        *,
        context: Optional[Dict[str, Any]] = None,
        category: str = "SESSION",
    ):
        self.event = event
        self.phase_cn = phase_cn
        self.context = dict(context or {})
        self.category = str(category or "SESSION").upper()
        self.started_at = time.monotonic()
        self.log_prefix = get_request_log_prefix()
        self.stage_id = next(_storage_stage_ids)
        self._finished = False

    def __enter__(self):
        threshold_ms = _storage_stuck_threshold_ms()
        if threshold_ms > 0:
            _ensure_storage_watchdog()
            with _storage_watch_lock:
                _storage_active_stages[self.stage_id] = {
                    "event": self.event,
                    "phase_cn": self.phase_cn,
                    "context": dict(self.context),
                    "category": self.category,
                    "started_at": self.started_at,
                    "log_prefix": self.log_prefix,
                    "warned": False,
                }
        if _storage_detail_enabled():
            _storage_log(
                f"{self.event}_START",
                self.phase_cn,
                level="info",
                log_prefix=self.log_prefix,
                phase=self.event.lower(),
                **self.context,
            )
        return self

    def finish(self, *, status: str = "ok", **fields) -> int:
        if self._finished:
            return int((time.monotonic() - self.started_at) * 1000)
        self._finished = True
        with _storage_watch_lock:
            _storage_active_stages.pop(self.stage_id, None)
        elapsed_ms = int((time.monotonic() - self.started_at) * 1000)
        merged = {**self.context, **fields, "elapsed_ms": elapsed_ms, "status": status}
        if status != "ok":
            _storage_log(
                f"{self.event}_FAILED",
                f"{self.phase_cn}失败",
                level="error",
                log_prefix=self.log_prefix,
                phase=self.event.lower(),
                **merged,
            )
        elif elapsed_ms >= _storage_slow_threshold_ms() and _storage_slow_threshold_ms() > 0:
            _storage_log(
                f"{self.category}_STORAGE_SLOW",
                self.phase_cn,
                level="warning",
                log_prefix=self.log_prefix,
                phase=self.event.lower(),
                **merged,
                threshold_ms=_storage_slow_threshold_ms(),
            )
        elif _storage_detail_enabled():
            _storage_log(
                f"{self.event}_DONE",
                self.phase_cn,
                level="info",
                log_prefix=self.log_prefix,
                phase=self.event.lower(),
                **merged,
            )
        return elapsed_ms

    def __exit__(self, exc_type, exc, tb):
        self.finish(
            status="error" if exc is not None else "ok",
            error_type=type(exc).__name__ if exc is not None else None,
        )
        return False


def _run_storage_stage(
    event: str,
    phase_cn: str,
    func: Callable[[], Any],
    *,
    context: Optional[Dict[str, Any]] = None,
    category: str = "SESSION",
) -> tuple:
    stage = _StorageStageWatch(event, phase_cn, context=context, category=category)
    stage.__enter__()
    try:
        result = func()
    except Exception as exc:
        stage.finish(status="error", error_type=type(exc).__name__)
        raise
    return result, stage.finish(status="ok")


# 通用 NAS/文件 I/O 链路可复用同一套慢阶段和卡住阶段观测语义。
StorageStageWatch = _StorageStageWatch
run_observed_storage_stage = _run_storage_stage
log_storage_event = _storage_log


class _TimedJsonWriter:
    """统计 json.dump 中真正调用底层文件 write 的时间。"""

    def __init__(self, file_handle):
        self.file_handle = file_handle
        self.write_seconds = 0.0

    def write(self, value):
        started_at = time.monotonic()
        try:
            return self.file_handle.write(value)
        finally:
            self.write_seconds += time.monotonic() - started_at


class _TimedJsonReader:
    """统计 json.load 中真正调用底层文件 read 的时间。"""

    def __init__(self, file_handle):
        self.file_handle = file_handle
        self.read_seconds = 0.0

    def read(self, *args, **kwargs):
        started_at = time.monotonic()
        try:
            return self.file_handle.read(*args, **kwargs)
        finally:
            self.read_seconds += time.monotonic() - started_at

    def __getattr__(self, name):
        return getattr(self.file_handle, name)


class _FileLock:
    """基于 fcntl.flock 的文件锁，跨进程/节点安全（共享存储）。"""

    def __init__(self, path: Path):
        _run_storage_stage(
            "SESSION_LOCK_DIRECTORY_PREPARE",
            "准备会话锁目录",
            lambda: path.parent.mkdir(parents=True, exist_ok=True),
            context={"lock_file": path.name},
        )
        self._path = path
        self._fd = None
        self.last_wait_ms = 0

    def acquire(self):
        started_at = time.monotonic()
        stage = _StorageStageWatch(
            "SESSION_LOCK_WAIT",
            "等待会话文件锁",
            context={"lock_file": self._path.name},
        )
        with stage:
            self._fd = open(self._path, 'w')
            fcntl.flock(self._fd, fcntl.LOCK_EX)
        self.last_wait_ms = int((time.monotonic() - started_at) * 1000)

    def release(self):
        if self._fd:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            self._fd.close()
            self._fd = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()


@dataclass
class Message:
    """消息"""
    role: str
    content: Any  # str 或 List[Dict]（OpenAI content parts 格式）
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    trace_id: str = ""
    reasoning: str = ""
    intermediate_steps: List[Dict] = field(default_factory=list)
    execution_facts: List[Dict] = field(default_factory=list)
    tool_calls: Optional[List[Dict]] = None
    tool_results: Optional[List[Dict]] = None
    timing: Dict = field(default_factory=dict)
    card: Optional[Dict] = None
    files: Optional[List[Dict[str, str]]] = None
    context_events: List[Dict] = field(default_factory=list)
    extra_fields: Dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict:
        result = dict(self.extra_fields)
        for field_info in dataclass_fields(self):
            if field_info.name == "extra_fields":
                continue
            value = getattr(self, field_info.name)
            if field_info.name in {"files", "context_events"} and not value:
                continue
            result[field_info.name] = value
        return result

    @classmethod
    def from_dict(cls, data: Dict) -> "Message":
        known_names = {
            field_info.name
            for field_info in dataclass_fields(cls)
            if field_info.name != "extra_fields"
        }
        known = {key: value for key, value in data.items() if key in known_names}
        extra = {key: value for key, value in data.items() if key not in known_names}
        return cls(**known, extra_fields=extra)


@dataclass
class Session:
    """会话"""
    session_id: str
    user_id: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_active: str = field(default_factory=lambda: datetime.now().isoformat())
    messages: List[Message] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    revision: int = 0
    extra_fields: Dict[str, Any] = field(default_factory=dict, repr=False)

    def add_message(
        self,
        role: str,
        content: Any,
        tool_calls: List[Dict] = None,
        tool_results: List[Dict] = None,
        trace_id: str = "",
        reasoning: str = "",
        intermediate_steps: List[Dict] = None,
        execution_facts: List[Dict] = None,
        timing: Dict = None,
        card: Dict = None,
        files: List[Dict[str, str]] = None,
        context_events: List[Dict] = None,
    ):
        """添加消息"""
        message = Message(
            role=role,
            content=content,
            trace_id=trace_id or "",
            reasoning=reasoning or "",
            intermediate_steps=intermediate_steps or [],
            execution_facts=execution_facts or [],
            tool_calls=tool_calls,
            tool_results=tool_results,
            timing=timing or {},
            card=card,
            files=files,
            context_events=context_events or [],
        )
        if role == "user" and not message.timing:
            message.timing = {
                "total": {
                    "started_at": message.timestamp,
                    "ended_at": message.timestamp,
                    "elapsed_ms": 0,
                }
            }
        self.messages.append(message)
        self.last_active = datetime.now().isoformat()

    def to_dict(self) -> Dict:
        result = dict(self.extra_fields)
        for field_info in dataclass_fields(self):
            if field_info.name == "extra_fields":
                continue
            value = getattr(self, field_info.name)
            if field_info.name == "messages":
                value = [message.to_dict() for message in value]
            result[field_info.name] = value
        return result

    @classmethod
    def from_dict(cls, data: Dict) -> "Session":
        known_names = {
            field_info.name
            for field_info in dataclass_fields(cls)
            if field_info.name != "extra_fields"
        }
        known = {key: value for key, value in data.items() if key in known_names}
        extra = {key: value for key, value in data.items() if key not in known_names}
        messages = []
        for m in known.get("messages", []):
            if isinstance(m, dict):
                messages.append(Message.from_dict(m))
        known["messages"] = messages
        if "revision" in known:
            try:
                known["revision"] = max(0, int(known["revision"]))
            except (TypeError, ValueError):
                known["revision"] = 0
        return cls(**known, extra_fields=extra)

    def save(self, path: Path, *, timing: Optional[Dict[str, int]] = None):
        """保存到文件（原子写入：先写临时文件再 rename）"""
        if not isinstance(timing, dict):
            timing = getattr(self, "_storage_timing_target", None)
        timing = timing if isinstance(timing, dict) else {}
        _, timing["directory_prepare_ms"] = _run_storage_stage(
            "SESSION_DIRECTORY_PREPARE",
            "准备会话存储目录",
            lambda: path.parent.mkdir(parents=True, exist_ok=True),
            context={"file_name": path.name},
        )
        # 固定的 ``.tmp`` 文件名在文件锁失效、运维脚本直接写入等异常场景下
        # 可能互相覆盖。唯一临时文件名让失败写入与正式文件彻底隔离。
        tmp_path = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
        )
        fsync_enabled = str(os.getenv("SESSION_FSYNC_ENABLED", "true")).strip().lower() in {
            "1", "true", "yes", "on",
        }
        try:
            payload, timing["payload_build_ms"] = _run_storage_stage(
                "SESSION_PAYLOAD_BUILD",
                "构建会话写入数据",
                self.to_dict,
                context={"file_name": path.name},
            )
            file_handle = None
            try:
                file_handle, timing["temp_open_ms"] = _run_storage_stage(
                    "SESSION_TEMP_OPEN",
                    "打开会话临时文件",
                    lambda: open(tmp_path, "w", encoding="utf-8"),
                    context={"file_name": path.name, "tmp_file": tmp_path.name},
                )
                timed_writer = _TimedJsonWriter(file_handle)
                _, serialize_write_ms = _run_storage_stage(
                    "SESSION_SERIALIZE_WRITE",
                    "序列化并写入会话临时文件",
                    lambda: json.dump(payload, timed_writer, ensure_ascii=False, indent=2),
                    context={
                        "file_name": path.name,
                        "tmp_file": tmp_path.name,
                    },
                )
                timing["write_ms"] = max(0, int(timed_writer.write_seconds * 1000))
                timing["serialize_ms"] = max(0, serialize_write_ms - timing["write_ms"])
                with contextlib.suppress(OSError, ValueError):
                    timing["output_bytes"] = max(0, int(file_handle.tell()))
                _, timing["flush_ms"] = _run_storage_stage(
                    "SESSION_FILE_FLUSH",
                    "刷新会话临时文件缓冲区",
                    file_handle.flush,
                    context={"file_name": path.name, "tmp_file": tmp_path.name},
                )
                timing["file_fsync_ms"] = 0
                if fsync_enabled:
                    _, timing["file_fsync_ms"] = _run_storage_stage(
                        "SESSION_FILE_FSYNC",
                        "会话临时文件刷盘",
                        lambda: os.fsync(file_handle.fileno()),
                        context={"file_name": path.name, "tmp_file": tmp_path.name},
                    )
            finally:
                if file_handle is not None:
                    _, timing["file_close_ms"] = _run_storage_stage(
                        "SESSION_FILE_CLOSE",
                        "关闭会话临时文件",
                        file_handle.close,
                        context={"file_name": path.name, "tmp_file": tmp_path.name},
                    )

            _, timing["rename_ms"] = _run_storage_stage(
                "SESSION_RENAME",
                "替换正式会话文件",
                lambda: os.replace(tmp_path, path),
                context={"file_name": path.name, "tmp_file": tmp_path.name},
            )
            timing["dir_fsync_ms"] = 0
            if fsync_enabled:
                # rename 的目录项也需要刷盘，才能提供更强的崩溃持久性。
                dir_fd, timing["dir_open_ms"] = _run_storage_stage(
                    "SESSION_DIR_OPEN",
                    "打开会话目录",
                    lambda: os.open(path.parent, os.O_RDONLY),
                    context={"file_name": path.name},
                )
                try:
                    _, timing["dir_fsync_ms"] = _run_storage_stage(
                        "SESSION_DIR_FSYNC",
                        "会话目录刷盘",
                        lambda: os.fsync(dir_fd),
                        context={"file_name": path.name},
                    )
                finally:
                    os.close(dir_fd)
        finally:
            def _cleanup_tmp():
                try:
                    tmp_path.unlink()
                    return True
                except FileNotFoundError:
                    return False

            _, timing["temp_cleanup_ms"] = _run_storage_stage(
                "SESSION_TEMP_CLEANUP",
                "清理会话临时文件",
                _cleanup_tmp,
                context={"file_name": path.name, "tmp_file": tmp_path.name},
            )

    @classmethod
    def load(cls, path: Path, *, timing: Optional[Dict[str, int]] = None) -> "Session":
        """从文件加载"""
        timing = timing if isinstance(timing, dict) else {}
        file_handle = None
        try:
            file_stat, timing["stat_ms"] = _run_storage_stage(
                "SESSION_FILE_STAT",
                "读取会话文件信息",
                path.stat,
                context={"file_name": path.name},
            )
            file_handle, timing["read_open_ms"] = _run_storage_stage(
                "SESSION_READ_OPEN",
                "打开会话文件",
                lambda: open(path, "r", encoding="utf-8"),
                context={"file_name": path.name},
            )
            timed_reader = _TimedJsonReader(file_handle)
            data, read_parse_ms = _run_storage_stage(
                "SESSION_READ_PARSE",
                "读取并解析会话文件",
                lambda: json.load(timed_reader),
                context={
                    "file_name": path.name,
                    "file_bytes": file_stat.st_size,
                },
            )
            timing["read_ms"] = max(0, int(timed_reader.read_seconds * 1000))
            timing["parse_ms"] = max(0, read_parse_ms - timing["read_ms"])
        finally:
            if file_handle is not None:
                _, timing["read_close_ms"] = _run_storage_stage(
                    "SESSION_READ_CLOSE",
                    "关闭会话读取文件",
                    file_handle.close,
                    context={"file_name": path.name},
                )
        return cls.from_dict(data)


class SessionManager:
    """简化版会话管理器：直接读写文件 + 列表缓存
    跨节点安全：read-modify-write 操作通过 _FileLock（fcntl.flock）保护，共享存储上跨进程互斥。
    """

    def __init__(self):
        # 列表缓存：user_id -> (timestamp, [sessions])
        self._list_cache: Dict[str, tuple] = {}
        self._list_cache_ttl = 30  # 30 秒过期
        self._list_cache_lock = threading.Lock()

    def _get_user_lock(self, user_id: str) -> _FileLock:
        """返回跨进程文件锁（共享存储上跨节点安全）。"""
        lock_path = get_user_space().get_sessions_path(user_id) / ".write.lock"
        return _FileLock(lock_path)

    def _get_session_lock(self, user_id: str, session_id: str) -> _FileLock:
        """返回单个 session 的跨进程文件锁，允许同用户不同 session 并发写。"""
        digest = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:16]
        lock_path = get_user_space().get_sessions_path(user_id) / f".session-{digest}.write.lock"
        return _FileLock(lock_path)

    def _get_session_path(self, user_id: str, session_id: str) -> Path:
        user_session_dir = get_user_space().get_sessions_path(user_id)
        return user_session_dir / f"{session_id}.json"

    def _get_cached_list(self, user_id: str) -> Optional[List[Dict]]:
        """获取缓存的 session 列表"""
        if user_id in self._list_cache:
            timestamp, sessions = self._list_cache[user_id]
            if time.time() - timestamp < self._list_cache_ttl:
                return sessions
        return None

    def _invalidate_list_cache(self, user_id: str):
        """使列表缓存失效"""
        with self._list_cache_lock:
            if user_id in self._list_cache:
                del self._list_cache[user_id]

    def create_session(self, user_id: str, session_id: str) -> Session:
        """创建新会话"""
        with self._get_user_lock(user_id):
            with self._get_session_lock(user_id, session_id):
                path = self._get_session_path(user_id, session_id)
                existing = self._load_session_strict(path)
                if existing:
                    return existing
                session = Session(session_id=session_id, user_id=user_id)
                session.save(path)
                self._invalidate_list_cache(user_id)
                return session

    def get_session(
        self,
        user_id: str,
        session_id: str,
        *,
        timing: Optional[Dict[str, int]] = None,
    ) -> Optional[Session]:
        """获取会话"""
        timing = timing if isinstance(timing, dict) else {}
        path = self._get_session_path(user_id, session_id)
        exists, timing["path_check_ms"] = _run_storage_stage(
            "SESSION_PATH_CHECK",
            "检查会话文件是否存在",
            path.exists,
            context={"file_name": path.name},
        )
        if exists:
            try:
                return Session.load(path, timing=timing)
            except Exception as e:
                logger.error(f"[SessionManager] 加载会话失败: user_id={user_id}, session_id={session_id}, error={e}")
                return None
        return None

    @staticmethod
    def _load_session_strict(path: Path) -> Optional[Session]:
        """Load a session without converting corruption into a missing session."""
        if not path.exists():
            return None
        try:
            return Session.load(path)
        except Exception as exc:
            raise SessionCorruptError(f"Existing session could not be loaded: {path}") from exc

    async def get_session_async(
        self,
        user_id: str,
        session_id: str,
        *,
        operation: str = "session_prepare",
        log_prefix: str = "",
    ) -> Optional[Session]:
        """在线程池读取 Session，并固定输出一次可检索的中文阶段汇总。"""
        submitted_at = time.monotonic()
        thread_entered = threading.Event()

        def _load():
            thread_entered.set()
            thread_entered_at = time.monotonic()
            timing: Dict[str, int] = {
                "thread_queue_wait_ms": max(0, int((thread_entered_at - submitted_at) * 1000)),
            }
            status = "ok"
            try:
                session = self.get_session(user_id, session_id, timing=timing)
                status = "found" if session is not None else "not_found"
                return session
            finally:
                thread_execution_ms = int((time.monotonic() - thread_entered_at) * 1000)
                total_ms = int((time.monotonic() - submitted_at) * 1000)
                numeric_phases = {
                    key: value
                    for key, value in timing.items()
                    if key.endswith("_ms") and isinstance(value, int)
                }
                slowest_phase = max(numeric_phases, key=numeric_phases.get) if numeric_phases else "none"
                _storage_log(
                    "SESSION_LOAD_DONE",
                    "会话读取完成",
                    level="info",
                    log_prefix=log_prefix,
                    user_id=user_id,
                    session_id=session_id,
                    operation=operation,
                    status=status,
                    total_ms=total_ms,
                    thread_execution_ms=thread_execution_ms,
                    slowest_phase=slowest_phase,
                    slowest_phase_ms=numeric_phases.get(slowest_phase, 0),
                    **numeric_phases,
                )

        load_task = asyncio.create_task(
            asyncio.to_thread(_load),
            name=f"session-load:{user_id}:{session_id}",
        )
        stuck_threshold_ms = _storage_stuck_threshold_ms()
        if stuck_threshold_ms > 0:
            done, _ = await asyncio.wait(
                {load_task},
                timeout=stuck_threshold_ms / 1000,
            )
            if not done:
                phase_cn = (
                    "会话读取线程正在执行，存储操作仍未完成"
                    if thread_entered.is_set()
                    else "等待会话读取线程仍未完成"
                )
                _storage_log(
                    "SESSION_THREAD_QUEUE_STUCK",
                    phase_cn,
                    level="warning",
                    log_prefix=log_prefix,
                    user_id=user_id,
                    session_id=session_id,
                    operation=operation,
                    thread_entered=thread_entered.is_set(),
                    elapsed_ms=int((time.monotonic() - submitted_at) * 1000),
                    threshold_ms=stuck_threshold_ms,
                    status="in_progress",
                )
        return await load_task

    @staticmethod
    def _bump_revision(session: Session) -> int:
        try:
            current = max(0, int(getattr(session, "revision", 0) or 0))
        except (TypeError, ValueError):
            current = 0
        session.revision = current + 1
        return session.revision

    def _save_session_locked(self, session: Session):
        path = self._get_session_path(session.user_id, session.session_id)
        self._bump_revision(session)
        session.save(path)
        self._invalidate_list_cache(session.user_id)

    def save_session(self, session: Session):
        """Save a session under its cross-process lock."""
        with self._get_session_lock(session.user_id, session.session_id):
            self._save_session_locked(session)

    def update_session(
        self,
        user_id: str,
        session_id: str,
        updater: Callable[[Session], Any],
        *,
        create_if_missing: bool = False,
    ) -> bool:
        """
        在同一个 session 文件锁内执行 read-modify-write。

        create_if_missing=True 时，会在锁内创建空会话后再执行 updater。
        updater 返回 False 表示不保存；其他返回值都会保存 session。
        """
        with self._get_session_lock(user_id, session_id):
            session = self._load_session_strict(self._get_session_path(user_id, session_id))
            created = False
            if not session:
                if not create_if_missing:
                    return False
                session = Session(session_id=session_id, user_id=user_id)
                created = True
            should_save = updater(session)
            if should_save is False and not created:
                return True
            path = self._get_session_path(session.user_id, session.session_id)
            self._bump_revision(session)
            session.save(path)
            self._invalidate_list_cache(session.user_id)
            return True

    async def update_session_async(
        self,
        user_id: str,
        session_id: str,
        updater: Callable[[Session], Any],
        *,
        create_if_missing: bool = False,
    ) -> bool:
        """异步上下文中使用的 read-modify-write，避免文件锁阻塞事件循环。"""
        return await asyncio.to_thread(
            self.update_session,
            user_id,
            session_id,
            updater,
            create_if_missing=create_if_missing,
        )

    @staticmethod
    def _append_context_event_to_message(message: Message, event: Dict) -> bool:
        """Append one frontend event to an assistant message exactly once."""
        if not isinstance(event, dict) or message.role != "assistant":
            return False
        event_id = str(event.get("event_id") or "").strip()
        content = str(event.get("content") or "").strip()
        if not event_id or not content:
            return False
        if any(
            isinstance(existing, dict)
            and str(existing.get("event_id") or "").strip() == event_id
            for existing in (message.context_events or [])
        ):
            return False

        if isinstance(message.content, str):
            base = message.content.rstrip()
            message.content = f"{base}\n\n{content}" if base else content
        elif isinstance(message.content, list):
            message.content = list(message.content)
            message.content.append({"type": "text", "text": content})
        else:
            base = str(message.content or "").rstrip()
            message.content = f"{base}\n\n{content}" if base else content

        stored_event = dict(event)
        stored_event.setdefault("attached_at", datetime.now().isoformat())
        message.context_events = list(message.context_events or [])
        message.context_events.append(stored_event)
        return True

    @classmethod
    def _apply_pending_context_events(
        cls,
        session: Session,
        trace_id: str,
        assistant_message: Optional[Message] = None,
    ) -> int:
        """Merge events received before the assistant message was committed."""
        normalized_trace_id = str(trace_id or "").strip()
        if not normalized_trace_id or not isinstance(session.metadata, dict):
            return 0
        pending = session.metadata.get("pending_context_events") or {}
        events = pending.get(normalized_trace_id) if isinstance(pending, dict) else None
        if not isinstance(events, list) or not events:
            return 0
        target = assistant_message or next(
            (
                message
                for message in reversed(session.messages)
                if message.role == "assistant" and message.trace_id == normalized_trace_id
            ),
            None,
        )
        if target is None:
            return 0

        applied = sum(
            1 for event in events
            if cls._append_context_event_to_message(target, event)
        )
        pending.pop(normalized_trace_id, None)
        if pending:
            session.metadata["pending_context_events"] = pending
        else:
            session.metadata.pop("pending_context_events", None)
        return applied

    def append_context_event(
        self,
        user_id: str,
        session_id: str,
        trace_id: str,
        event: Dict,
        *,
        create_if_missing: bool = True,
    ) -> str:
        """Attach a frontend event to a turn under the session file lock."""
        normalized_trace_id = str(trace_id or "").strip()
        event_id = str((event or {}).get("event_id") or "").strip()
        if not normalized_trace_id or not event_id:
            raise ValueError("trace_id and event_id are required")

        with self._get_session_lock(user_id, session_id):
            session = self._load_session_strict(self._get_session_path(user_id, session_id))
            if not session:
                if not create_if_missing:
                    return "not_found"
                session = Session(session_id=session_id, user_id=user_id)

            for message in session.messages:
                if any(
                    isinstance(existing, dict)
                    and str(existing.get("event_id") or "").strip() == event_id
                    for existing in (message.context_events or [])
                ):
                    return "duplicate_ignored"

            if not isinstance(session.metadata, dict):
                session.metadata = {}
            legacy_events = [
                existing
                for existing in (session.metadata.get("frontend_context_events") or [])
                if isinstance(existing, dict)
            ]
            legacy_event = next(
                (
                    existing
                    for existing in legacy_events
                    if str(existing.get("event_id") or "").strip() == event_id
                ),
                None,
            )
            pending = session.metadata.get("pending_context_events") or {}
            if isinstance(pending, dict):
                for pending_events in pending.values():
                    if any(
                        isinstance(existing, dict)
                        and str(existing.get("event_id") or "").strip() == event_id
                        for existing in (pending_events or [])
                    ):
                        return "duplicate_ignored"

            target = next(
                (
                    message
                    for message in reversed(session.messages)
                    if message.role == "assistant" and message.trace_id == normalized_trace_id
                ),
                None,
            )
            if target is not None:
                self._append_context_event_to_message(target, legacy_event or event)
                if legacy_event is not None:
                    session.metadata["frontend_context_events"] = [
                        existing
                        for existing in legacy_events
                        if str(existing.get("event_id") or "").strip() != event_id
                    ]
                session.last_active = datetime.now().isoformat()
                session.save(self._get_session_path(user_id, session_id))
                self._invalidate_list_cache(user_id)
                return "attached"

            pending = session.metadata.setdefault("pending_context_events", {})
            pending.setdefault(normalized_trace_id, []).append(dict(legacy_event or event))
            if legacy_event is not None:
                session.metadata["frontend_context_events"] = [
                    existing
                    for existing in legacy_events
                    if str(existing.get("event_id") or "").strip() != event_id
                ]
            session.last_active = datetime.now().isoformat()
            session.save(self._get_session_path(user_id, session_id))
            self._invalidate_list_cache(user_id)
            return "pending"

    async def append_context_event_async(
        self,
        user_id: str,
        session_id: str,
        trace_id: str,
        event: Dict,
        *,
        create_if_missing: bool = True,
    ) -> str:
        return await asyncio.to_thread(
            self.append_context_event,
            user_id,
            session_id,
            trace_id,
            event,
            create_if_missing=create_if_missing,
        )

    def claim_side_effect(self, user_id: str, session_id: str, key: str) -> tuple[str, str]:
        """Atomically claim a persistent side effect for one request/tool key."""
        normalized_key = str(key or "").strip()
        if not normalized_key:
            return "disabled", ""
        with self._get_session_lock(user_id, session_id):
            path = self._get_session_path(user_id, session_id)
            session = self._load_session_strict(path)
            if session is None:
                return "disabled", ""
            if not isinstance(session.metadata, dict):
                session.metadata = {}
            records = session.metadata.setdefault("side_effects", {})
            record = records.get(normalized_key)
            if isinstance(record, dict):
                status = str(record.get("status") or "").strip().lower()
                if status == "completed":
                    return "completed", str(record.get("result") or "")
                if status == "running":
                    return "running", ""
            records[normalized_key] = {
                "status": "running",
                "started_at": datetime.now().isoformat(),
            }
            session.save(path)
            self._invalidate_list_cache(user_id)
            return "claimed", ""

    def complete_side_effect(
        self,
        user_id: str,
        session_id: str,
        key: str,
        result: str,
        *,
        success: bool,
    ) -> None:
        normalized_key = str(key or "").strip()
        if not normalized_key:
            return
        with self._get_session_lock(user_id, session_id):
            path = self._get_session_path(user_id, session_id)
            session = self._load_session_strict(path)
            if session is None:
                return
            if not isinstance(session.metadata, dict):
                session.metadata = {}
            records = session.metadata.setdefault("side_effects", {})
            if success:
                records[normalized_key] = {
                    "status": "completed",
                    "result": str(result or ""),
                    "completed_at": datetime.now().isoformat(),
                }
            else:
                records.pop(normalized_key, None)
            session.save(path)
            self._invalidate_list_cache(user_id)

    async def claim_side_effect_async(self, user_id: str, session_id: str, key: str) -> tuple[str, str]:
        return await asyncio.to_thread(self.claim_side_effect, user_id, session_id, key)

    async def complete_side_effect_async(
        self,
        user_id: str,
        session_id: str,
        key: str,
        result: str,
        *,
        success: bool,
    ) -> None:
        await asyncio.to_thread(
            self.complete_side_effect,
            user_id,
            session_id,
            key,
            result,
            success=success,
        )

    def commit_turn(
        self,
        user_id: str,
        session_id: str,
        *,
        trace_id: str,
        idempotency_key: str = "",
        user_content: Any,
        assistant_content: Any,
        user_files: Optional[List[Dict[str, str]]] = None,
        assistant_tool_calls: Optional[List[Dict]] = None,
        assistant_tool_results: Optional[List[Dict]] = None,
        assistant_reasoning: str = "",
        assistant_intermediate_steps: Optional[List[Dict]] = None,
        assistant_execution_facts: Optional[List[Dict]] = None,
        assistant_timing: Optional[Dict] = None,
        assistant_card: Optional[Dict] = None,
        metadata_updater: Optional[Callable[[Session], Any]] = None,
        expected_revision: Optional[int] = None,
        create_if_missing: bool = True,
        _thread_submitted_at: Optional[float] = None,
    ) -> Optional[Session]:
        """在一次跨进程锁内原子提交完整对话轮次。

        ``idempotency_key`` 优先承担幂等键，未提供时兼容使用 ``trace_id``。
        相同键已经同时存在 user/assistant 消息时直接返回，不重复追加，也不重放
        metadata 更新。提交前始终读取锁内的最新 Session，因此不会用请求开始时的
        旧快照覆盖其他进程刚提交的消息。
        """
        commit_started_at = time.monotonic()
        total_started_at = _thread_submitted_at or commit_started_at
        thread_queue_wait_ms = (
            max(0, int((commit_started_at - _thread_submitted_at) * 1000))
            if _thread_submitted_at is not None
            else 0
        )
        context = {
            "user_id": user_id,
            "session_id": session_id,
            "operation": "commit_turn",
        }
        _storage_log(
            "SESSION_COMMIT_START",
            "会话提交开始",
            thread_queue_wait_ms=thread_queue_wait_ms,
            **context,
        )
        lock = self._get_session_lock(user_id, session_id)
        storage_timing: Dict[str, int] = {}
        status = "error"
        failed_stage = "lock_or_read"
        try:
            with lock:
                path = self._get_session_path(user_id, session_id)
                session = self._load_session_strict(path)
                if not session:
                    # get_session 为兼容旧接口会把解析/读取错误转换为 None；提交路径不能
                    # 把“已有但暂时读失败”误判为新会话后覆盖原文件。
                    if path.exists():
                        raise SessionCorruptError(
                            f"Existing session could not be loaded: user={user_id}, session={session_id}"
                        )
                    if not create_if_missing:
                        status = "skipped"
                        return None
                    session = Session(session_id=session_id, user_id=user_id)

                normalized_trace_id = str(trace_id or "").strip()
                normalized_idempotency_key = str(idempotency_key or normalized_trace_id).strip()
                if len(normalized_idempotency_key) > 256:
                    normalized_idempotency_key = hashlib.sha256(
                        normalized_idempotency_key.encode("utf-8")
                    ).hexdigest()

                def _matches_turn(message: Message) -> bool:
                    stored_key = str(message.extra_fields.get("request_id") or "").strip()
                    if normalized_idempotency_key and stored_key:
                        return stored_key == normalized_idempotency_key
                    return bool(normalized_trace_id and message.trace_id == normalized_trace_id)

                existing_roles = {
                    message.role
                    for message in session.messages
                    if _matches_turn(message)
                }
                if {"user", "assistant"}.issubset(existing_roles):
                    pending_for_turn = (
                        session.metadata.get("pending_context_events", {}).get(normalized_trace_id)
                        if isinstance(session.metadata, dict)
                        and isinstance(session.metadata.get("pending_context_events"), dict)
                        else None
                    )
                    pending_applied = self._apply_pending_context_events(
                        session,
                        normalized_trace_id,
                    )
                    if pending_applied or pending_for_turn:
                        self._bump_revision(session)
                        session.save(path)
                        self._invalidate_list_cache(user_id)
                    status = "idempotent_hit"
                    return session

                actual_revision = max(0, int(getattr(session, "revision", 0) or 0))
                revision_drifted = (
                    expected_revision is not None
                    and actual_revision != max(0, int(expected_revision))
                )
                if revision_drifted:
                    _storage_log(
                        "SESSION_REVISION_DRIFT",
                        "检测到会话版本号漂移，保护最新状态不被旧快照覆盖",
                        level="warning",
                        expected_revision=int(expected_revision),
                        actual_revision=actual_revision,
                        trace_id=normalized_trace_id,
                        **context,
                    )

                metadata_started_at = time.monotonic()
                if "user" not in existing_roles:
                    session.add_message(
                        "user",
                        user_content,
                        trace_id=normalized_trace_id,
                        files=user_files,
                    )
                    if normalized_idempotency_key:
                        session.messages[-1].extra_fields["request_id"] = normalized_idempotency_key
                if "assistant" not in existing_roles:
                    session.add_message(
                        "assistant",
                        assistant_content,
                        tool_calls=assistant_tool_calls,
                        tool_results=assistant_tool_results,
                        trace_id=normalized_trace_id,
                        reasoning=assistant_reasoning,
                        intermediate_steps=assistant_intermediate_steps,
                        execution_facts=assistant_execution_facts,
                        timing=assistant_timing,
                        card=assistant_card,
                    )
                    if normalized_idempotency_key:
                        session.messages[-1].extra_fields["request_id"] = normalized_idempotency_key

                self._apply_pending_context_events(session, normalized_trace_id)

                if metadata_updater is not None:
                    session._revision_drifted = revision_drifted
                    try:
                        metadata_updater(session)
                    finally:
                        with contextlib.suppress(AttributeError):
                            delattr(session, "_revision_drifted")
                storage_timing["metadata_ms"] = int((time.monotonic() - metadata_started_at) * 1000)

                failed_stage = "session_save"
                self._bump_revision(session)
                session._storage_timing_target = storage_timing
                try:
                    session.save(path)
                finally:
                    with contextlib.suppress(AttributeError):
                        delattr(session, "_storage_timing_target")
                self._invalidate_list_cache(user_id)
                status = "ok"
                return session
        except Exception as exc:
            _storage_log(
                "SESSION_COMMIT_FAILED",
                "会话提交失败",
                level="error",
                total_ms=int((time.monotonic() - total_started_at) * 1000),
                thread_queue_wait_ms=thread_queue_wait_ms,
                lock_wait_ms=lock.last_wait_ms,
                failed_stage=failed_stage,
                error_type=type(exc).__name__,
                status="error",
                **context,
            )
            raise
        finally:
            total_ms = int((time.monotonic() - total_started_at) * 1000)
            if status != "error":
                numeric_phases = {
                    key: value
                    for key, value in {
                        "thread_queue_wait_ms": thread_queue_wait_ms,
                        "lock_wait_ms": lock.last_wait_ms,
                        **storage_timing,
                    }.items()
                    if key.endswith("_ms") and isinstance(value, int)
                }
                slowest_phase = max(numeric_phases, key=numeric_phases.get) if numeric_phases else "none"
                _storage_log(
                    "SESSION_COMMIT_DONE",
                    "会话落盘完成",
                    total_ms=total_ms,
                    status=status,
                    revision=getattr(session, "revision", 0) if "session" in locals() and session else 0,
                    message_count=len(session.messages) if "session" in locals() and session else 0,
                    slowest_phase=slowest_phase,
                    slowest_phase_ms=numeric_phases.get(slowest_phase, 0),
                    **numeric_phases,
                    output_bytes=storage_timing.get("output_bytes", 0),
                    fsync_enabled=str(os.getenv("SESSION_FSYNC_ENABLED", "true")).strip().lower() in {
                        "1", "true", "yes", "on",
                    },
                    **context,
                )

    async def commit_turn_async(self, *args, **kwargs) -> Optional[Session]:
        """异步提交完整轮次，避免 NAS 文件锁和文件 I/O 阻塞事件循环。"""
        submitted_at = time.monotonic()
        thread_entered = threading.Event()
        kwargs = dict(kwargs)
        kwargs["_thread_submitted_at"] = submitted_at

        def _commit():
            thread_entered.set()
            return self.commit_turn(*args, **kwargs)

        commit_task = asyncio.create_task(
            asyncio.to_thread(_commit),
            name="session-commit",
        )
        stuck_threshold_ms = _storage_stuck_threshold_ms()
        if stuck_threshold_ms > 0:
            done, _ = await asyncio.wait(
                {commit_task},
                timeout=stuck_threshold_ms / 1000,
            )
            if not done:
                phase_cn = (
                    "会话提交线程正在执行，存储操作仍未完成"
                    if thread_entered.is_set()
                    else "等待会话提交线程仍未完成"
                )
                _storage_log(
                    "SESSION_THREAD_QUEUE_STUCK",
                    phase_cn,
                    level="warning",
                    user_id=kwargs.get("user_id", args[0] if args else ""),
                    session_id=kwargs.get("session_id", args[1] if len(args) > 1 else ""),
                    operation="commit_turn",
                    thread_entered=thread_entered.is_set(),
                    elapsed_ms=int((time.monotonic() - submitted_at) * 1000),
                    threshold_ms=stuck_threshold_ms,
                    status="in_progress",
                )
        return await commit_task

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """删除会话"""
        try:
            with self._get_user_lock(user_id):
                with self._get_session_lock(user_id, session_id):
                    path = self._get_session_path(user_id, session_id)
                    session = self._load_session_strict(path)
                    metadata = session.metadata if session else {}
                    if metadata.get("workflow_turn") or any(
                        record.get("status") in {"submitting", "needs_reconciliation"}
                        for record in (metadata.get("workflow_operations") or {}).values()
                    ):
                        return False
                    if metadata.get("workflow_run") and any(
                        record.get("status") == "running" for record in (metadata.get("side_effects") or {}).values()
                    ):
                        return False
                    if path.exists():
                        os.remove(path)
                    self._invalidate_list_cache(user_id)
                    return True
        except Exception as e:
            logger.error(f"[SessionManager] 删除会话失败: user_id={user_id}, session_id={session_id}, error={e}")
            return False

    def list_sessions(self, user_id: str) -> List[str]:
        """列出用户所有会话 ID"""
        user_session_dir = get_user_space().get_sessions_path(user_id)
        if not user_session_dir.exists():
            return []
        return sorted([f.stem for f in user_session_dir.glob("*.json")])

    def list_sessions_with_title(self, user_id: str) -> List[Dict]:
        """列出用户所有会话（包含标题）"""
        # 先查缓存
        cached = self._get_cached_list(user_id)
        if cached is not None:
            return cached

        user_session_dir = get_user_space().get_sessions_path(user_id)
        if not user_session_dir.exists():
            return []

        result = []
        for file in sorted(user_session_dir.glob("*.json")):
            session_id = file.stem
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                messages = data.get("messages", [])
                first_user_content = next((msg.get("content", "") for msg in messages if msg.get("role") == "user"), "")
                if isinstance(first_user_content, list):
                    title = " ".join(
                        p.get("text", "") for p in first_user_content
                        if isinstance(p, dict) and p.get("type") == "text"
                    ) or "[多模态消息]"
                else:
                    title = first_user_content or "[无标题]"
            except Exception:
                title = "[加载失败]"

            result.append({"session_id": session_id, "title": title[:100]})

        # 写入缓存
        with self._list_cache_lock:
            self._list_cache[user_id] = (time.time(), result)

        return result

    async def list_sessions_with_title_async(self, user_id: str) -> List[Dict]:
        """Run the synchronous session listing off the asyncio event loop."""
        return await run_file_io(
            self.list_sessions_with_title,
            user_id,
            operation="session_list",
        )

    def add_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: Any,
        tool_calls: List[Dict] = None,
        tool_results: List[Dict] = None,
        trace_id: str = "",
        reasoning: str = "",
        intermediate_steps: List[Dict] = None,
        execution_facts: List[Dict] = None,
        timing: Dict = None,
        card: Dict = None,
        files: List[Dict[str, str]] = None,
        context_events: List[Dict] = None,
    ) -> bool:
        """添加消息到会话"""
        with self._get_session_lock(user_id, session_id):
            session = self._load_session_strict(self._get_session_path(user_id, session_id))
            if not session:
                return False
            session.add_message(
                role,
                content,
                tool_calls,
                tool_results,
                trace_id=trace_id,
                reasoning=reasoning,
                intermediate_steps=intermediate_steps,
                execution_facts=execution_facts,
                timing=timing,
                card=card,
                context_events=context_events,
                files=files,
            )
            self._save_session_locked(session)
            return True

    def get_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int = 50,
        include_tool_history: bool = False,
        include_execution_facts: bool = False,
        included_tool_names: Optional[Any] = None,
        max_tool_calls_per_assistant_message: Optional[int] = None,
        history_summary: str = None,
        exclude_latest_user: bool = False
    ) -> List[Dict]:
        """获取会话消息。

        默认只返回 user/assistant 的自然语言历史，避免把旧的工具调用轨迹重新注入
        LLM 上下文，导致后续请求模仿旧工具流或过早 finish。完整工具审计数据仍保留
        在 session 文件中，需要复现 OpenAI tool 消息时可显式启用 include_tool_history。

        如果提供 history_summary，会作为一条 synthetic assistant 消息插入结果列表头部，
        用于滑动窗口摘要场景。
        """
        session = self.get_session(user_id, session_id)
        if not session:
            return []
        return self.get_messages_from_session(
            session,
            limit=limit,
            include_tool_history=include_tool_history,
            include_execution_facts=include_execution_facts,
            included_tool_names=included_tool_names,
            max_tool_calls_per_assistant_message=max_tool_calls_per_assistant_message,
            history_summary=history_summary,
            exclude_latest_user=exclude_latest_user,
        )

    def get_messages_from_session(
        self,
        session: Session,
        limit: int = 50,
        include_tool_history: bool = False,
        include_execution_facts: bool = False,
        included_tool_names: Optional[Any] = None,
        max_tool_calls_per_assistant_message: Optional[int] = None,
        history_summary: str = None,
        exclude_latest_user: bool = False,
    ) -> List[Dict]:
        """从已加载的 Session 构造历史，不再触发 NAS 读取。"""
        messages = session.messages[-limit:]
        if exclude_latest_user and messages and messages[-1].role == "user":
            messages = messages[:-1]
        result = []

        if history_summary:
            result.append({
                "role": "assistant",
                "content": (
                    "[历史对话摘要] 以下是更早对话的摘要，仅作为背景，不代表当前用户请求：\n"
                    f"{strip_execution_fact_blocks(history_summary)}"
                ),
            })
        included_names = self._normalize_included_tool_names(included_tool_names)
        execution_facts = []
        for msg in messages:
            if include_execution_facts and msg.role == "assistant" and msg.execution_facts:
                execution_facts.extend(msg.execution_facts)
            content = self._history_message_content(msg.role, msg.content)
            if include_tool_history and msg.role == "assistant" and msg.tool_calls:
                tool_pairs = self._select_tool_history_pairs(
                    msg.tool_calls,
                    msg.tool_results or [],
                    included_names,
                    max_tool_calls_per_assistant_message,
                )
                if not tool_pairs:
                    result.append({"role": msg.role, "content": content})
                    continue

                openai_tool_calls = []
                call_ids = []
                for original_index, tc, tr in tool_pairs:
                    name = str(tc.get("name", "")).strip()
                    arguments = self._normalize_tool_arguments(tc.get("input", "{}"))
                    call_id = str(
                        tc.get("tool_call_id")
                        or tr.get("tool_call_id")
                        or ""
                    ).strip()
                    if not call_id:
                        raw = json.dumps(
                            {"name": name, "input": arguments, "index": original_index},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        call_id = hashlib.md5(raw.encode()).hexdigest()[:12]
                    call_ids.append(call_id)
                    openai_tool_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments
                        }
                    })
                result.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": openai_tool_calls
                })
                for i, (_, _, tr) in enumerate(tool_pairs):
                    result.append({
                        "role": "tool",
                        "tool_call_id": call_ids[i],
                        "content": str(tr.get("output", ""))
                    })
            else:
                result.append({"role": msg.role, "content": content})
        rendered_facts = render_execution_facts(execution_facts)
        if rendered_facts:
            result.insert(0, {"role": "system", "content": rendered_facts})
        return result

    @staticmethod
    def _history_message_content(role: str, content: Any) -> Any:
        if role != "assistant":
            return content
        if isinstance(content, str):
            return strip_execution_fact_blocks(content)
        if not isinstance(content, list):
            return content
        cleaned_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                cloned = dict(part)
                cloned["text"] = strip_execution_fact_blocks(cloned.get("text") or "")
                cleaned_parts.append(cloned)
            else:
                cleaned_parts.append(part)
        return cleaned_parts

    @staticmethod
    def _normalize_included_tool_names(included_tool_names) -> Optional[set]:
        if included_tool_names is None:
            return None
        if isinstance(included_tool_names, str):
            items = included_tool_names.split(",")
        else:
            try:
                items = list(included_tool_names)
            except TypeError:
                items = [included_tool_names]
        return {
            str(item).strip().lower()
            for item in items
            if str(item).strip()
        }

    @staticmethod
    def _normalize_tool_arguments(arguments) -> str:
        if arguments is None:
            return "{}"
        if isinstance(arguments, (dict, list)):
            arguments = json.dumps(arguments, ensure_ascii=False)
        else:
            arguments = str(arguments)
        while arguments.endswith('```') or arguments.endswith('---'):
            if arguments.endswith('```'):
                arguments = arguments[:-3].strip()
            elif arguments.endswith('---'):
                arguments = arguments[:-3].strip()
        return arguments

    @staticmethod
    def _select_tool_history_pairs(
        tool_calls: List[Dict],
        tool_results: List[Dict],
        included_tool_names: Optional[set],
        max_tool_calls_per_assistant_message: Optional[int],
    ) -> List[tuple]:
        pairs = []
        results_by_call_id = {
            str(result.get("tool_call_id") or "").strip(): result
            for result in tool_results or []
            if isinstance(result, dict)
            and str(result.get("tool_call_id") or "").strip()
        }
        for index, tool_call in enumerate(tool_calls or []):
            if not isinstance(tool_call, dict):
                continue
            name = str(tool_call.get("name", "")).strip()
            normalized_name = name.lower()
            if not normalized_name:
                continue
            # emit_card 的 input 包含完整卡片 payload；卡片单独持久化回放，
            # 工具轨迹无论白名单配置如何都不得重新注入 LLM 上下文。
            if normalized_name == "emit_card":
                continue
            if included_tool_names is not None and normalized_name not in included_tool_names:
                continue
            tool_call_id = str(tool_call.get("tool_call_id") or "").strip()
            if tool_call_id:
                tool_result = results_by_call_id.get(tool_call_id)
                if not isinstance(tool_result, dict):
                    continue
            else:
                # 旧 Session 没有稳定 ID，只能保留原有的按位置兼容逻辑。
                if index >= len(tool_results) or not isinstance(tool_results[index], dict):
                    continue
                tool_result = tool_results[index]
            result_name = str(tool_result.get("name", "")).strip().lower()
            if result_name and result_name != normalized_name:
                continue
            pairs.append((index, tool_call, tool_result))

        if max_tool_calls_per_assistant_message is None:
            return pairs
        try:
            max_calls = int(max_tool_calls_per_assistant_message)
        except (TypeError, ValueError):
            return pairs
        if max_calls <= 0:
            return []
        return pairs[-max_calls:]

    def get_cache_stats(self) -> Dict:
        """获取缓存统计（简化版：返回列表缓存状态）"""
        with self._list_cache_lock:
            return {
                "list_cache_count": len(self._list_cache),
                "list_cache_ttl": self._list_cache_ttl
            }

    def flush_all(self):
        """空方法：直接写磁盘模式不需要刷盘，保留接口兼容"""
        pass

    def cleanup_idle_locks(self, max_idle_seconds: int = 3600):
        """文件锁按需创建、无状态，无需清理。保留接口兼容。"""
        pass


# 全局实例
_session_manager: Optional[SessionManager] = None


def get_session_manager() -> SessionManager:
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager
