"""In-memory approval lifecycle for guarded tool execution."""
from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import config
from storage.user_space import get_user_space


logger = logging.getLogger(__name__)


class ApprovalDecision(str, Enum):
    APPROVED = "approved"
    DENIED = "denied"
    TIMEOUT = "timeout"


@dataclass
class PendingApproval:
    request_id: str
    session_id: str
    user_id: str
    trace_id: str
    tool_call_id: str
    tool_name: str
    tool_input: Dict[str, Any]
    created_at: float
    timeout_seconds: float
    future: Optional[asyncio.Future] = None
    status: str = "pending"
    reason: str = ""
    resolved_at: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "trace_id": self.trace_id,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "created_at": self.created_at,
            "timeout_seconds": self.timeout_seconds,
            "status": self.status,
            "reason": self.reason,
            "resolved_at": self.resolved_at,
            "extra": self.extra,
        }


@dataclass
class ApprovalScanStats:
    scanned_json_count: int = 0
    invalid_json_count: int = 0
    expired_count: int = 0
    deleted_count: int = 0
    scan_ms: int = 0


@dataclass
class ApprovalScanResult:
    pending: List[PendingApproval] = field(default_factory=list)
    stats: ApprovalScanStats = field(default_factory=ApprovalScanStats)


@dataclass
class ApprovalPrepareResult:
    cancelled_count: int = 0
    scan_stats: ApprovalScanStats = field(default_factory=ApprovalScanStats)


@dataclass
class ApprovalWriteStats:
    path_prepare_ms: int = 0
    lock_wait_ms: int = 0
    serialize_ms: int = 0
    tmp_write_ms: int = 0
    replace_ms: int = 0


def _elapsed_ms(started_at: float) -> int:
    return max(0, int((time.monotonic() - started_at) * 1000))


def _safe_log_info(message: str, *args) -> None:
    try:
        logger.info(message, *args)
    except Exception:
        pass


def _coerce_approval_decision(status: str) -> Optional[ApprovalDecision]:
    try:
        decision = ApprovalDecision(str(status or ""))
    except ValueError:
        return None
    return decision


def _decode_json_value(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    return None


def _pending_from_dict(data: Dict[str, Any], future: Optional[asyncio.Future] = None) -> PendingApproval:
    return PendingApproval(
        request_id=str(data.get("request_id") or ""),
        session_id=str(data.get("session_id") or ""),
        user_id=str(data.get("user_id") or ""),
        trace_id=str(data.get("trace_id") or ""),
        tool_call_id=str(data.get("tool_call_id") or ""),
        tool_name=str(data.get("tool_name") or ""),
        tool_input=dict(data.get("tool_input") or {}),
        created_at=float(data.get("created_at") or 0),
        timeout_seconds=float(data.get("timeout_seconds") or 0),
        future=future,
        status=str(data.get("status") or "pending"),
        reason=str(data.get("reason") or ""),
        resolved_at=data.get("resolved_at"),
        extra=dict(data.get("extra") or {}),
    )


class MemoryApprovalStore:
    """Process-local approval store. Production must use session affinity."""

    def __init__(self):
        self._pending: Dict[str, PendingApproval] = {}
        self._lock = asyncio.Lock()

    async def put(self, pending: PendingApproval) -> ApprovalWriteStats:
        async with self._lock:
            self._pending[pending.request_id] = pending
        return ApprovalWriteStats()

    async def get_stats(self) -> Dict[str, Any]:
        async with self._lock:
            pending_count = sum(1 for pending in self._pending.values() if pending.status == "pending")
            total_count = len(self._pending)
        return {
            "type": "memory",
            "pending_count": pending_count,
            "stored_count": total_count,
            "request_path_cache_count": 0,
        }

    async def get(self, request_id: str, *, user_id: str) -> Optional[PendingApproval]:
        async with self._lock:
            pending = self._pending.get(request_id)
            if pending is None or pending.user_id != user_id:
                return None
            return pending

    async def pop(self, request_id: str, *, user_id: str) -> Optional[PendingApproval]:
        async with self._lock:
            pending = self._pending.get(request_id)
            if pending is None or pending.user_id != user_id:
                return None
            return self._pending.pop(request_id, None)

    async def list_pending(
        self,
        *,
        user_id: str,
        session_id: str = "",
    ) -> List[PendingApproval]:
        async with self._lock:
            values = [
                pending
                for pending in self._pending.values()
                if pending.status == "pending" and pending.user_id == user_id
            ]
        if session_id:
            values = [pending for pending in values if pending.session_id == session_id]
        return sorted(values, key=lambda pending: pending.created_at)

    async def cancel_stale_for_tool_call(
        self,
        *,
        user_id: str,
        session_id: str,
        tool_call_id: str,
        decision: ApprovalDecision = ApprovalDecision.TIMEOUT,
    ) -> ApprovalPrepareResult:
        if not session_id or not tool_call_id:
            return ApprovalPrepareResult()
        cancelled: List[PendingApproval] = []
        async with self._lock:
            request_ids = [
                request_id
                for request_id, pending in self._pending.items()
                if pending.status == "pending"
                and pending.user_id == user_id
                and pending.session_id == session_id
                and pending.tool_call_id == tool_call_id
            ]
            for request_id in request_ids:
                pending = self._pending.pop(request_id)
                pending.status = decision.value
                pending.resolved_at = time.time()
                cancelled.append(pending)

        for pending in cancelled:
            if pending.future is not None and not pending.future.done():
                pending.future.set_result(decision)
        return ApprovalPrepareResult(cancelled_count=len(cancelled))

    async def resolve_request(
        self,
        request_id: str,
        decision: ApprovalDecision,
        *,
        session_id: str = "",
        user_id: str,
        reason: str = "",
    ) -> Optional[PendingApproval]:
        pending = await self.get(request_id, user_id=user_id)
        if pending is None:
            return None
        if session_id and pending.session_id != session_id:
            raise PermissionError("approval session mismatch")

        pending = await self.pop(request_id, user_id=user_id)
        if pending is None:
            return None
        pending.status = decision.value
        pending.reason = str(reason or "")
        pending.resolved_at = time.time()
        if pending.future is not None and not pending.future.done():
            pending.future.set_result(decision)
        return pending

    async def wait_for_decision(
        self,
        request_id: str,
        *,
        user_id: str,
        timeout_seconds: float,
    ) -> ApprovalDecision:
        pending = await self.get(request_id, user_id=user_id)
        if pending is None:
            return ApprovalDecision.TIMEOUT
        existing_decision = _coerce_approval_decision(pending.status)
        if existing_decision is not None:
            return existing_decision
        if pending.future is None:
            return ApprovalDecision.TIMEOUT
        try:
            return await asyncio.wait_for(pending.future, timeout=float(timeout_seconds))
        except asyncio.TimeoutError:
            await self.resolve_request(
                request_id,
                ApprovalDecision.TIMEOUT,
                session_id=pending.session_id,
                user_id=pending.user_id,
                reason="approval timeout",
            )
            return ApprovalDecision.TIMEOUT

    async def wait_for_request(
        self,
        request_id: str,
        *,
        user_id: str,
        timeout_seconds: float,
    ) -> Optional[PendingApproval]:
        decision = await self.wait_for_decision(
            request_id,
            user_id=user_id,
            timeout_seconds=timeout_seconds,
        )
        pending = await self.get(request_id, user_id=user_id)
        if pending is not None:
            return pending
        return PendingApproval(
            request_id=str(request_id or ""),
            session_id="",
            user_id=user_id,
            trace_id="",
            tool_call_id="",
            tool_name="",
            tool_input={},
            created_at=0,
            timeout_seconds=float(timeout_seconds or 0),
            status=decision.value,
        )


class NasApprovalStore:
    """NAS-backed approval store using per-user JSON files and mkdir locks."""

    def __init__(
        self,
        *,
        subdir: str = ".system/approvals",
        ttl_buffer_seconds: float = 60,
        cleanup_interval_seconds: float = 60,
        poll_interval: float = 0.5,
        lock_timeout_seconds: float = 5,
        user_space_factory: Optional[Callable] = None,
    ):
        approval_subdir = Path(str(subdir or ".system/approvals").strip() or ".system/approvals")
        if approval_subdir.is_absolute() or approval_subdir == Path(".") or ".." in approval_subdir.parts:
            raise ValueError("approval subdir must stay within the user root")
        self.subdir = approval_subdir
        self.ttl_buffer_seconds = max(float(ttl_buffer_seconds or 0), 0)
        self.cleanup_interval_seconds = max(float(cleanup_interval_seconds or 0), 0)
        self.poll_interval = max(float(poll_interval or 0.5), 0.01)
        self.lock_timeout_seconds = max(float(lock_timeout_seconds or 0), 0.01)
        self.user_space_factory = user_space_factory or get_user_space
        self._request_paths: Dict[tuple[str, str], Path] = {}
        self._last_cleanup_at: Dict[str, float] = {}

    def _user_space(self):
        return self.user_space_factory()

    async def get_stats(self) -> Dict[str, Any]:
        return {
            "type": "nas",
            "pending_count": None,
            "stored_count": None,
            "request_path_cache_count": len(self._request_paths),
            "subdir": self.subdir.as_posix(),
        }

    def _approval_dir_for_user(self, user_id: str, *, create: bool = False) -> Path:
        user_id = str(user_id or "").strip()
        if not user_id:
            raise ValueError("user_id is required")
        return self._user_space().get_user_path(user_id) / self.subdir

    @contextlib.contextmanager
    def _approval_dir_handle(self, user_id: str, *, create: bool = False):
        """Bind directory operations to verified inodes instead of reusable paths."""
        approval_dir = self._approval_dir_for_user(user_id, create=create)
        base_dir = approval_dir.parents[len(self.subdir.parts) - 1]
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        opened_fds: List[int] = []
        missing = False
        try:
            try:
                current_fd = os.open(base_dir, flags)
            except FileNotFoundError:
                if not create:
                    raise
                base_dir.mkdir(parents=True, exist_ok=True)
                current_fd = os.open(base_dir, flags)
            opened_fds.append(current_fd)
            for part in self.subdir.parts:
                try:
                    next_fd = os.open(part, flags, dir_fd=current_fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    os.mkdir(part, dir_fd=current_fd)
                    next_fd = os.open(part, flags, dir_fd=current_fd)
                opened_fds.append(next_fd)
                current_fd = next_fd
        except FileNotFoundError:
            if create:
                for opened_fd in reversed(opened_fds):
                    os.close(opened_fd)
                raise
            missing = True
        except OSError as exc:
            for opened_fd in reversed(opened_fds):
                os.close(opened_fd)
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise ValueError("approval directory escapes user root") from exc
            raise

        if missing:
            for opened_fd in reversed(opened_fds):
                os.close(opened_fd)
            yield None, approval_dir
            return

        try:
            yield current_fd, approval_dir
        finally:
            for opened_fd in reversed(opened_fds):
                os.close(opened_fd)

    @staticmethod
    def _request_cache_key(user_id: str, request_id: str) -> tuple[str, str]:
        return str(user_id or "").strip(), str(request_id or "").strip()

    @staticmethod
    def _is_valid_request_id(request_id: str) -> bool:
        request_id = str(request_id or "").strip()
        return bool(
            request_id
            and request_id not in {".", ".."}
            and Path(request_id).name == request_id
            and len(request_id.encode("utf-8")) <= 240
        )

    def _request_file_name(self, request_id: str) -> Optional[str]:
        request_id = str(request_id or "").strip()
        if not self._is_valid_request_id(request_id):
            return None
        return f"{request_id}.json"

    @staticmethod
    def _lock_file_name(file_name: str) -> str:
        return str(Path(file_name).with_suffix(".lock"))

    @staticmethod
    def _decode_pending(raw: str) -> Optional[PendingApproval]:
        try:
            data = _decode_json_value(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if not data:
            return None
        return _pending_from_dict(data)

    @classmethod
    def _read_file(cls, dir_fd: int, file_name: str) -> Optional[PendingApproval]:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            raw_fd = os.open(file_name, flags, dir_fd=dir_fd)
        except OSError:
            return None
        try:
            with os.fdopen(raw_fd, "r", encoding="utf-8") as stream:
                raw = stream.read()
        except OSError:
            return None
        return cls._decode_pending(raw)

    @staticmethod
    def _write_file(dir_fd: int, file_name: str, pending: PendingApproval) -> ApprovalWriteStats:
        serialize_started_at = time.monotonic()
        encoded = json.dumps(pending.to_dict(), ensure_ascii=False)
        serialize_ms = _elapsed_ms(serialize_started_at)
        tmp_name = f"{file_name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        write_started_at = time.monotonic()
        try:
            raw_fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
            with os.fdopen(raw_fd, "w", encoding="utf-8") as stream:
                stream.write(encoded)
            tmp_write_ms = _elapsed_ms(write_started_at)

            replace_started_at = time.monotonic()
            os.replace(tmp_name, file_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            replace_ms = _elapsed_ms(replace_started_at)
        except Exception:
            with contextlib.suppress(FileNotFoundError, OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
            raise
        return ApprovalWriteStats(
            serialize_ms=serialize_ms,
            tmp_write_ms=tmp_write_ms,
            replace_ms=replace_ms,
        )

    async def _acquire_lock(self, dir_fd: int, file_name: str) -> str:
        lock_name = self._lock_file_name(file_name)
        deadline = time.monotonic() + self.lock_timeout_seconds
        while True:
            try:
                os.mkdir(lock_name, dir_fd=dir_fd)
                return lock_name
            except FileExistsError:
                with contextlib.suppress(FileNotFoundError, OSError):
                    stat_result = os.stat(lock_name, dir_fd=dir_fd, follow_symlinks=False)
                    if time.time() - stat_result.st_mtime > self.lock_timeout_seconds:
                        os.rmdir(lock_name, dir_fd=dir_fd)
                        continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"approval lock timeout: {lock_name}")
                await asyncio.sleep(min(self.poll_interval, 0.05))

    @contextlib.asynccontextmanager
    async def _locked(self, dir_fd: int, file_name: str):
        lock_name = await self._acquire_lock(dir_fd, file_name)
        try:
            yield
        finally:
            with contextlib.suppress(FileNotFoundError, OSError):
                os.rmdir(lock_name, dir_fd=dir_fd)

    def _is_expired_for_cleanup(self, pending: PendingApproval) -> bool:
        now = time.time()
        decision = _coerce_approval_decision(pending.status)
        if decision is not None:
            base = float(pending.resolved_at or pending.created_at or 0)
            return base > 0 and now - base > self.ttl_buffer_seconds
        expires_at = float(pending.created_at or 0) + float(pending.timeout_seconds or 0) + self.ttl_buffer_seconds
        return expires_at > 0 and now > expires_at

    def _cleanup_due(self, user_id: str) -> bool:
        now = time.monotonic()
        previous = self._last_cleanup_at.get(user_id)
        if previous is not None and now - previous < self.cleanup_interval_seconds:
            return False
        self._last_cleanup_at[user_id] = now
        return True

    async def _delete_expired_file(self, dir_fd: int, file_name: str) -> bool:
        try:
            async with self._locked(dir_fd, file_name):
                current = self._read_file(dir_fd, file_name)
                if current is None or not self._is_expired_for_cleanup(current):
                    return False
                try:
                    os.unlink(file_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    return False
                self._request_paths.pop(
                    self._request_cache_key(current.user_id, current.request_id),
                    None,
                )
                return True
        except TimeoutError:
            return False

    async def _scan_user_approvals(
        self,
        *,
        user_id: str,
        session_id: str = "",
        cleanup_due: Optional[bool] = None,
    ) -> ApprovalScanResult:
        started_at = time.monotonic()
        result = ApprovalScanResult()
        should_cleanup = self._cleanup_due(user_id) if cleanup_due is None else cleanup_due
        with self._approval_dir_handle(user_id) as (dir_fd, approval_dir):
            if dir_fd is None:
                result.stats.scan_ms = _elapsed_ms(started_at)
                return result
            try:
                names = os.listdir(dir_fd)
            except OSError:
                names = []
            for file_name in names:
                if not file_name.endswith(".json"):
                    continue
                result.stats.scanned_json_count += 1
                pending = self._read_file(dir_fd, file_name)
                if pending is None:
                    result.stats.invalid_json_count += 1
                    continue
                if self._is_expired_for_cleanup(pending):
                    result.stats.expired_count += 1
                    if should_cleanup and await self._delete_expired_file(dir_fd, file_name):
                        result.stats.deleted_count += 1
                    continue
                if pending.status != "pending" or pending.user_id != user_id:
                    continue
                if session_id and pending.session_id != session_id:
                    continue
                path = approval_dir / file_name
                self._request_paths[
                    self._request_cache_key(user_id, pending.request_id)
                ] = path
                result.pending.append(pending)
        result.pending.sort(key=lambda item: item.created_at)
        result.stats.scan_ms = _elapsed_ms(started_at)
        return result

    async def put(self, pending: PendingApproval) -> ApprovalWriteStats:
        file_name = self._request_file_name(pending.request_id)
        if file_name is None:
            raise ValueError("invalid request_id")
        path_started_at = time.monotonic()
        with self._approval_dir_handle(pending.user_id, create=True) as (dir_fd, approval_dir):
            if dir_fd is None:
                raise FileNotFoundError("approval directory is unavailable")
            path_prepare_ms = _elapsed_ms(path_started_at)
            path = approval_dir / file_name
            self._request_paths[
                self._request_cache_key(pending.user_id, pending.request_id)
            ] = path
            lock_started_at = time.monotonic()
            async with self._locked(dir_fd, file_name):
                lock_wait_ms = _elapsed_ms(lock_started_at)
                stats = self._write_file(dir_fd, file_name, pending)
        stats.path_prepare_ms = path_prepare_ms
        stats.lock_wait_ms = lock_wait_ms
        return stats

    async def get(self, request_id: str, *, user_id: str) -> Optional[PendingApproval]:
        file_name = self._request_file_name(request_id)
        if file_name is None:
            return None
        with self._approval_dir_handle(user_id) as (dir_fd, approval_dir):
            if dir_fd is None:
                return None
            pending = self._read_file(dir_fd, file_name)
            if pending is None or pending.user_id != user_id:
                return None
            self._request_paths[self._request_cache_key(user_id, request_id)] = approval_dir / file_name
            if self._is_expired_for_cleanup(pending):
                await self._delete_expired_file(dir_fd, file_name)
                return None
            return pending

    async def pop(self, request_id: str, *, user_id: str) -> Optional[PendingApproval]:
        file_name = self._request_file_name(request_id)
        if file_name is None:
            return None
        with self._approval_dir_handle(user_id) as (dir_fd, _approval_dir):
            if dir_fd is None:
                return None
            async with self._locked(dir_fd, file_name):
                pending = self._read_file(dir_fd, file_name)
                if pending is None or pending.user_id != user_id:
                    return None
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(file_name, dir_fd=dir_fd)
                self._request_paths.pop(self._request_cache_key(user_id, request_id), None)
                return pending

    async def list_pending(
        self,
        *,
        user_id: str,
        session_id: str = "",
    ) -> List[PendingApproval]:
        scan = await self._scan_user_approvals(user_id=user_id, session_id=session_id)
        return scan.pending

    async def cancel_stale_for_tool_call(
        self,
        *,
        user_id: str,
        session_id: str,
        tool_call_id: str,
        decision: ApprovalDecision = ApprovalDecision.TIMEOUT,
    ) -> ApprovalPrepareResult:
        if not session_id or not tool_call_id:
            return ApprovalPrepareResult()
        scan = await self._scan_user_approvals(user_id=user_id, session_id=session_id)
        cancelled = 0
        for pending in scan.pending:
            if pending.tool_call_id != tool_call_id:
                continue
            resolved = await self.resolve_request(
                pending.request_id,
                decision,
                session_id=pending.session_id,
                user_id=pending.user_id,
                reason="stale approval cancelled",
            )
            if resolved is not None:
                cancelled += 1
        return ApprovalPrepareResult(cancelled_count=cancelled, scan_stats=scan.stats)

    async def resolve_request(
        self,
        request_id: str,
        decision: ApprovalDecision,
        *,
        session_id: str = "",
        user_id: str,
        reason: str = "",
    ) -> Optional[PendingApproval]:
        file_name = self._request_file_name(request_id)
        if file_name is None:
            return None
        with self._approval_dir_handle(user_id) as (dir_fd, approval_dir):
            if dir_fd is None:
                return None
            async with self._locked(dir_fd, file_name):
                pending = self._read_file(dir_fd, file_name)
                if pending is None or pending.user_id != user_id:
                    return None
                if session_id and pending.session_id != session_id:
                    raise PermissionError("approval session mismatch")
                if pending.status != "pending":
                    return pending

                pending.status = decision.value
                pending.reason = str(reason or "")
                pending.resolved_at = time.time()
                self._write_file(dir_fd, file_name, pending)
                self._request_paths[
                    self._request_cache_key(user_id, pending.request_id)
                ] = approval_dir / file_name
                return pending

    async def wait_for_decision(
        self,
        request_id: str,
        *,
        user_id: str,
        timeout_seconds: float,
    ) -> ApprovalDecision:
        deadline = time.monotonic() + float(timeout_seconds)
        while True:
            pending = await self.get(request_id, user_id=user_id)
            if pending is None:
                return ApprovalDecision.TIMEOUT
            decision = _coerce_approval_decision(pending.status)
            if decision is not None:
                return decision

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                resolved = await self.resolve_request(
                    request_id,
                    ApprovalDecision.TIMEOUT,
                    session_id=pending.session_id,
                    user_id=pending.user_id,
                    reason="approval timeout",
                )
                if resolved is not None:
                    return _coerce_approval_decision(resolved.status) or ApprovalDecision.TIMEOUT
                return ApprovalDecision.TIMEOUT

            await asyncio.sleep(min(self.poll_interval, remaining))

    async def wait_for_request(
        self,
        request_id: str,
        *,
        user_id: str,
        timeout_seconds: float,
    ) -> Optional[PendingApproval]:
        decision = await self.wait_for_decision(
            request_id,
            user_id=user_id,
            timeout_seconds=timeout_seconds,
        )
        pending = await self.get(request_id, user_id=user_id)
        if pending is not None:
            return pending
        return PendingApproval(
            request_id=str(request_id or ""),
            session_id="",
            user_id=user_id,
            trace_id="",
            tool_call_id="",
            tool_name="",
            tool_input={},
            created_at=0,
            timeout_seconds=float(timeout_seconds or 0),
            status=decision.value,
        )


class ApprovalService:
    def __init__(self, store: Any = None):
        self.store = store or MemoryApprovalStore()

    async def create_pending(
        self,
        *,
        session_id: str,
        user_id: str,
        trace_id: str,
        tool_call_id: str,
        tool_name: str,
        tool_input: Dict[str, Any],
        timeout_seconds: float,
        extra: Dict[str, Any] = None,
    ) -> PendingApproval:
        create_started_at = time.monotonic()
        prepare_started_at = time.monotonic()
        prepare = await self.store.cancel_stale_for_tool_call(
            user_id=user_id,
            session_id=session_id,
            tool_call_id=tool_call_id,
        )
        if not isinstance(prepare, ApprovalPrepareResult):
            prepare = ApprovalPrepareResult(cancelled_count=int(prepare or 0))
        prepare_ms = _elapsed_ms(prepare_started_at)
        loop = asyncio.get_running_loop()
        pending = PendingApproval(
            request_id=f"appr_{uuid.uuid4().hex[:12]}",
            session_id=str(session_id or ""),
            user_id=str(user_id or ""),
            trace_id=str(trace_id or ""),
            tool_call_id=str(tool_call_id or ""),
            tool_name=str(tool_name or ""),
            tool_input=dict(tool_input or {}),
            created_at=time.time(),
            timeout_seconds=float(timeout_seconds),
            future=loop.create_future(),
            extra=dict(extra or {}),
        )
        write_stats = await self.store.put(pending)
        if not isinstance(write_stats, ApprovalWriteStats):
            write_stats = ApprovalWriteStats()
        _safe_log_info(
            "APPROVAL_CREATE trace_id=%s user_id=%s request_id=%s "
            "approval_prepare_ms=%s approval_scan_ms=%s "
            "approval_scanned_json_count=%s approval_invalid_json_count=%s "
            "approval_expired_count=%s approval_deleted_count=%s "
            "approval_stale_resolved_count=%s approval_path_prepare_ms=%s "
            "approval_lock_wait_ms=%s approval_serialize_ms=%s "
            "approval_tmp_write_ms=%s approval_replace_ms=%s "
            "approval_create_total_ms=%s",
            trace_id,
            user_id,
            pending.request_id,
            prepare_ms,
            prepare.scan_stats.scan_ms,
            prepare.scan_stats.scanned_json_count,
            prepare.scan_stats.invalid_json_count,
            prepare.scan_stats.expired_count,
            prepare.scan_stats.deleted_count,
            prepare.cancelled_count,
            write_stats.path_prepare_ms,
            write_stats.lock_wait_ms,
            write_stats.serialize_ms,
            write_stats.tmp_write_ms,
            write_stats.replace_ms,
            _elapsed_ms(create_started_at),
        )
        return pending

    async def get_request(self, request_id: str, *, user_id: str) -> Optional[PendingApproval]:
        return await self.store.get(request_id, user_id=user_id)

    async def list_pending(
        self,
        *,
        user_id: str,
        session_id: str = "",
    ) -> List[PendingApproval]:
        return await self.store.list_pending(session_id=session_id, user_id=user_id)

    async def get_store_stats(self) -> Dict[str, Any]:
        getter = getattr(self.store, "get_stats", None)
        if callable(getter):
            stats = getter()
            if asyncio.iscoroutine(stats):
                stats = await stats
            return dict(stats or {})
        return {
            "type": type(self.store).__name__,
            "pending_count": None,
            "stored_count": None,
            "request_path_cache_count": None,
        }

    async def resolve_request(
        self,
        request_id: str,
        decision: ApprovalDecision,
        *,
        session_id: str = "",
        user_id: str,
        reason: str = "",
    ) -> Optional[PendingApproval]:
        return await self.store.resolve_request(
            request_id,
            decision,
            session_id=session_id,
            user_id=user_id,
            reason=reason,
        )

    async def wait_for_decision(
        self,
        request_id: str,
        *,
        user_id: str,
        timeout_seconds: float,
    ) -> ApprovalDecision:
        return await self.store.wait_for_decision(
            request_id,
            user_id=user_id,
            timeout_seconds=timeout_seconds,
        )

    async def wait_for_request(
        self,
        request_id: str,
        *,
        user_id: str,
        timeout_seconds: float,
    ) -> Optional[PendingApproval]:
        if hasattr(self.store, "wait_for_request"):
            return await self.store.wait_for_request(
                request_id,
                user_id=user_id,
                timeout_seconds=timeout_seconds,
            )
        decision = await self.wait_for_decision(
            request_id,
            user_id=user_id,
            timeout_seconds=timeout_seconds,
        )
        pending = await self.get_request(request_id, user_id=user_id)
        if pending is not None:
            return pending
        return PendingApproval(
            request_id=str(request_id or ""),
            session_id="",
            user_id=user_id,
            trace_id="",
            tool_call_id="",
            tool_name="",
            tool_input={},
            created_at=0,
            timeout_seconds=float(timeout_seconds or 0),
            status=decision.value,
        )


_approval_service: Optional[ApprovalService] = None
_approval_service_config_key = None


def _approval_store_name() -> str:
    raw = str(getattr(config, "SKILL_EXEC_APPROVAL_STORE", "memory") or "memory").strip().lower()
    return "memory" if raw in {"", "memory", "no-redis", "none"} else raw


def _approval_config_key() -> tuple:
    return (
        _approval_store_name(),
        str(getattr(config, "SKILL_EXEC_APPROVAL_NAS_SUBDIR", ".system/approvals") or ".system/approvals"),
        float(getattr(config, "SKILL_EXEC_APPROVAL_NAS_LOCK_TIMEOUT_SECONDS", 5) or 5),
        float(getattr(config, "SKILL_EXEC_APPROVAL_NAS_TTL_BUFFER_SECONDS", 60) or 60),
        float(getattr(config, "SKILL_EXEC_APPROVAL_NAS_CLEANUP_INTERVAL_SECONDS", 60)),
        float(getattr(config, "SKILL_EXEC_APPROVAL_POLL_INTERVAL_SECONDS", 0.5) or 0.5),
    )


def create_approval_store():
    store_name = _approval_store_name()
    if store_name == "memory":
        return MemoryApprovalStore()
    if store_name == "nas":
        return NasApprovalStore(
            subdir=getattr(config, "SKILL_EXEC_APPROVAL_NAS_SUBDIR", ".system/approvals"),
            ttl_buffer_seconds=getattr(config, "SKILL_EXEC_APPROVAL_NAS_TTL_BUFFER_SECONDS", 60),
            cleanup_interval_seconds=getattr(
                config,
                "SKILL_EXEC_APPROVAL_NAS_CLEANUP_INTERVAL_SECONDS",
                60,
            ),
            poll_interval=getattr(config, "SKILL_EXEC_APPROVAL_POLL_INTERVAL_SECONDS", 0.5),
            lock_timeout_seconds=getattr(config, "SKILL_EXEC_APPROVAL_NAS_LOCK_TIMEOUT_SECONDS", 5),
        )
    logger.warning("unknown SKILL_EXEC_APPROVAL_STORE=%s, falling back to memory", store_name)
    return MemoryApprovalStore()


def reset_approval_service() -> None:
    global _approval_service, _approval_service_config_key
    _approval_service = None
    _approval_service_config_key = None


def get_approval_service() -> ApprovalService:
    global _approval_service, _approval_service_config_key
    config_key = _approval_config_key()
    if _approval_service is None or _approval_service_config_key != config_key:
        _approval_service = ApprovalService(create_approval_store())
        _approval_service_config_key = config_key
    return _approval_service
