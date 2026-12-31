"""基于共享 NAS 的跨节点会话执行租约（无需 Redis）。

复用与 NasApprovalStore 相同的 `os.mkdir` 原子锁 + `os.replace` 原子写模式，
规避 NFS 上 `fcntl.flock` 的跨节点兼容问题，防止网关路由抖动或并发双击
导致两个节点同时执行同一 `(user_id, session_id)` 会话并互相覆盖状态。
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import socket
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import config
from core.logging_config import logger
from storage.user_space import get_user_space

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_LOCK_STALE_SECONDS = 5.0
_LOCK_POLL_SECONDS = 0.02


class SessionBusyError(RuntimeError):
    """目标会话当前正由另一节点持有活跃执行租约。"""

    def __init__(
        self,
        message: str,
        *,
        user_id: str = "",
        session_id: str = "",
        holder_owner: str = "",
        holder_trace_id: str = "",
        wait_ms: int = 0,
    ):
        super().__init__(message)
        self.user_id = user_id
        self.session_id = session_id
        self.holder_owner = holder_owner
        self.holder_trace_id = holder_trace_id
        self.wait_ms = wait_ms


def _safe_segment(value: str, fallback: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return fallback
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw).strip(".")
    if not cleaned or cleaned in {".", ".."}:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return f"{fallback}_{digest}"
    if cleaned != raw or len(cleaned) > 120:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return f"{cleaned[:80]}_{digest}"
    return cleaned


def _node_prefix() -> str:
    host = socket.gethostname() or "node"
    return f"{host}:{os.getpid()}"


@dataclass
class SessionLeaseHandle:
    """已获取的跨节点会话租约句柄。"""

    user_id: str
    session_id: str
    owner: str
    trace_id: str
    lease_path: Path
    ttl_seconds: float
    wait_ms: int = 0
    acquired_at: float = field(default_factory=time.time)
    lost: bool = False
    released: bool = False
    _heartbeat_task: Optional[asyncio.Task] = field(default=None, repr=False)


class NasSessionLeaseManager:
    """使用共享 NAS 目录实现的跨节点会话执行租约管理器。"""

    def __init__(
        self,
        *,
        base_path: Optional[Path] = None,
        user_space_factory: Optional[Callable[[], Any]] = None,
        lock_timeout_seconds: float = _LOCK_STALE_SECONDS,
    ):
        self._explicit_base_path = Path(base_path) if base_path is not None else None
        self._user_space_factory = user_space_factory or get_user_space
        self.lock_timeout_seconds = max(0.05, float(lock_timeout_seconds or _LOCK_STALE_SECONDS))

    def _root_dir(self) -> Path:
        if self._explicit_base_path is not None:
            base = self._explicit_base_path
        else:
            base = Path(getattr(self._user_space_factory(), "base_path", config.USER_SPACE_BASE))
        return base / "_runtime" / "session_leases"

    def lease_path(self, user_id: str, session_id: str) -> Path:
        safe_user = _safe_segment(user_id, "user")
        safe_session = _safe_segment(session_id, "session")
        return self._root_dir() / safe_user / f"{safe_session}.lease.json"

    @staticmethod
    def _lock_dir_for(lease_path: Path) -> Path:
        return lease_path.with_suffix(".lock")

    @contextlib.contextmanager
    def _mkdir_lock(self, lease_path: Path):
        lease_path.parent.mkdir(parents=True, exist_ok=True)
        lock_dir = self._lock_dir_for(lease_path)
        deadline = time.monotonic() + self.lock_timeout_seconds
        acquired = False
        while True:
            try:
                os.mkdir(lock_dir)
                acquired = True
                break
            except FileExistsError:
                with contextlib.suppress(FileNotFoundError, OSError):
                    stat_result = os.stat(lock_dir)
                    if time.time() - stat_result.st_mtime > self.lock_timeout_seconds:
                        os.rmdir(lock_dir)
                        continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"session lease lock timeout: {lock_dir.name}")
                time.sleep(_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            if acquired:
                with contextlib.suppress(FileNotFoundError, OSError):
                    os.rmdir(lock_dir)

    @staticmethod
    def _read_record(lease_path: Path) -> Optional[Dict[str, Any]]:
        try:
            raw = lease_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _write_record(lease_path: Path, payload: Dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False)
        tmp_path = lease_path.parent / f".{lease_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(tmp_path, flags, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(encoded)
            os.replace(tmp_path, lease_path)
        except Exception:
            with contextlib.suppress(FileNotFoundError, OSError):
                os.unlink(tmp_path)
            raise

    @staticmethod
    def _is_active(record: Optional[Dict[str, Any]], now: float) -> bool:
        if not record:
            return False
        try:
            expires_at = float(record.get("expires_at") or 0)
        except (TypeError, ValueError):
            return False
        return expires_at > now

    def _try_acquire_sync(
        self,
        lease_path: Path,
        *,
        user_id: str,
        session_id: str,
        owner: str,
        trace_id: str,
        ttl_seconds: float,
    ) -> tuple[bool, Optional[Dict[str, Any]], bool]:
        with self._mkdir_lock(lease_path):
            now = time.time()
            existing = self._read_record(lease_path)
            if self._is_active(existing, now) and existing.get("owner") != owner:
                return False, existing, False
            took_over_expired = bool(existing and existing.get("owner") != owner)
            payload = {
                "owner": owner,
                "user_id": user_id,
                "session_id": session_id,
                "trace_id": trace_id,
                "acquired_at": now,
                "renewed_at": now,
                "expires_at": now + ttl_seconds,
                "ttl_seconds": ttl_seconds,
            }
            self._write_record(lease_path, payload)
            return True, existing, took_over_expired

    def _renew_sync(self, handle: SessionLeaseHandle) -> bool:
        with self._mkdir_lock(handle.lease_path):
            existing = self._read_record(handle.lease_path)
            if not existing or existing.get("owner") != handle.owner:
                return False
            now = time.time()
            existing["renewed_at"] = now
            existing["expires_at"] = now + handle.ttl_seconds
            self._write_record(handle.lease_path, existing)
            return True

    def _release_sync(self, handle: SessionLeaseHandle) -> bool:
        with self._mkdir_lock(handle.lease_path):
            existing = self._read_record(handle.lease_path)
            if not existing or existing.get("owner") != handle.owner:
                return False
            with contextlib.suppress(FileNotFoundError):
                os.unlink(handle.lease_path)
            return True

    async def renew(self, handle: SessionLeaseHandle) -> bool:
        """仅当当前仍由 handle.owner 持有时续期，避免脑裂覆盖新持有者。"""
        if handle.released or handle.lost:
            return False
        try:
            ok = await asyncio.to_thread(self._renew_sync, handle)
        except Exception as exc:
            logger.warning(
                f"SESSION_LEASE_RENEW_ERROR user={handle.user_id} session={handle.session_id} "
                f"owner={handle.owner} error={type(exc).__name__}: {exc}"
            )
            return False
        if not ok:
            handle.lost = True
            logger.warning(
                f"SESSION_LEASE_LOST user={handle.user_id} session={handle.session_id} "
                f"owner={handle.owner} trace_id={handle.trace_id}"
            )
        return ok

    async def _heartbeat_loop(self, handle: SessionLeaseHandle) -> None:
        interval = max(0.05, min(handle.ttl_seconds / 3.0, 20.0))
        while not handle.released and not handle.lost:
            await asyncio.sleep(interval)
            if handle.released or handle.lost:
                break
            await self.renew(handle)

    async def acquire(
        self,
        user_id: str,
        session_id: str,
        *,
        trace_id: str = "",
        ttl_seconds: Optional[float] = None,
        wait_timeout_seconds: Optional[float] = None,
        poll_interval_seconds: Optional[float] = None,
    ) -> SessionLeaseHandle:
        ttl = (
            max(0.05, float(ttl_seconds))
            if ttl_seconds is not None
            else max(15.0, float(getattr(config, "SESSION_LEASE_TTL_SECONDS", 60)))
        )
        wait_timeout = (
            max(0.0, float(wait_timeout_seconds))
            if wait_timeout_seconds is not None
            else max(0.5, float(getattr(config, "SESSION_LEASE_WAIT_TIMEOUT_SECONDS", 15)))
        )
        poll_interval = (
            max(0.01, float(poll_interval_seconds))
            if poll_interval_seconds is not None
            else max(0.05, float(getattr(config, "SESSION_LEASE_POLL_INTERVAL_SECONDS", 0.25)))
        )

        path = self.lease_path(user_id, session_id)
        owner = f"{_node_prefix()}:{uuid.uuid4().hex[:12]}"
        started_at = time.monotonic()
        deadline = started_at + wait_timeout
        last_holder: Optional[Dict[str, Any]] = None

        while True:
            acquired, existing, took_over = await asyncio.to_thread(
                self._try_acquire_sync,
                path,
                user_id=user_id,
                session_id=session_id,
                owner=owner,
                trace_id=trace_id,
                ttl_seconds=ttl,
            )
            if acquired:
                wait_ms = int((time.monotonic() - started_at) * 1000)
                if took_over and existing:
                    logger.warning(
                        f"SESSION_LEASE_STALE_TAKEOVER user={user_id} session={session_id} "
                        f"previous_owner={existing.get('owner', '')} new_owner={owner} trace_id={trace_id}"
                    )
                handle = SessionLeaseHandle(
                    user_id=user_id,
                    session_id=session_id,
                    owner=owner,
                    trace_id=trace_id,
                    lease_path=path,
                    ttl_seconds=ttl,
                    wait_ms=wait_ms,
                )
                handle._heartbeat_task = asyncio.create_task(
                    self._heartbeat_loop(handle),
                    name=f"session-lease-heartbeat:{user_id}:{session_id}",
                )
                return handle

            last_holder = existing
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                wait_ms = int((time.monotonic() - started_at) * 1000)
                holder_owner = str((last_holder or {}).get("owner") or "")
                holder_trace = str((last_holder or {}).get("trace_id") or "")
                logger.warning(
                    f"SESSION_LEASE_BUSY user={user_id} session={session_id} "
                    f"holder_owner={holder_owner} holder_trace_id={holder_trace} "
                    f"wait_ms={wait_ms} trace_id={trace_id}"
                )
                raise SessionBusyError(
                    "当前会话正在处理中，请稍后重试",
                    user_id=user_id,
                    session_id=session_id,
                    holder_owner=holder_owner,
                    holder_trace_id=holder_trace,
                    wait_ms=wait_ms,
                )
            await asyncio.sleep(min(poll_interval, remaining))

    async def release(self, handle: SessionLeaseHandle) -> bool:
        """停止续租并在 owner 匹配时安全释放租约。"""
        if handle.released:
            return False
        handle.released = True
        task = handle._heartbeat_task
        handle._heartbeat_task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        try:
            return await asyncio.to_thread(self._release_sync, handle)
        except Exception as exc:
            logger.warning(
                f"SESSION_LEASE_RELEASE_ERROR user={handle.user_id} session={handle.session_id} "
                f"owner={handle.owner} error={type(exc).__name__}: {exc}"
            )
            return False

    @asynccontextmanager
    async def hold(
        self,
        user_id: str,
        session_id: str,
        *,
        trace_id: str = "",
        ttl_seconds: Optional[float] = None,
        wait_timeout_seconds: Optional[float] = None,
        poll_interval_seconds: Optional[float] = None,
    ):
        handle = await self.acquire(
            user_id,
            session_id,
            trace_id=trace_id,
            ttl_seconds=ttl_seconds,
            wait_timeout_seconds=wait_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
        )
        try:
            yield handle
        finally:
            await self.release(handle)


_session_lease_manager: Optional[NasSessionLeaseManager] = None


def get_session_lease_manager() -> NasSessionLeaseManager:
    global _session_lease_manager
    if _session_lease_manager is None:
        _session_lease_manager = NasSessionLeaseManager()
    return _session_lease_manager
