"""有界、可合并的非关键阻塞 I/O 调度器。

关键 Session/审批写入不得进入此队列；这里仅承载可从 Session 重建的数据。
队列未启动时同步在线程池执行，便于脚本、单元测试和非 ASGI 调用保持原语义。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Hashable, List, Optional

from loguru import logger

import config


@dataclass
class _PendingBatch:
    handler: Callable[[List[Any]], None]
    items: List[Any] = field(default_factory=list)
    attempts: int = 0
    submitted_at: float = field(default_factory=time.monotonic)


class NonCriticalIOQueue:
    """按 key 合并 payload，并用少量 worker 执行阻塞 I/O。"""

    def __init__(
        self,
        *,
        max_keys: int = 1000,
        max_items_per_key: int = 100,
        workers: int = 2,
        flush_interval_seconds: float = 1.0,
        max_retries: int = 1,
    ):
        self.max_keys = max(1, int(max_keys))
        self.max_items_per_key = max(1, int(max_items_per_key))
        self.workers = max(1, int(workers))
        self.flush_interval_seconds = max(0.0, float(flush_interval_seconds))
        self.max_retries = max(0, int(max_retries))
        self._queue: Optional[asyncio.Queue] = None
        self._pending: Dict[Hashable, _PendingBatch] = {}
        self._queued = set()
        self._running = set()
        self._worker_tasks: List[asyncio.Task] = []
        self._started = False
        self._accepting = False
        self._stats = {
            "submitted_items": 0,
            "completed_items": 0,
            "coalesced_items": 0,
            "dropped_items": 0,
            "failed_batches": 0,
        }

    @property
    def started(self) -> bool:
        return self._started

    async def start(self) -> None:
        if self._started:
            return
        self._queue = asyncio.Queue(maxsize=self.max_keys)
        self._pending.clear()
        self._queued.clear()
        self._running.clear()
        self._accepting = True
        self._started = True
        self._worker_tasks = [
            asyncio.create_task(self._worker(index), name=f"noncritical-io:{index}")
            for index in range(self.workers)
        ]

    async def submit(
        self,
        key: Hashable,
        handler: Callable[[List[Any]], None],
        item: Any,
    ) -> bool:
        """提交一个 payload；相同 key 在等待期间合并为一次 handler 调用。"""
        self._stats["submitted_items"] += 1
        if not self._started:
            await asyncio.to_thread(handler, [item])
            self._stats["completed_items"] += 1
            return True
        if not self._accepting:
            self._stats["dropped_items"] += 1
            return False

        batch = self._pending.get(key)
        if batch is not None:
            if len(batch.items) >= self.max_items_per_key:
                self._stats["dropped_items"] += 1
                logger.warning(
                    f"NONCRITICAL_IO_KEY_FULL key={key!r} "
                    f"max_items_per_key={self.max_items_per_key}"
                )
                return False
            batch.items.append(item)
            self._stats["coalesced_items"] += 1
            return True

        batch = _PendingBatch(handler=handler, items=[item])
        self._pending[key] = batch

        # key 正在执行时由 worker 在完成后负责重新入队。
        if key in self._running:
            self._stats["coalesced_items"] += 1
            return True
        if key in self._queued:
            self._stats["coalesced_items"] += 1
            return True

        assert self._queue is not None
        try:
            self._queue.put_nowait(key)
            self._queued.add(key)
            return True
        except asyncio.QueueFull:
            self._pending.pop(key, None)
            self._stats["dropped_items"] += 1
            logger.warning(f"NONCRITICAL_IO_QUEUE_FULL key={key!r} max_keys={self.max_keys}")
            return False

    async def _worker(self, index: int) -> None:
        assert self._queue is not None
        while True:
            try:
                key = await self._queue.get()
            except asyncio.CancelledError:
                break
            self._queued.discard(key)
            self._running.add(key)
            batch = None
            try:
                if self.flush_interval_seconds:
                    await asyncio.sleep(self.flush_interval_seconds)
                batch = self._pending.pop(key, None)
                if batch is not None and batch.items:
                    queue_wait_ms = int((time.monotonic() - batch.submitted_at) * 1000)
                    if bool(getattr(config, "DETAILED_FLOW_LOG_ENABLED", False)):
                        logger.info(
                            f"NONCRITICAL_IO_WORKER_START phase_cn=非关键写入开始执行 "
                            f"worker={index} key={key!r} batch_items={len(batch.items)} "
                            f"queue_wait_ms={queue_wait_ms}"
                        )
                    io_started_at = time.monotonic()
                    io_task = asyncio.create_task(
                        asyncio.to_thread(batch.handler, list(batch.items)),
                        name=f"noncritical-io-write:{index}",
                    )
                    stuck_threshold_ms = max(
                        0,
                        int(getattr(config, "STORAGE_IN_PROGRESS_WARN_MS", 5000)),
                    )
                    if stuck_threshold_ms > 0:
                        done, _ = await asyncio.wait(
                            {io_task},
                            timeout=stuck_threshold_ms / 1000,
                        )
                        if not done:
                            logger.warning(
                                f"NONCRITICAL_IO_STUCK phase_cn=非关键写入仍未完成 "
                                f"worker={index} key={key!r} batch_items={len(batch.items)} "
                                f"queue_wait_ms={queue_wait_ms} "
                                f"elapsed_ms={int((time.monotonic() - io_started_at) * 1000)} "
                                f"threshold_ms={stuck_threshold_ms} status=in_progress"
                            )
                    await io_task
                    io_ms = int((time.monotonic() - io_started_at) * 1000)
                    self._stats["completed_items"] += len(batch.items)
                    threshold_ms = max(
                        0,
                        int(getattr(config, "STORAGE_SLOW_LOG_THRESHOLD_MS", 1000)),
                    )
                    if threshold_ms > 0 and io_ms >= threshold_ms:
                        logger.warning(
                            f"NONCRITICAL_IO_SLOW phase_cn=非关键写入耗时较长 "
                            f"worker={index} key={key!r} batch_items={len(batch.items)} "
                            f"queue_wait_ms={queue_wait_ms} io_ms={io_ms} "
                            f"threshold_ms={threshold_ms} status=ok"
                        )
                    else:
                        logger.info(
                            f"NONCRITICAL_IO_WORKER_DONE phase_cn=非关键写入执行完成 "
                            f"worker={index} key={key!r} batch_items={len(batch.items)} "
                            f"queue_wait_ms={queue_wait_ms} io_ms={io_ms} status=ok"
                        )
            except asyncio.CancelledError:
                if batch is not None:
                    current = self._pending.get(key)
                    if current is None:
                        self._pending[key] = batch
                    else:
                        current.items[0:0] = batch.items
                raise
            except Exception as exc:
                self._stats["failed_batches"] += 1
                logger.opt(exception=exc).error(
                    f"NONCRITICAL_IO_BATCH_FAILED phase_cn=非关键写入失败 "
                    f"worker={index} key={key!r} "
                    f"error={type(exc).__name__}: {exc}"
                )
                if batch is not None and batch.attempts < self.max_retries:
                    batch.attempts += 1
                    current = self._pending.get(key)
                    if current is None:
                        self._pending[key] = batch
                    else:
                        current.items[0:0] = batch.items
                        current.attempts = max(current.attempts, batch.attempts)
                elif batch is not None:
                    self._stats["dropped_items"] += len(batch.items)
            finally:
                self._running.discard(key)
                # 提交发生在 handler 执行期间时，继续处理同一 key 的后续批次。
                if key in self._pending and key not in self._queued:
                    try:
                        self._queue.put_nowait(key)
                        self._queued.add(key)
                    except asyncio.QueueFull:
                        dropped = self._pending.pop(key)
                        self._stats["dropped_items"] += len(dropped.items)
                self._queue.task_done()

    async def stop(self, *, drain_timeout_seconds: float = 10.0) -> None:
        if not self._started:
            return
        self._accepting = False
        assert self._queue is not None
        try:
            await asyncio.wait_for(
                self._queue.join(),
                timeout=max(0.0, float(drain_timeout_seconds)),
            )
        except asyncio.TimeoutError:
            pending_items = sum(len(batch.items) for batch in self._pending.values())
            logger.warning(
                f"NONCRITICAL_IO_DRAIN_TIMEOUT pending_items={pending_items} "
                f"running_keys={len(self._running)}"
            )
        finally:
            for task in self._worker_tasks:
                task.cancel()
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
            remaining = sum(len(batch.items) for batch in self._pending.values())
            self._stats["dropped_items"] += remaining
            self._pending.clear()
            self._queued.clear()
            self._running.clear()
            self._worker_tasks.clear()
            self._queue = None
            self._started = False

    def stats(self) -> Dict[str, Any]:
        queued_keys = len(self._queued)
        pending_items = sum(len(batch.items) for batch in self._pending.values())
        return {
            **self._stats,
            "started": self._started,
            "accepting": self._accepting,
            "queued_keys": queued_keys,
            "running_keys": len(self._running),
            "pending_items": pending_items,
            "max_keys": self.max_keys,
            "max_items_per_key": self.max_items_per_key,
            "workers": self.workers,
        }
