"""Dedicated bounded thread pool for blocking file and NAS operations."""

import asyncio
import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict

import config


_executor_lock = threading.RLock()
_stats_lock = threading.Lock()
_executor = None
_stats = {
    "submitted": 0,
    "queued": 0,
    "running": 0,
    "completed": 0,
    "failed": 0,
    "queue_wait_ms_last": 0,
    "queue_wait_ms_max": 0,
}


def _worker_count() -> int:
    try:
        return max(1, int(getattr(config, "FILE_IO_WORKERS", 8) or 8))
    except (TypeError, ValueError):
        return 8


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=_worker_count(),
                thread_name_prefix="file-io",
            )
        return _executor


def _record_submission() -> None:
    with _stats_lock:
        _stats["submitted"] += 1
        _stats["queued"] += 1


def _record_start(queue_wait_ms: int) -> None:
    with _stats_lock:
        _stats["queued"] = max(0, _stats["queued"] - 1)
        _stats["running"] += 1
        _stats["queue_wait_ms_last"] = max(0, int(queue_wait_ms))
        _stats["queue_wait_ms_max"] = max(
            _stats["queue_wait_ms_max"],
            max(0, int(queue_wait_ms)),
        )


def _record_finish(*, failed: bool) -> None:
    with _stats_lock:
        _stats["running"] = max(0, _stats["running"] - 1)
        _stats["completed" if not failed else "failed"] += 1


async def run_file_io(
    func: Callable[..., Any],
    *args: Any,
    operation: str = "file_io",
    **kwargs: Any,
) -> Any:
    """Run a synchronous file operation on the dedicated executor."""
    del operation  # Reserved for callers and future per-operation metrics.
    loop = asyncio.get_running_loop()
    context = contextvars.copy_context()
    submitted_at = time.monotonic()

    def wrapped() -> Any:
        started_at = time.monotonic()
        _record_start(int((started_at - submitted_at) * 1000))
        try:
            result = context.run(func, *args, **kwargs)
        except BaseException:
            _record_finish(failed=True)
            raise
        _record_finish(failed=False)
        return result

    with _executor_lock:
        executor = _get_executor()
        _record_submission()
        try:
            future = executor.submit(wrapped)
        except BaseException:
            with _stats_lock:
                _stats["queued"] = max(0, _stats["queued"] - 1)
                _stats["failed"] += 1
            raise

    return await asyncio.wrap_future(future, loop=loop)


def get_file_io_executor_stats() -> Dict[str, int]:
    """Return executor counters without exposing request or filesystem data."""
    with _stats_lock:
        stats = dict(_stats)
    stats["workers"] = _worker_count()
    return stats


def shutdown_file_io_executor() -> None:
    """Stop the current executor; a later call lazily creates a new one."""
    global _executor
    with _executor_lock:
        executor = _executor
        _executor = None
    if executor is not None:
        executor.shutdown(wait=True)
