"""
运行时异常与工具执行监控。

这些能力只做观测，不改变业务执行结果：
- 全局未捕获异常 hook
- 后台 asyncio task 异常记录
- 工具运行表与 stuck watchdog
- 线程池执行异常记录
"""
import asyncio
import sys
import threading
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, Optional

from core.logging_config import get_logger
from core.request_context import current_request_context, get_request_log_prefix


logger = get_logger("runtime")

_hooks_installed = False
_original_sys_excepthook = None
_original_threading_excepthook = None
_original_unraisablehook = None
_installed_loop_handlers = set()

_running_tools: Dict[str, Dict[str, Any]] = {}
_running_tools_lock = threading.Lock()


def _safe_task_name() -> str:
    try:
        task = asyncio.current_task()
        if task is not None:
            return task.get_name()
    except RuntimeError:
        pass
    return ""


def install_global_exception_hooks(loop: Optional[asyncio.AbstractEventLoop] = None):
    """安装进程级和事件循环级未捕获异常日志 hook。"""
    global _hooks_installed
    global _original_sys_excepthook
    global _original_threading_excepthook
    global _original_unraisablehook

    if not _hooks_installed:
        _original_sys_excepthook = sys.excepthook
        _original_threading_excepthook = threading.excepthook
        _original_unraisablehook = getattr(sys, "unraisablehook", None)

        def sys_excepthook(exc_type, exc, tb):
            logger.opt(exception=(exc_type, exc, tb)).critical(
                f"{get_request_log_prefix()}💥 UNHANDLED_SYS_EXCEPTION "
                f"error={exc_type.__name__}: {exc}"
            )
            if _original_sys_excepthook:
                _original_sys_excepthook(exc_type, exc, tb)

        def threading_excepthook(args):
            logger.opt(exception=(args.exc_type, args.exc_value, args.exc_traceback)).critical(
                f"{get_request_log_prefix()}💥 UNHANDLED_THREAD_EXCEPTION "
                f"thread={getattr(args.thread, 'name', '')} "
                f"ident={getattr(args.thread, 'ident', '')} "
                f"error={args.exc_type.__name__}: {args.exc_value}"
            )
            if _original_threading_excepthook:
                _original_threading_excepthook(args)

        sys.excepthook = sys_excepthook
        threading.excepthook = threading_excepthook

        if _original_unraisablehook:
            def unraisablehook(args):
                logger.opt(exception=(args.exc_type, args.exc_value, args.exc_traceback)).critical(
                    f"{get_request_log_prefix()}💥 UNRAISABLE_EXCEPTION "
                    f"object={args.object!r} error={args.exc_type.__name__}: {args.exc_value}"
                )
                _original_unraisablehook(args)

            sys.unraisablehook = unraisablehook

        _hooks_installed = True
        logger.info("🛡️ RUNTIME_HOOKS_INSTALLED sys/threading/unraisable")

    if loop is not None:
        loop_id = id(loop)
        if loop_id in _installed_loop_handlers:
            return

        original_handler = loop.get_exception_handler()

        def loop_exception_handler(event_loop, context):
            exc = context.get("exception")
            message = context.get("message", "")
            future = context.get("future") or context.get("task")
            future_name = ""
            if future is not None and hasattr(future, "get_name"):
                future_name = future.get_name()

            if exc:
                logger.opt(exception=exc).error(
                    f"{get_request_log_prefix()}💥 ASYNCIO_LOOP_EXCEPTION "
                    f"task={future_name} message={message} "
                    f"error={type(exc).__name__}: {exc}"
                )
            else:
                logger.error(
                    f"{get_request_log_prefix()}💥 ASYNCIO_LOOP_EXCEPTION "
                    f"task={future_name} message={message} context={context}"
                )

            if original_handler:
                original_handler(event_loop, context)
            else:
                event_loop.default_exception_handler(context)

        loop.set_exception_handler(loop_exception_handler)
        _installed_loop_handlers.add(loop_id)
        logger.info("🛡️ RUNTIME_LOOP_EXCEPTION_HANDLER_INSTALLED")


def create_monitored_task(
    coro: Awaitable,
    *,
    name: Optional[str] = None,
    log=None,
) -> asyncio.Task:
    """创建带异常回调的后台 task。"""
    task = asyncio.create_task(coro, name=name)
    task_name = name or task.get_name()
    trace_prefix = get_request_log_prefix()
    task_logger = log or logger

    def _on_done(done_task: asyncio.Task):
        try:
            exc = done_task.exception()
        except asyncio.CancelledError:
            return
        except Exception as callback_exc:
            task_logger.opt(exception=callback_exc).error(
                f"{trace_prefix}💥 TASK_MONITOR_CALLBACK_EXCEPTION "
                f"task={task_name} error={type(callback_exc).__name__}: {callback_exc}"
            )
            return

        if exc is not None:
            task_logger.opt(exception=exc).error(
                f"{trace_prefix}💥 TASK_EXCEPTION task={task_name} "
                f"error={type(exc).__name__}: {exc}"
            )

    task.add_done_callback(_on_done)
    return task


def start_tool_call(
    *,
    name: str,
    arguments: str,
    user_id: str = "",
    timeout_seconds: int = 0,
    tool_call_id: Optional[str] = None,
) -> str:
    """登记正在运行的工具调用，返回 tool_call_id。"""
    ctx = current_request_context.get()
    runtime_id = tool_call_id or f"tool_{uuid.uuid4().hex[:12]}"
    started_at = time.monotonic()
    entry = {
        "tool_call_id": runtime_id,
        "name": name,
        "arguments_preview": (arguments or "")[:500],
        "user_id": user_id or (ctx.user_id if ctx else ""),
        "session_id": ctx.session_id if ctx else "",
        "trace_id": ctx.trace_id if ctx else "",
        "mode": ctx.mode if ctx else "",
        "skill_name": ctx.active_skill_name if ctx else "",
        "started_at": started_at,
        "last_warned_at": 0.0,
        "timeout_seconds": timeout_seconds,
        "thread_id": threading.get_ident(),
        "task_name": _safe_task_name(),
        "log_prefix": get_request_log_prefix(),
    }
    with _running_tools_lock:
        _running_tools[runtime_id] = entry
    return runtime_id


def finish_tool_call(tool_call_id: str):
    """移除正在运行的工具调用。"""
    if not tool_call_id:
        return
    with _running_tools_lock:
        _running_tools.pop(tool_call_id, None)


def get_running_tool_count() -> int:
    """返回当前正在运行的工具调用数量。"""
    with _running_tools_lock:
        return len(_running_tools)


async def tool_watchdog_loop(
    *,
    interval_seconds: int,
    stuck_threshold_seconds: int,
):
    """定期扫描运行中的工具，记录长时间未结束的调用。"""
    interval_seconds = max(1, int(interval_seconds))
    stuck_threshold_seconds = max(1, int(stuck_threshold_seconds))
    logger.info(
        f"🛡️ TOOL_WATCHDOG_STARTED interval={interval_seconds}s "
        f"stuck_threshold={stuck_threshold_seconds}s"
    )

    while True:
        await asyncio.sleep(interval_seconds)
        now = time.monotonic()
        stuck_entries = []
        with _running_tools_lock:
            for entry in _running_tools.values():
                elapsed = now - entry["started_at"]
                last_warned_at = entry.get("last_warned_at", 0.0)
                if elapsed < stuck_threshold_seconds:
                    continue
                if last_warned_at and now - last_warned_at < interval_seconds:
                    continue
                entry["last_warned_at"] = now
                stuck_entries.append(dict(entry, elapsed_seconds=int(elapsed)))

        for entry in stuck_entries:
            prefix = entry.get("log_prefix", "")
            logger.error(
                f"{prefix}🧰 TOOL_STUCK_DETECTED "
                f"tool_call_id={entry.get('tool_call_id')} "
                f"name={entry.get('name')} "
                f"user={entry.get('user_id')} "
                f"session={entry.get('session_id')} "
                f"elapsed={entry.get('elapsed_seconds')}s "
                f"timeout={entry.get('timeout_seconds')}s "
                f"task={entry.get('task_name')} "
                f"thread={entry.get('thread_id')} "
                f"args={entry.get('arguments_preview')}"
            )


async def to_thread_logged(
    func: Callable,
    *args,
    operation: str = "",
    log=None,
    **kwargs,
):
    """在线程池中执行同步函数，并记录线程内未捕获异常。"""
    trace_prefix = get_request_log_prefix()
    task_logger = log or logger
    op_name = operation or getattr(func, "__name__", "sync_function")

    def _wrapped():
        thread_id = threading.get_ident()
        try:
            return func(*args, **kwargs)
        except BaseException as exc:
            task_logger.opt(exception=exc).error(
                f"{trace_prefix}🧵 THREAD_EXCEPTION operation={op_name} "
                f"thread={thread_id} error={type(exc).__name__}: {exc}"
            )
            raise

    return await asyncio.to_thread(_wrapped)


__all__ = [
    "create_monitored_task",
    "finish_tool_call",
    "get_running_tool_count",
    "install_global_exception_hooks",
    "start_tool_call",
    "to_thread_logged",
    "tool_watchdog_loop",
]
