import asyncio

import pytest
from loguru import logger

import main


def _reset_limiter_state(monkeypatch, *, global_limit=10, per_user=10, per_session=1):
    monkeypatch.setattr(main.config, "MAX_CONCURRENT_REQUESTS", global_limit)
    monkeypatch.setattr(main.config, "MAX_CONCURRENT_PER_USER", per_user)
    monkeypatch.setattr(main.config, "MAX_CONCURRENT_PER_SESSION", per_session, raising=False)
    monkeypatch.setattr(main, "global_semaphore", asyncio.Semaphore(global_limit))
    monkeypatch.setattr(main, "user_semaphores", {})
    monkeypatch.setattr(main, "user_semaphores_lock", asyncio.Lock())
    monkeypatch.setattr(main, "_semaphore_last_used", {})
    monkeypatch.setattr(main, "session_semaphores", {}, raising=False)
    monkeypatch.setattr(main, "session_semaphores_lock", asyncio.Lock(), raising=False)
    monkeypatch.setattr(main, "_session_semaphore_last_used", {}, raising=False)


@pytest.mark.anyio
async def test_concurrency_limiter_allows_same_user_different_sessions(monkeypatch):
    _reset_limiter_state(monkeypatch, global_limit=10, per_user=10, per_session=1)

    active = 0
    max_active = 0
    state_lock = asyncio.Lock()
    both_entered = asyncio.Event()
    release = asyncio.Event()

    async def run(session_id):
        nonlocal active, max_active
        async with main.concurrency_limiter("same-user", session_id):
            async with state_lock:
                active += 1
                max_active = max(max_active, active)
                if active == 2:
                    both_entered.set()
            await release.wait()
            async with state_lock:
                active -= 1

    tasks = [
        asyncio.create_task(run("session-a")),
        asyncio.create_task(run("session-b")),
    ]
    try:
        await asyncio.wait_for(both_entered.wait(), timeout=0.5)
    finally:
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)

    for result in results:
        if isinstance(result, Exception):
            raise result
    assert max_active == 2


@pytest.mark.anyio
async def test_concurrency_limiter_serializes_same_user_same_session(monkeypatch):
    _reset_limiter_state(monkeypatch, global_limit=10, per_user=10, per_session=1)

    active = 0
    max_active = 0
    state_lock = asyncio.Lock()
    first_entered = asyncio.Event()
    release = asyncio.Event()

    async def run():
        nonlocal active, max_active
        async with main.concurrency_limiter("same-user", "same-session"):
            async with state_lock:
                active += 1
                max_active = max(max_active, active)
                first_entered.set()
            await release.wait()
            async with state_lock:
                active -= 1

    first = asyncio.create_task(run())
    try:
        await asyncio.wait_for(first_entered.wait(), timeout=0.5)
        second = asyncio.create_task(run())
        await asyncio.sleep(0.05)
        assert active == 1
        release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)
    finally:
        release.set()

    for result in results:
        if isinstance(result, Exception):
            raise result
    assert max_active == 1


@pytest.mark.anyio
async def test_concurrency_limiter_logs_wait_breakdown(monkeypatch):
    _reset_limiter_state(monkeypatch, global_limit=1, per_user=1, per_session=1)
    monkeypatch.setattr(main.config, "CONCURRENCY_SLOW_WAIT_THRESHOLD_MS", 1, raising=False)
    messages = []
    sink_id = logger.add(lambda message: messages.append(str(message)), format="{message}")
    first_entered = asyncio.Event()
    release = asyncio.Event()

    async def first():
        async with main.concurrency_limiter("user", "session-a"):
            first_entered.set()
            await release.wait()

    timing = {}
    first_task = asyncio.create_task(first())
    try:
        await asyncio.wait_for(first_entered.wait(), timeout=0.5)

        async def second():
            async with main.concurrency_limiter(
                "user-2",
                "session-b",
                timing=timing,
                request_logger=logger,
                trace_prefix="[trace=wait-test] ",
            ):
                return True

        second_task = asyncio.create_task(second())
        await asyncio.sleep(0.02)
        release.set()
        assert await second_task is True
    finally:
        release.set()
        await first_task
        logger.remove(sink_id)

    output = "\n".join(messages)
    assert timing["concurrency_wait_ms"] >= 1
    assert "CONCURRENCY_ACQUIRED" in output
    assert "phase_cn=已获取并发名额" in output
    assert "global_wait_ms=" in output
