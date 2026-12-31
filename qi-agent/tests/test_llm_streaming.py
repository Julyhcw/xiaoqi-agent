import asyncio
from types import SimpleNamespace

import httpx
import pytest

import config
from loguru import logger
from openai import APITimeoutError

from core.llm_client import (
    AsyncLLMClient,
    _build_chat_kwargs,
    _client_with_task_options,
    _empty_timing,
    _extract_reasoning_text,
    _llm_exception_diagnostics,
    _llm_http_timeout,
    _mark_timing_span,
    _sdk_stream_response_metadata,
    _stream_error_phase,
    _stream_timing_breakdown,
)
from core.request_context import RequestContext, current_request_context


class AsyncChunks:
    def __init__(self, chunks, *, retry_count=None, status_code=200, request_id=""):
        self.chunks = chunks
        request_headers = {}
        if retry_count is not None:
            request_headers["x-stainless-retry-count"] = str(retry_count)
        response_headers = {}
        if request_id:
            response_headers["x-request-id"] = request_id
        self.response = SimpleNamespace(
            status_code=status_code,
            headers=response_headers,
            request=SimpleNamespace(headers=request_headers),
        )

    def __aiter__(self):
        self._iter = iter(self.chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


def _chunk(delta, usage=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta)],
        usage=usage,
    )


def _delta(
    content=None,
    tool_calls=None,
    reasoning=None,
    reasoning_content=None,
    model_extra=None,
):
    return SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning=reasoning,
        reasoning_content=reasoning_content,
        model_extra=model_extra,
    )


def _tool_delta(index, call_id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _api_timeout_with_cause(cause):
    error = APITimeoutError(httpx.Request("POST", "https://example.com/chat"))
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("cause", "timeout_kind", "delivery_hint"),
    [
        (httpx.PoolTimeout("pool"), "pool", "not_sent"),
        (httpx.ConnectTimeout("connect"), "connect", "not_sent"),
        (httpx.WriteTimeout("write"), "write", "possibly_partial"),
        (httpx.ReadTimeout("read"), "read", "likely_sent"),
    ],
)
def test_llm_exception_diagnostics_unwraps_sdk_timeout(cause, timeout_kind, delivery_hint):
    diagnostics = _llm_exception_diagnostics(_api_timeout_with_cause(cause))

    assert diagnostics["cause_type"] == type(cause).__name__
    assert diagnostics["timeout_kind"] == timeout_kind
    assert diagnostics["request_delivery_hint"] == delivery_hint
    assert diagnostics["exception_chain"].startswith(
        f"APITimeoutError>{type(cause).__name__}"
    )


def test_mark_timing_span_records_phase_duration_not_cumulative_elapsed():
    span = _empty_timing()

    _mark_timing_span(span, now_iso="2026-06-24T10:00:01", elapsed_ms=1000)
    _mark_timing_span(span, now_iso="2026-06-24T10:00:03", elapsed_ms=3000)

    assert span["started_at"] == "2026-06-24T10:00:01"
    assert span["ended_at"] == "2026-06-24T10:00:03"
    assert span["elapsed_ms"] == 2000


def test_sdk_stream_response_metadata_extracts_retry_status_and_request_id():
    stream = SimpleNamespace(
        response=SimpleNamespace(
            status_code=200,
            headers={"x-request-id": "req-123"},
            request=SimpleNamespace(
                headers={"x-stainless-retry-count": "2"},
            ),
        )
    )

    assert _sdk_stream_response_metadata(stream) == {
        "sdk_retry_count": 2,
        "status_code": 200,
        "provider_request_id": "req-123",
    }


@pytest.mark.parametrize("value", [None, "", "bad", "-1"])
def test_sdk_stream_response_metadata_defaults_invalid_retry_count(value):
    stream = SimpleNamespace(
        response=SimpleNamespace(
            status_code=None,
            headers={},
            request=SimpleNamespace(
                headers={"x-stainless-retry-count": value},
            ),
        )
    )

    assert _sdk_stream_response_metadata(stream)["sdk_retry_count"] is None


def test_sdk_stream_response_metadata_returns_defaults_when_access_raises():
    class ExplodingSource:
        @property
        def response(self):
            raise RuntimeError("metadata access failed")

    assert _sdk_stream_response_metadata(ExplodingSource()) == {
        "sdk_retry_count": None,
        "status_code": None,
        "provider_request_id": "",
    }


@pytest.mark.parametrize(
    ("headers_ms", "raw_ms", "semantic_ms", "expected"),
    [
        (None, None, None, "before_response_headers"),
        (100, None, None, "before_raw_chunk"),
        (100, 120, None, "before_semantic_chunk"),
        (100, 120, 150, "after_semantic_chunk"),
    ],
)
def test_stream_error_phase_reports_last_reached_boundary(
    headers_ms,
    raw_ms,
    semantic_ms,
    expected,
):
    assert _stream_error_phase(headers_ms, raw_ms, semantic_ms) == expected


def test_stream_timing_breakdown_records_pre_semantic_phases():
    breakdown = _stream_timing_breakdown(
        total_elapsed_ms=2000,
        first_chunk_elapsed_ms=1500,
        thinking_span=_empty_timing(),
        content_span=_empty_timing(),
        tool_call_delta_span=_empty_timing(),
        response_headers_elapsed_ms=1000,
        first_raw_chunk_elapsed_ms=1200,
        sdk_retry_count=1,
        raw_chunks_before_first_semantic_count=1,
    )

    assert breakdown["request_to_response_headers_ms"] == 1000
    assert breakdown["response_headers_to_first_raw_chunk_ms"] == 200
    assert breakdown["first_raw_chunk_to_first_semantic_chunk_ms"] == 300
    assert breakdown["sdk_retry_count"] == 1
    assert breakdown["raw_chunks_before_first_semantic_count"] == 1


def _chat_kwargs(model="m", task_type="", temperature=None, stream=False, ctx=None):
    token = current_request_context.set(ctx)
    try:
        return _build_chat_kwargs(
            model=model,
            messages=[],
            temperature=temperature,
            stream=stream,
            task_type=task_type,
        )
    finally:
        current_request_context.reset(token)


def test_llm_models_file_selects_env_and_rejects_unknown_env(tmp_path, monkeypatch):
    path = tmp_path / "llm_models.py"
    path.write_text(
        "CONFIGS = {\n"
        "  'dev': {'default_model': 'm-dev', 'models': {'m-dev': {'api_key': 'd'}}},\n"
        "  'test': {'default_model': 'm-test', 'models': {'m-test': {'api_key': 'k', 'temperature': 0.1}}},\n"
        "  'prod': {'default_model': 'm-prod', 'models': {'m-prod': {'api_key': 'p'}}},\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("config.LLM_MODELS_ENV", "")
    with pytest.raises(ValueError, match="LLM_MODELS_ENV"):
        config._load_llm_models_file(path)

    monkeypatch.setattr("config.LLM_MODELS_ENV", "test")
    default_model, models = config._load_llm_models_file(path)
    assert default_model == "m-test"
    assert models["m-test"]["temperature"] == 0.1

    monkeypatch.setattr("config.LLM_MODELS_ENV", "staging")
    with pytest.raises(ValueError, match="staging"):
        config._load_llm_models_file(path)


def test_model_config_is_sent_as_openai_params(monkeypatch):
    monkeypatch.setattr("config.LLM_MODELS", {
        "m": {
            "base_url": "http://m/v1",
            "api_key": "m-key",
            "temperature": 0.7,
            "top_p": 0.8,
            "max_tokens": 2048,
            "extra_body": {
                "top_k": 20,
                "reasoning_effort": "low",
                "chat_template_kwargs": {"enable_thinking": True},
            },
        }
    })

    kwargs = _chat_kwargs(stream=True)

    assert kwargs == {
        "model": "m",
        "messages": [],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.7,
        "top_p": 0.8,
        "max_tokens": 2048,
        "extra_body": {
            "top_k": 20,
            "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": True},
        },
    }


def test_unconfigured_model_sends_no_extra_params():
    assert _chat_kwargs(model="unknown") == {"model": "unknown", "messages": [], "stream": False}


def test_client_uses_model_endpoint_and_falls_back_to_default(monkeypatch):
    monkeypatch.setattr("config.MODEL", "a")
    monkeypatch.setattr("config.LLM_MODELS", {
        "a": {"base_url": "http://a/v1", "api_key": "a-key"},
        "b": {"base_url": "http://b/v1", "api_key": "b-key"},
    })

    default_client = AsyncLLMClient()
    b_client = AsyncLLMClient(model="b")
    unknown_client = AsyncLLMClient(model="unknown")

    assert default_client.model == "a"
    assert default_client.client.api_key == "a-key"
    assert b_client.client.api_key == "b-key"
    assert str(b_client.client.base_url).rstrip("/") == "http://b/v1"
    assert unknown_client.model == "unknown"
    assert unknown_client.client.api_key == "a-key"


def test_request_enable_thinking_overrides_model_config(monkeypatch):
    monkeypatch.setattr("config.LLM_MODELS", {
        "m": {"extra_body": {
            "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }},
    })

    kwargs = _chat_kwargs(ctx=RequestContext(session_id="s1", user_id="u1", enable_thinking=False))

    assert kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True},
    }


def test_internal_task_disables_thinking_over_model_config(monkeypatch):
    monkeypatch.setattr("config.LLM_MODELS", {
        "m": {
            "temperature": 0.7,
            "extra_body": {
                "reasoning_effort": "medium",
                "chat_template_kwargs": {"enable_thinking": True},
            },
        },
    })

    kwargs = _chat_kwargs(task_type="message_classifier")

    assert kwargs["temperature"] == 0
    assert kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_bailian_thinking_switch_stays_in_extra_body(monkeypatch):
    monkeypatch.setattr("config.LLM_MODELS", {
        "m": {"extra_body": {"enable_thinking": True, "preserve_thinking": True}},
    })

    kwargs = _chat_kwargs(task_type="history_summary")

    assert kwargs["extra_body"] == {"enable_thinking": False, "preserve_thinking": True}


def test_caller_temperature_overrides_model_config(monkeypatch):
    monkeypatch.setattr("config.LLM_MODELS", {"m": {"temperature": 0.7}})

    assert _chat_kwargs(temperature=0.23)["temperature"] == 0.23


@pytest.mark.anyio
async def test_chat_with_tools_stream_sends_model_config(monkeypatch):
    monkeypatch.setattr("config.LLM_MODELS", {
        "test-model": {
            "base_url": "http://test-llm/v1",
            "api_key": "test-key",
            "temperature": 0.12,
            "presence_penalty": 1.8,
            "extra_body": {"top_k": 56, "chat_template_kwargs": {"enable_thinking": True}},
        },
    })
    client = AsyncLLMClient()
    seen = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            seen.update(kwargs)
            return AsyncChunks([])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    events = []
    async for event in client.chat_with_tools_stream([], [], system_prompt="sys"):
        events.append(event)

    assert seen["temperature"] == 0.12
    assert seen["presence_penalty"] == 1.8
    assert seen["extra_body"] == {"top_k": 56, "chat_template_kwargs": {"enable_thinking": True}}
    assert events[-1]["type"] == "complete"


def test_async_client_request_model_overrides_default(monkeypatch):
    monkeypatch.setattr("config.MODEL", "deepseek-flash")
    monkeypatch.setattr("config.LLM_MODELS", {
        "deepseek-flash": {"base_url": "http://ds/v1", "api_key": "ds-key"},
    })
    assert AsyncLLMClient().model == "deepseek-flash"
    assert AsyncLLMClient(model="qwen3.8_27b").model == "qwen3.8_27b"
    assert AsyncLLMClient(model=None).model == "deepseek-flash"


def test_build_chat_kwargs_applies_task_profile(monkeypatch):
    monkeypatch.setattr(
        "config.get_llm_task_profile",
        lambda task_type: {
            "model": "judge-model",
            "enable_thinking": False,
            "temperature": 0,
            "top_p": 0.1,
            "top_k": 5,
            "min_p": 0.05,
            "presence_penalty": 0.2,
            "repetition_penalty": 1.1,
            "max_tokens": 64,
            "timeout_seconds": 8,
            "preserve_thinking": False,
            "thinking_token_budget": 128,
        } if task_type == "grounding_judge" else {},
        raising=False,
    )
    token = current_request_context.set(None)
    try:
        kwargs = _build_chat_kwargs(
            model="main-model",
            messages=[],
            temperature=None,
            task_type="grounding_judge",
        )
    finally:
        current_request_context.reset(token)

    assert kwargs["model"] == "judge-model"
    assert kwargs["temperature"] == 0
    assert kwargs["top_p"] == 0.1
    assert kwargs["max_tokens"] == 64
    assert "timeout" not in kwargs
    assert kwargs["extra_body"]["top_k"] == 5
    assert kwargs["extra_body"]["min_p"] == 0.05
    assert kwargs["extra_body"]["presence_penalty"] == 0.2
    assert kwargs["extra_body"]["repetition_penalty"] == 1.1
    assert kwargs["extra_body"]["thinking_token_budget"] == 128
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert kwargs["extra_body"]["chat_template_kwargs"]["preserve_thinking"] is False


def test_internal_task_profile_can_disable_sdk_retries(monkeypatch):
    """A short internal deadline must not be multiplied by OpenAI SDK retries."""
    monkeypatch.setattr(
        "config.get_llm_task_profile",
        lambda task_type: {"max_retries": 0} if task_type == "completion_gate_judge" else {},
        raising=False,
    )
    seen = {}

    class FakeClient:
        def with_options(self, **options):
            seen.update(options)
            return "request-client"

    assert _client_with_task_options(FakeClient(), "completion_gate_judge") == "request-client"
    assert seen["max_retries"] == 0
    assert isinstance(seen["timeout"], httpx.Timeout)
    assert seen["timeout"].read == 90


def test_non_stream_llm_timeout_uses_four_phases_and_legacy_profile_read(monkeypatch):
    monkeypatch.setattr("config.LLM_CONNECT_TIMEOUT_SECONDS", 4, raising=False)
    monkeypatch.setattr("config.LLM_POOL_TIMEOUT_SECONDS", 3, raising=False)
    monkeypatch.setattr("config.LLM_WRITE_TIMEOUT_SECONDS", 9, raising=False)
    monkeypatch.setattr("config.LLM_READ_TIMEOUT_SECONDS", 90, raising=False)
    monkeypatch.setattr(
        "config.get_llm_task_profile",
        lambda task_type: {"timeout_seconds": 8} if task_type == "judge" else {},
        raising=False,
    )

    timeout = _llm_http_timeout(task_type="judge")

    assert timeout.connect == 4
    assert timeout.pool == 3
    assert timeout.write == 9
    assert timeout.read == 8


def test_task_profile_can_override_each_http_timeout_phase(monkeypatch):
    monkeypatch.setattr(
        "config.get_llm_task_profile",
        lambda task_type: {
            "timeout_seconds": 99,
            "connect_timeout_seconds": 1,
            "pool_timeout_seconds": 2,
            "write_timeout_seconds": 3,
            "read_timeout_seconds": 4,
        } if task_type == "judge" else {},
        raising=False,
    )

    timeout = _llm_http_timeout(task_type="judge")

    assert timeout.connect == 1
    assert timeout.pool == 2
    assert timeout.write == 3
    assert timeout.read == 4


def test_default_internal_classifier_profiles_disable_thinking(monkeypatch):

    token = current_request_context.set(None)
    try:
        kwargs = _build_chat_kwargs(
            model="main-model",
            messages=[],
            temperature=None,
            task_type="message_classifier",
        )
    finally:
        current_request_context.reset(token)

    assert kwargs["temperature"] == 0
    assert "timeout" not in kwargs
    assert _llm_http_timeout(task_type="message_classifier").read == 30
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.anyio
async def test_chat_with_tools_stream_omits_unset_sampling_kwargs(monkeypatch):
    client = AsyncLLMClient()
    seen = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            seen.update(kwargs)
            return AsyncChunks([])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    events = []
    async for event in client.chat_with_tools_stream([], [], system_prompt="sys"):
        events.append(event)

    assert "temperature" not in seen
    assert "top_p" not in seen
    assert "presence_penalty" not in seen
    assert "max_tokens" not in seen
    assert seen["stream_options"] == {"include_usage": True}
    assert "extra_body" not in seen
    assert events[-1]["type"] == "complete"


@pytest.mark.anyio
async def test_chat_with_tools_stream_yields_content_chunks():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            assert kwargs["stream"] is True
            return AsyncChunks([
                _chunk(_delta(content="你")),
                _chunk(_delta(content="好")),
            ])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    events = []
    async for event in client.chat_with_tools_stream([], [], system_prompt="sys"):
        events.append(event)

    assert events[:-1] == [
        {"type": "content", "chunk": "你"},
        {"type": "content", "chunk": "好"},
    ]
    assert events[-1]["type"] == "complete"
    assert events[-1]["content"] == "你好"
    assert events[-1]["tool_calls"] == []


@pytest.mark.anyio
async def test_chat_with_tools_stream_records_pre_semantic_phases(monkeypatch):
    client = AsyncLLMClient()
    clock = iter([1000, 1200, 1500, 2000])
    monkeypatch.setattr("core.llm_client._elapsed_ms", lambda *args, **kwargs: next(clock))

    class FakeCompletions:
        async def create(self, **kwargs):
            return AsyncChunks(
                [
                    _chunk(_delta()),
                    _chunk(_delta(content="答案")),
                ],
                retry_count=1,
                request_id="req-phase",
            )

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    events = [event async for event in client.chat_with_tools_stream([], [])]

    breakdown = events[-1]["timing"]["breakdown"]
    assert breakdown["request_to_response_headers_ms"] == 1000
    assert breakdown["response_headers_to_first_raw_chunk_ms"] == 200
    assert breakdown["first_raw_chunk_to_first_semantic_chunk_ms"] == 300
    assert breakdown["request_to_first_chunk_ms"] == 1500
    assert breakdown["sdk_retry_count"] == 1
    assert breakdown["raw_chunks_before_first_semantic_count"] == 1


@pytest.mark.anyio
async def test_chat_with_tools_stream_disables_sdk_retries_and_uses_stream_timeout(monkeypatch):
    monkeypatch.setattr("config.LLM_STREAM_SDK_MAX_RETRIES", 0, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_CONNECT_TIMEOUT_SECONDS", 4, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_POOL_TIMEOUT_SECONDS", 3, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_WRITE_TIMEOUT_SECONDS", 9, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_READ_TIMEOUT_SECONDS", 29, raising=False)
    client = AsyncLLMClient()
    seen = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            return AsyncChunks([_chunk(_delta(content="ok"))])

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

        def with_options(self, **options):
            seen.update(options)
            return self

    client.client = FakeClient()

    events = [event async for event in client.chat_with_tools_stream([], [])]

    assert events[-1]["content"] == "ok"
    assert seen["max_retries"] == 0
    assert isinstance(seen["timeout"], httpx.Timeout)
    assert seen["timeout"].connect == 4
    assert seen["timeout"].pool == 3
    assert seen["timeout"].write == 9
    assert seen["timeout"].read == 29


@pytest.mark.anyio
async def test_chat_with_tools_stream_retries_once_before_semantic_chunk(monkeypatch):
    monkeypatch.setattr("config.LLM_STREAM_APP_MAX_RETRIES", 1, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_FIRST_SEMANTIC_DEADLINE_SECONDS", 1, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_RETRY_MIN_REMAINING_SECONDS", 0, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_RETRY_DELAY_SECONDS", 0, raising=False)
    client = AsyncLLMClient()
    calls = {"count": 0}
    messages = []

    class FakeCompletions:
        async def create(self, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise httpx.ReadTimeout(
                    "first attempt timed out",
                    request=httpx.Request("POST", "https://example.com/chat"),
                )
            return AsyncChunks([_chunk(_delta(content="第二次成功"))])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    sink_id = logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        events = [event async for event in client.chat_with_tools_stream([], [])]
    finally:
        logger.remove(sink_id)

    assert calls["count"] == 2
    assert events[:-1] == [
        {"type": "retry", "attempt": 2, "reason": "httpx_readtimeout"},
        {"type": "content", "chunk": "第二次成功"},
    ]
    breakdown = events[-1]["timing"]["breakdown"]
    assert breakdown["app_retry_count"] == 1
    assert breakdown["attempt_count"] == 2
    assert breakdown["sdk_retry_count"] == 0
    assert breakdown["first_semantic_deadline_hit"] == 0
    output = "\n".join(messages)
    assert "LLM_STREAM_ATTEMPT_ERROR" in output
    assert "cause_type=none" in output
    assert "timeout_kind=read" in output
    assert "request_delivery_hint=likely_sent" in output


@pytest.mark.anyio
async def test_chat_with_tools_stream_does_not_retry_after_semantic_chunk(monkeypatch):
    monkeypatch.setattr("config.LLM_STREAM_APP_MAX_RETRIES", 1, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_FIRST_SEMANTIC_DEADLINE_SECONDS", 1, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_RETRY_MIN_REMAINING_SECONDS", 0, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_RETRY_DELAY_SECONDS", 0, raising=False)
    client = AsyncLLMClient()
    calls = {"count": 0}

    class BrokenAfterContent:
        def __aiter__(self):
            self.index = 0
            return self

        async def __anext__(self):
            self.index += 1
            if self.index == 1:
                return _chunk(_delta(content="已经输出"))
            raise httpx.ReadTimeout(
                "body timed out",
                request=httpx.Request("POST", "https://example.com/chat"),
            )

    class FakeCompletions:
        async def create(self, **kwargs):
            calls["count"] += 1
            return BrokenAfterContent()

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    with pytest.raises(httpx.ReadTimeout, match="body timed out"):
        _ = [event async for event in client.chat_with_tools_stream([], [])]

    assert calls["count"] == 1


@pytest.mark.anyio
async def test_chat_with_tools_stream_enforces_first_semantic_deadline(monkeypatch):
    monkeypatch.setattr("config.LLM_STREAM_APP_MAX_RETRIES", 1, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_FIRST_SEMANTIC_DEADLINE_SECONDS", 0.02, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_RETRY_MIN_REMAINING_SECONDS", 0, raising=False)
    monkeypatch.setattr("config.LLM_STREAM_RETRY_DELAY_SECONDS", 0, raising=False)
    client = AsyncLLMClient()
    calls = {"count": 0}

    class SlowChunks:
        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.sleep(0.1)
            return _chunk(_delta(content="too late"))

    class FakeCompletions:
        async def create(self, **kwargs):
            calls["count"] += 1
            return SlowChunks()

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    with pytest.raises(TimeoutError, match="first semantic chunk deadline exceeded"):
        _ = [event async for event in client.chat_with_tools_stream([], [])]

    assert calls["count"] == 1


@pytest.mark.anyio
async def test_chat_with_tools_stream_logs_phase_boundaries_without_payload():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            return AsyncChunks(
                [_chunk(_delta(content="不要写进日志的答案"))],
                retry_count=2,
                request_id="req-log",
            )

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    messages = []
    sink_id = logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        _ = [event async for event in client.chat_with_tools_stream([], [])]
    finally:
        logger.remove(sink_id)

    output = "\n".join(
        message
        for message in messages
        if any(
            event_name in message
            for event_name in (
                "LLM_STREAM_HEADERS",
                "LLM_STREAM_FIRST_RAW_CHUNK",
                "LLM_STREAM_FIRST_SEMANTIC_CHUNK",
            )
        )
    )
    assert "LLM_STREAM_HEADERS" in output
    assert "LLM_STREAM_FIRST_RAW_CHUNK" in output
    assert "LLM_STREAM_FIRST_SEMANTIC_CHUNK" in output
    assert "sdk_retry_count=2" in output
    assert "semantic_type=content" in output
    assert "不要写进日志的答案" not in output


@pytest.mark.anyio
async def test_chat_with_tools_stream_records_stream_without_semantic_delta():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            return AsyncChunks([
                _chunk(_delta()),
                _chunk(_delta()),
            ])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    events = [event async for event in client.chat_with_tools_stream([], [])]

    breakdown = events[-1]["timing"]["breakdown"]
    assert breakdown["request_to_first_chunk_ms"] == breakdown["llm_request_ms"]
    assert breakdown["first_raw_chunk_to_first_semantic_chunk_ms"] == 0
    assert breakdown["raw_chunks_before_first_semantic_count"] == 2


@pytest.mark.anyio
async def test_chat_with_tools_stream_logs_error_before_response_headers():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            raise RuntimeError("headers down")

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    messages = []
    sink_id = logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        with pytest.raises(RuntimeError, match="headers down"):
            _ = [event async for event in client.chat_with_tools_stream([], [])]
    finally:
        logger.remove(sink_id)

    output = "\n".join(messages)
    assert "LLM_STREAM_ERROR" in output
    assert "phase=before_response_headers" in output
    assert "sdk_retry_count=unknown" in output
    assert "headers_seen=false" in output
    assert "raw_chunk_seen=false" in output
    assert "semantic_chunk_seen=false" in output


@pytest.mark.anyio
async def test_chat_with_tools_stream_logs_wrapped_timeout_cause():
    client = AsyncLLMClient()
    wrapped = _api_timeout_with_cause(httpx.PoolTimeout("pool busy"))

    class FakeCompletions:
        async def create(self, **kwargs):
            raise wrapped

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    messages = []
    sink_id = logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        with pytest.raises(APITimeoutError):
            _ = [event async for event in client.chat_with_tools_stream([], [])]
    finally:
        logger.remove(sink_id)

    output = "\n".join(messages)
    assert "LLM_STREAM_ERROR" in output
    assert "phase=before_response_headers" in output
    assert "cause_type=PoolTimeout" in output
    assert "timeout_kind=pool" in output
    assert "request_delivery_hint=not_sent" in output
    assert "exception_chain=APITimeoutError>PoolTimeout" in output


@pytest.mark.anyio
async def test_chat_logs_wrapped_timeout_cause_and_task_type():
    client = AsyncLLMClient()
    wrapped = _api_timeout_with_cause(httpx.ReadTimeout("provider slow"))

    class FakeCompletions:
        async def create(self, **kwargs):
            raise wrapped

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    messages = []
    sink_id = logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        with pytest.raises(APITimeoutError):
            await client.chat([], task_type="message_classifier")
    finally:
        logger.remove(sink_id)

    output = "\n".join(messages)
    assert "LLM_ERROR mode=chat" in output
    assert "task_type=message_classifier" in output
    assert "cause_type=ReadTimeout" in output
    assert "timeout_kind=read" in output
    assert "request_delivery_hint=likely_sent" in output


@pytest.mark.anyio
async def test_chat_with_tools_stream_preserves_original_error_when_metadata_access_raises():
    client = AsyncLLMClient()

    class OriginalError(RuntimeError):
        @property
        def response(self):
            raise RuntimeError("metadata access failed")

    original_error = OriginalError("request failed")

    class FakeCompletions:
        async def create(self, **kwargs):
            raise original_error

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    with pytest.raises(OriginalError) as caught:
        _ = [event async for event in client.chat_with_tools_stream([], [])]

    assert caught.value is original_error


@pytest.mark.anyio
async def test_chat_with_tools_stream_logs_error_before_semantic_chunk():
    client = AsyncLLMClient()

    class BrokenChunks(AsyncChunks):
        def __aiter__(self):
            self.index = 0
            return self

        async def __anext__(self):
            self.index += 1
            if self.index == 1:
                return _chunk(_delta())
            raise RuntimeError("body down")

    class FakeCompletions:
        async def create(self, **kwargs):
            return BrokenChunks([], retry_count=1)

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    messages = []
    sink_id = logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        with pytest.raises(RuntimeError, match="body down"):
            _ = [event async for event in client.chat_with_tools_stream([], [])]
    finally:
        logger.remove(sink_id)

    output = "\n".join(messages)
    assert "phase=before_semantic_chunk" in output
    assert "sdk_retry_count=1" in output
    assert "headers_seen=true" in output
    assert "raw_chunk_seen=true" in output
    assert "semantic_chunk_seen=false" in output
    assert "raw_before_semantic=1" in output


@pytest.mark.anyio
async def test_chat_with_tools_stream_yields_thinking_chunks():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            return AsyncChunks([
                _chunk(_delta(reasoning="先分析")),
                _chunk(_delta(model_extra={"reasoning": "再判断"})),
                _chunk(_delta(content="答案")),
            ])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    events = []
    async for event in client.chat_with_tools_stream([], [], system_prompt="sys"):
        events.append(event)

    assert events[:-1] == [
        {"type": "thinking", "chunk": "先分析"},
        {"type": "thinking", "chunk": "再判断"},
        {"type": "content", "chunk": "答案"},
    ]
    assert events[-1]["type"] == "complete"
    assert events[-1]["content"] == "答案"
    assert events[-1]["thinking"] == "先分析再判断"
    assert events[-1]["timing"]["total"]["elapsed_ms"] >= 0
    assert events[-1]["timing"]["thinking"]["elapsed_ms"] >= 0
    assert events[-1]["timing"]["content"]["elapsed_ms"] >= 0
    breakdown = events[-1]["timing"]["breakdown"]
    assert breakdown["llm_request_ms"] == events[-1]["timing"]["total"]["elapsed_ms"]
    assert breakdown["request_to_first_chunk_ms"] >= 0
    assert breakdown["first_chunk_to_complete_ms"] >= 0
    assert breakdown["silent_elapsed_ms"] >= 0


@pytest.mark.anyio
async def test_chat_with_tools_stream_yields_bailian_reasoning_content_chunks():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            return AsyncChunks([
                _chunk(_delta(reasoning_content="百炼思考")),
                _chunk(_delta(content="答案")),
            ])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    events = []
    async for event in client.chat_with_tools_stream([], [], system_prompt="sys"):
        events.append(event)

    assert events[:-1] == [
        {"type": "thinking", "chunk": "百炼思考"},
        {"type": "content", "chunk": "答案"},
    ]
    assert events[-1]["thinking"] == "百炼思考"


def test_extract_reasoning_text_reads_supported_fields():
    assert _extract_reasoning_text(SimpleNamespace(reasoning="r1")) == "r1"
    assert _extract_reasoning_text(SimpleNamespace(reasoning_content="r2")) == "r2"
    assert _extract_reasoning_text(SimpleNamespace(model_extra={"reasoning": "r3"})) == "r3"
    assert _extract_reasoning_text(SimpleNamespace(model_extra={"reasoning_content": "r4"})) == "r4"


def test_extract_reasoning_text_ignores_expected_attribute_errors():
    class OddMessage:
        def __getattr__(self, name):
            raise ValueError(name)

    assert _extract_reasoning_text(OddMessage()) is None


@pytest.mark.anyio
async def test_chat_with_tools_stream_aggregates_tool_call_deltas():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            return AsyncChunks([
                _chunk(_delta(tool_calls=[
                    _tool_delta(0, call_id="call_1", name="get_current_datetime", arguments="{")
                ])),
                _chunk(_delta(tool_calls=[
                    _tool_delta(0, arguments="}")
                ])),
            ])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    events = []
    async for event in client.chat_with_tools_stream([], []):
        events.append(event)

    assert events == [
        {
            "type": "complete",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_current_datetime", "arguments": "{}"},
                }
            ],
            "usage_info": None,
            "thinking": "",
            "timing": {
                "total": {
                    "started_at": events[-1]["timing"]["total"]["started_at"],
                    "ended_at": events[-1]["timing"]["total"]["ended_at"],
                    "elapsed_ms": events[-1]["timing"]["total"]["elapsed_ms"],
                },
                "thinking": {
                    "started_at": None,
                    "ended_at": None,
                    "elapsed_ms": 0,
                },
                "content": {
                    "started_at": None,
                    "ended_at": None,
                    "elapsed_ms": 0,
                },
                "breakdown": {
                    "llm_request_ms": events[-1]["timing"]["total"]["elapsed_ms"],
                    "request_to_first_chunk_ms": events[-1]["timing"]["breakdown"]["request_to_first_chunk_ms"],
                    "first_chunk_to_complete_ms": events[-1]["timing"]["breakdown"]["first_chunk_to_complete_ms"],
                    "tool_call_delta_elapsed_ms": events[-1]["timing"]["breakdown"]["tool_call_delta_elapsed_ms"],
                    "silent_elapsed_ms": events[-1]["timing"]["breakdown"]["silent_elapsed_ms"],
                    "request_to_response_headers_ms": events[-1]["timing"]["breakdown"]["request_to_response_headers_ms"],
                    "response_headers_to_first_raw_chunk_ms": events[-1]["timing"]["breakdown"]["response_headers_to_first_raw_chunk_ms"],
                    "first_raw_chunk_to_first_semantic_chunk_ms": events[-1]["timing"]["breakdown"]["first_raw_chunk_to_first_semantic_chunk_ms"],
                    "sdk_retry_count": 0,
                    "raw_chunks_before_first_semantic_count": 0,
                    "app_retry_count": 0,
                    "attempt_count": 1,
                    "first_semantic_deadline_hit": 0,
                },
            },
        }
    ]


@pytest.mark.anyio
async def test_chat_with_tools_stream_ignores_usage_only_empty_choices_tail():
    client = AsyncLLMClient()

    class FakeCompletions:
        async def create(self, **kwargs):
            usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5)
            return AsyncChunks([
                _chunk(_delta(content="ok")),
                SimpleNamespace(choices=[], usage=usage),
            ])

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    events = []
    async for event in client.chat_with_tools_stream([], []):
        events.append(event)

    assert events[-1]["type"] == "complete"
    assert events[-1]["content"] == "ok"
    assert events[-1]["usage_info"] == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
    }
