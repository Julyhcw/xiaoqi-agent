"""现代模块化 AgentLoop 核心驱动。

组合 CardHandlerMixin、ToolDispatcherMixin 与 StreamAdapterMixin，
提供无 finish 工具的自然停止循环、流式事件流、显式任务进度（update_plan）与安全熔断。
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import time
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import config
from core.card_handler import CardHandlerMixin
from core.context_state import empty_context_state
from core.execution_facts import strip_execution_fact_blocks
from core.llm_client import AsyncLLMClient
from core.logging_config import get_logger
from core.loop_constants import (
    ACTIVE_TASK_CONTROL_RESPONSES,
    AgentStep,
    COMMON_TOOL_NAMES,
    GROUNDING_META_TOOLS,
    GROUNDING_POLICIES,
    ReasoningResult,
    SKILL_BUSINESS_EVIDENCE_TOOLS,
    SKILL_BUSINESS_EXECUTION_TOOLS,
    SKILL_EXEC_DEPENDENCY_TOOLS,
    SKILL_FILE_DOCUMENT_EVIDENCE_TOOLS,
    SKILL_META_INFO_TOOLS,
    SYSTEM_INFO_TOOLS,
    SkillExecPlan,
    ToolFailureDisposition,
    UserFacingFailure,
    _add_usage_info,
    _empty_timing,
    _event_timestamp,
    _merge_timing_breakdown,
    _merge_usage_source,
    _normalize_usage_info,
    _timing,
)
from core.request_context import get_request_log_prefix
from core.stream_adapter import StreamAdapterMixin
from core.tool_dispatcher import ToolDispatcherMixin
from tools.base import ToolRegistry, get_registry
from tools.plan_tools import format_plan_status_message, is_plan_all_done, normalize_plan_steps
from tools.skill_switch_tools import SWITCH_SKILL_TOOL_NAME


class AgentLoop(CardHandlerMixin, ToolDispatcherMixin, StreamAdapterMixin):
    """现代异步 Agent Loop：自然停止、模块化工具派发、卡片协议与显式计划进度。"""

    _INTERNAL_MESSAGE_PREFIXES = (
        "[系统提示]",
        "[系统纠偏]",
        "[系统完成校验未通过]",
    )

    def __init__(
        self,
        name: str = "助手",
        system_prompt: str = None,
        react_system_prompt: str = None,  # 兼容旧参数，不再作为替代 prompt 使用
        react_temperature: float = 0.7,
        react_max_iterations: int = 10,
        max_iterations: int = 10,
        max_tool_calls: int = 30,  # 执行预算控制
        verbose: bool = True,
        user_id: str = None,
        registry: ToolRegistry = None,
        skill_execution_guard=None,
        on_tool_start=None,   # async callable(name, arguments) -> None
        on_tool_end=None,     # async callable(name, result) -> None
        on_tool_progress=None, # async callable(name, chunk: str) -> None
        model: str = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.react_system_prompt = react_system_prompt
        self.react_temperature = react_temperature
        self.react_max_iterations = react_max_iterations
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.verbose = verbose
        self.user_id = user_id
        self.on_tool_start = on_tool_start      # 工具执行开始回调（用于流式实时推送）
        self.on_tool_end = on_tool_end          # 工具执行结束回调
        self.on_tool_progress = on_tool_progress  # 工具执行进度回调（用于流式 stdout 推送）
        self.on_tool_approval_required = None   # 工具执行确认请求回调
        self.on_tool_approval_resolved = None   # 工具执行确认结果回调

        # 日志器（必须在其他操作之前初始化）
        self.logger = get_logger(f"agent:{user_id}" if user_id else "agent")

        self.llm = AsyncLLMClient(model=model)
        if registry is not None:
            self.registry = registry
        else:
            self.logger.warning("⚠️ 未传入 per-agent registry，回退到全局 registry（文件工具可能无权限校验）")
            self.registry = get_registry()
        self.skill_execution_guard = skill_execution_guard

        self.messages: List[Dict] = []
        self.session_id: str = ""
        self.context_state: Dict = empty_context_state()
        self.runtime_context: str = ""
        self._runtime_context_request_meta: Dict[str, Any] = {}
        self._runtime_context_frontend_events: List[Dict] = []
        self._runtime_context_extra_sections: List[str] = []
        self._total_tool_calls: int = 0  # 总工具调用计数
        self.steps: List[AgentStep] = []
        self.hooks: Dict[str, List[Callable]] = {
            "before_reasoning": [],
            "after_reasoning": [],
            "before_acting": [],
            "after_acting": [],
            "before_finalize": [],
            "on_iteration_limit": [],   # payload: {"total_calls": int, "reason": str}
            "on_tool_error": [],        # payload: {"tool_name": str, "error": str, "tool_call_id": str}
            "on_repeated_call": [],     # payload: {"tool_name": str, "call_key": str, "count": int}
        }
        self.terminal_state: Dict[str, Any] = {}

        # 追踪当前已准备的 skill_dir，用于自动设置 exec_command 的 cwd
        self._last_skill_dir: Optional[str] = None
        self._last_skill_name: Optional[str] = None
        self._active_skill_constraint: str = ""
        # 当前请求被服务端明确路由到的 Skill。该状态用于执行层兜底，
        # 避免低思考模型跳过 Skill 流程直接编造答案。
        self.required_skill_name: Optional[str] = None
        # Skill 声明允许无工具直接回答时，运行态会覆盖该默认值。
        self.allow_no_tool_response: bool = False
        self.route_result: Dict = {}
        self.active_task_context: Dict = {}
        self.skill_schema_tool_names = set()
        self.intermediate_steps: List[Dict] = []
        self._tool_call_timings: Dict[str, Dict] = {}
        self._tool_call_log_refs: Dict[str, Dict] = {}
        self._successful_side_effect_calls: Dict[str, str] = {}
        self._side_effect_execution_locks: Dict[str, asyncio.Lock] = {}
        self.final_timing: Dict = {}
        self.card_collector = None
        self.skill_switch_handler = None
        self.skill_switch_count = 0
        self.skill_runtime_epoch = 1
        # 每轮仅允许一次模型协议纠偏，避免旧版工具参数/未知工具调用形成长循环。
        self._model_protocol_correction_count: int = 0
        # 每个请求最多把正文卡片协议恢复为一次内部 emit_card 调用。
        self._content_card_recovery_count: int = 0
        # 每个请求最多从本轮成功业务结果恢复一次显式要求的卡片。
        self._business_result_card_recovery_count: int = 0
        # 显式任务进度计划（由 update_plan 更新，随 context_state 持久化防压缩丢失）
        self.active_plan: List[Dict[str, str]] = []
        self._plan_progress_queue: Optional[asyncio.Queue] = None

    def update_active_plan(self, steps: List[Dict[str, str]], note: str = "") -> List[Dict[str, str]]:
        """更新当前显式任务进度并同步至 context_state 与流式 status 事件队列。"""
        normalized = normalize_plan_steps(steps)
        if not normalized:
            return []
        self.active_plan = [] if is_plan_all_done(normalized) else list(normalized)
        if not isinstance(getattr(self, "context_state", None), dict):
            self.context_state = empty_context_state()
        self.context_state["active_plan"] = list(self.active_plan)
        queue = self._plan_progress_queue
        if queue is not None:
            queue.put_nowait({
                "type": "status",
                "phase": "plan_update",
                "message": format_plan_status_message(normalized, note),
                "plan": normalized,
            })
        return normalized

    def _log_prefix(self) -> str:
        return get_request_log_prefix()

    def add_hook(self, name: str, callback: Callable):
        if name not in self.hooks:
            raise ValueError(f"Unknown hook: {name}")
        self.hooks[name].append(callback)

    async def _run_hooks(self, name: str, payload: Dict):
        for callback in self.hooks.get(name, []):
            try:
                result = callback(payload)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                self.logger.warning(
                    f"{self._log_prefix()}⚠️ AGENT_HOOK_ERROR hook={name} "
                    f"error={type(exc).__name__}: {exc}"
                )

    def reset_messages(self):
        """重置消息历史"""
        self.messages = []
        self._total_tool_calls = 0
        self._last_skill_dir = None
        self._last_skill_name = None
        self.required_skill_name = None
        self.steps = []
        self.terminal_state = {}
        self._reset_side_effect_execution_state()
        if self.card_collector is not None:
            self.card_collector.clear()
        self.card_collector = None
        self.registry.unregister("emit_card")
        # 先从 registry 注销旧 schema 工具，再清空集合
        self._unregister_skill_schema_tools()

        # 重置 skill 运行态，避免上一轮准备的 skill 在新对话中误判为可用
        # （messages 已清空，LLM 上下文里没有 skill body）
        # 注意：不修改 skill.is_active / active_skills，它们是请求级 _active_set，无需在此清除
        if self.skill_execution_guard:
            self.skill_execution_guard.reset()

        self.logger.info(f"🔄 reset_messages for user={self.user_id}, _total_tool_calls=0")

    def _set_terminal_state(
        self,
        summary: str = "",
        *,
        status: str = "success",
        error_type: str = "",
    ) -> None:
        self.terminal_state = {
            "status": str(status or "success").strip() or "success",
            "error_type": str(error_type or "").strip(),
            "summary": str(summary or ""),
        }

    def has_terminal_error(self) -> bool:
        status = str((self.terminal_state or {}).get("status") or "").strip().lower()
        return status in {"error", "failed", "interrupted", "insufficient_evidence"}

    async def _finalize(
        self,
        final_response: str,
        *,
        tool_calls_log: List[Dict],
        tool_results_log: List[Dict],
        finish_reason: str = "",
        append_message: bool = True,
        passthrough_response: bool = False,
    ) -> str:
        if passthrough_response:
            response = strip_execution_fact_blocks(final_response)
        else:
            payload = {
                "response": final_response,
                "tool_calls": tool_calls_log,
                "tool_results": tool_results_log,
                "finish_reason": finish_reason,
                "terminal_state": self.terminal_state,
            }
            await self._run_hooks("before_finalize", payload)
            response = strip_execution_fact_blocks(payload.get("response", final_response))
            response = strip_execution_fact_blocks(response)
            if bool(getattr(config, "CARD_CONTENT_RECOVERY_ENABLED", False)) and self.card_collector is not None:
                envelope = self._parse_tool_result_json(response) or {}
                if ("payload" in envelope or "list" in envelope) and any(
                    isinstance(card_type, str) and card_type.strip() in self.card_collector.definitions
                    for card_type in (envelope.get("card_type"), envelope.get("type"))
                ):
                    # Card envelopes must be delivered via emit_card.
                    if self.get_committable_card():
                        response = ""
                    else:
                        response = "本次未能生成卡片，请检查查询条件后重试。"
                        self._set_terminal_state(response, status="error", error_type="card_generation_failed")
        if not self.terminal_state:
            if finish_reason in {
                "stream_error",
                "stream_no_complete",
                "stream_interrupted_after_content",
                "iteration_limit",
                "tool_call_limit",
                "repeated_tool_args",
            }:
                self._set_terminal_state(response, status="interrupted", error_type=finish_reason)
            elif finish_reason in {
                "emit_card_retry_exhausted",
                "business_result_card_recovery_failed",
                "consecutive_tool_failures",
            }:
                self._set_terminal_state(response, status="error", error_type=finish_reason)
            else:
                self._set_terminal_state(response, status="success")
        if append_message:
            self.messages.append({"role": "assistant", "content": response})
        self.steps.append(AgentStep(
            step_id=len(self.steps) + 1,
            phase="finalize",
            elapsed_ms=0,
            finish_reason=finish_reason,
        ))
        return response

    def task_notebook_snapshot(self) -> Dict:
        return {
            "steps": [asdict(step) for step in self.steps[-20:]],
            "tool_call_count": self._total_tool_calls,
            "terminal_state": dict(self.terminal_state),
        }

    _POST_TOOL_KEEP_THINKING_TOOLS = frozenset({
        "switch_skill",
        "skill_view",
        "skills_list",
        "update_plan",
    })

    def _resolve_round_thinking_override(
        self,
        *,
        last_batch_results: List[Dict],
        pending_emit_card_retry: bool,
    ) -> Optional[bool]:
        """当启用 LLM_POST_TOOL_DISABLE_THINKING 且上一批业务工具已成功返回时，收尾轮关闭思考。"""
        if not getattr(config, "LLM_POST_TOOL_DISABLE_THINKING", False):
            return None
        if pending_emit_card_retry or not last_batch_results:
            return None
        has_business_success = False
        for result in last_batch_results:
            if not isinstance(result, dict):
                continue
            if self._tool_result_failure_reason(result):
                return None
            name = str(result.get("name") or "").strip()
            if name and name not in self._POST_TOOL_KEEP_THINKING_TOOLS:
                has_business_success = True
        return False if has_business_success else None

    async def chat_stream_events(
        self,
        user_message: Union[str, List[Dict]],
        mode: str = "auto",
        force_no_tools: bool = False,
        emit_status: bool = False,
        *,
        _stream_llm: bool = True,
        _append_user_message: bool = True,
        _system_prompt: str = None,
        _temperature: float = None,
        _iteration_limit: int = None,
    ):
        """统一事件流主循环（同时支撑 SSE 流式与非流式聚合）。

        Yields:
            content/tool_start/tool_end/tool_progress/done/error 风格的内部事件字典。
        """
        self._reset_side_effect_execution_state()
        self._content_card_recovery_count = 0
        self._business_result_card_recovery_count = 0
        progress_queue: asyncio.Queue = asyncio.Queue()

        if _stream_llm:
            async def _on_tool_start(tool_name: str, arguments: str, tool_call_id: str = ""):
                if tool_name != "skill_exec_command":
                    return
                await progress_queue.put({
                    "type": "tool_start",
                    "tool_call_id": tool_call_id or "",
                    "name": tool_name,
                    "input": arguments,
                })

            async def _on_tool_progress(tool_name: str, chunk: str):
                await progress_queue.put({"type": "tool_progress", "name": tool_name, "chunk": chunk})

            async def _on_tool_approval_required(pending):
                await progress_queue.put({"type": "tool_approval_required", **pending.to_dict()})

            async def _on_tool_approval_resolved(pending, decision):
                await progress_queue.put({
                    "type": "tool_approval_resolved",
                    **pending.to_dict(),
                    "decision": getattr(decision, "value", str(decision)),
                })

            self.on_tool_start = _on_tool_start
            self.on_tool_progress = _on_tool_progress
            self.on_tool_approval_required = _on_tool_approval_required
            self.on_tool_approval_resolved = _on_tool_approval_resolved
            self._plan_progress_queue = progress_queue if emit_status else None
        else:
            self._plan_progress_queue = None

        self._reset_intermediate_steps()

        if _append_user_message and not self._has_current_user_message(user_message):
            self.messages.append({"role": "user", "content": user_message})

        tools = [] if force_no_tools else self._get_all_tools()
        if _stream_llm and not tools:
            mode_used = "direct" if force_no_tools else "unified"
            async for event in self._chat_no_tools_stream_events(mode_used=mode_used, emit_status=emit_status):
                yield event
            return

        tool_calls_log = []
        tool_results_log = []
        usage_info = None
        raw_usage_info = None
        usage_source = "none"
        thinking = ""
        response_parts = []

        configured_limit = _iteration_limit if _iteration_limit is not None else self.max_iterations
        no_progress_budget = max(0, int(configured_limit))
        loop_limit = max(1, self.max_tool_calls + no_progress_budget + 1)
        repeated_calls: Dict[str, int] = {}
        consecutive_failures: Dict[str, int] = {}
        no_progress_rounds = 0
        blank_response_retry_used = False
        emit_card_retry_used = 0
        pending_emit_card_retry = False
        emit_card_retry_requires_tool = True
        last_emit_card_failure = None
        last_batch_results: List[Dict] = []

        async def _build_terminal_events(
            final_response: str,
            *,
            finish_reason: str,
            passthrough_response: bool = False,
            has_streamed_content: Optional[bool] = None,
            emitted_content_this_round: bool = False,
            emit_if_changed: bool = False,
            streamed_response: str = "",
            record_content_parts: bool = False,
            recoverable_error: str = "",
            after_finalize=None,
            set_final_timing=None,
        ) -> List[Dict]:
            finalized = await self._finalize(
                final_response,
                tool_calls_log=tool_calls_log,
                tool_results_log=tool_results_log,
                finish_reason=finish_reason,
                passthrough_response=passthrough_response,
            )
            self._plan_progress_queue = None
            if callable(after_finalize):
                after_finalize()
            if set_final_timing is not None:
                self.final_timing = set_final_timing
            events: List[Dict] = []
            if _stream_llm:
                streamed_flag = bool(response_parts) if has_streamed_content is None else has_streamed_content
                for ev in self._final_content_events(
                    finalized,
                    has_streamed_content=streamed_flag,
                    emit_status=emit_status,
                    emitted_content_this_round=emitted_content_this_round,
                    emit_if_changed=emit_if_changed,
                    streamed_response=streamed_response,
                ):
                    if record_content_parts and ev.get("type") == "content":
                        response_parts.append(ev.get("chunk", ""))
                    events.append(ev)
            done = {
                "type": "done",
                "response": finalized,
                "tool_calls": tool_calls_log,
                "tool_results": tool_results_log,
                "mode_used": "unified",
                **self._usage_done_fields(usage_info, usage_source),
                "thinking": thinking,
                "timing": self.final_timing,
            }
            if not _stream_llm:
                done["raw_usage_info"] = raw_usage_info
            if recoverable_error:
                done["recoverable_error"] = recoverable_error
            events.append(done)
            return events

        def _make_tool_end_event(result: Dict, tool_call_id: str) -> Dict:
            ev = {
                "type": "tool_end",
                "tool_call_id": tool_call_id,
                "name": result.get("name"),
                "output": result.get("output"),
            }
            for key in (
                "truncated", "size_chars", "size_bytes", "mime_type",
                "artifact_path", "artifact", "artifact_error", "timing",
            ):
                if key in result:
                    ev[key] = result[key]
            return ev

        for _ in range(loop_limit):
            no_progress_rounds += 1
            if no_progress_rounds > no_progress_budget:
                break
            tools = [] if force_no_tools else self._get_all_tools()
            defer_round_content = self._has_current_active_skill()
            round_content_parts = []
            round_thinking_parts = []
            pending_stream_prefix_parts: List[str] = []
            streamed_nonblank_content = False
            if _stream_llm and emit_status and tool_calls_log:
                yield self._status_event("llm", "正在根据工具结果整理回复")

            if self._total_tool_calls >= self.max_tool_calls:
                self.logger.warning(f"⚠️ UNIFIED达到上限 user={self.user_id} calls={self._total_tool_calls}/{self.max_tool_calls}")
                for ev in await _build_terminal_events(
                    "已达到最大工具调用次数，请重新描述您的需求。",
                    finish_reason="tool_call_limit",
                ):
                    yield ev
                return

            complete_event = None
            filter_state = {"pending": "", "in_block": False}
            emitted_content_this_round = False
            stream_error = None
            reasoning_message = None
            tool_call_objects_from_reasoning = None

            if _stream_llm:
                def _handle_clean_content_chunk(clean_chunk: str) -> List[Dict]:
                    nonlocal emitted_content_this_round, streamed_nonblank_content
                    if not clean_chunk:
                        return []
                    if not streamed_nonblank_content and self._is_effectively_blank_response(clean_chunk):
                        pending_stream_prefix_parts.append(clean_chunk)
                        return []
                    events = []
                    if emit_status and not emitted_content_this_round and not defer_round_content:
                        events.append(self._status_event("answer", "正在输出回复"))
                    for prefix in pending_stream_prefix_parts:
                        round_content_parts.append(prefix)
                        if not defer_round_content:
                            events.append({"type": "content", "chunk": prefix})
                    pending_stream_prefix_parts.clear()
                    round_content_parts.append(clean_chunk)
                    streamed_nonblank_content = True
                    if not defer_round_content:
                        emitted_content_this_round = True
                        events.append({"type": "content", "chunk": clean_chunk})
                    return events

                try:
                    prepare_context_started_at = time.monotonic()
                    effective_system_prompt = (
                        (self.system_prompt or "")
                        + (f"\n\n{self._active_skill_constraint}" if self._active_skill_constraint else "")
                    )
                    await self._compress_messages_if_needed(effective_system_prompt)
                    prepared_messages, prepared_system_prompt = self._prepare_llm_context(effective_system_prompt)
                    prepare_context_ms = int((time.monotonic() - prepare_context_started_at) * 1000)
                    round_thinking_override = self._resolve_round_thinking_override(
                        last_batch_results=last_batch_results,
                        pending_emit_card_retry=pending_emit_card_retry,
                    )
                    stream_llm_kwargs = {
                        "messages": prepared_messages,
                        "tools": tools,
                        "system_prompt": prepared_system_prompt,
                        "temperature": _temperature,
                    }
                    if round_thinking_override is not None:
                        stream_llm_kwargs["enable_thinking_override"] = round_thinking_override
                    async for event in self.llm.chat_with_tools_stream(**stream_llm_kwargs):
                        if event.get("type") == "thinking":
                            chunk = event.get("chunk", "")
                            if chunk:
                                thinking += chunk
                                round_thinking_parts.append(chunk)
                                yield {"type": "thinking", "chunk": chunk}
                        elif event.get("type") == "content":
                            for clean_chunk in self._filter_stream_tool_call_text(event.get("chunk", ""), filter_state):
                                for output_event in _handle_clean_content_chunk(clean_chunk):
                                    yield output_event
                        elif event.get("type") == "retry":
                            if emit_status:
                                yield self._status_event("llm_retry", "模型流式响应中断，正在重试")
                        elif event.get("type") == "complete":
                            event["timing"] = _merge_timing_breakdown(
                                event.get("timing"),
                                {"prepare_context_ms": prepare_context_ms},
                            )
                            complete_event = event
                except Exception as exc:
                    stream_error = exc
                    tag = "LLM_STREAM_INTERRUPTED_AFTER_CONTENT" if emitted_content_this_round else "LLM_STREAM_ROUND_ERROR"
                    suffix = "" if emitted_content_this_round else " retry_budget_exhausted"
                    self.logger.opt(exception=exc).error(
                        f"{self._log_prefix()}🤖 {tag} user={self.user_id} error={type(exc).__name__}: {exc}{suffix}"
                    )

                if stream_error is None:
                    for clean_chunk in self._flush_stream_tool_call_filter(filter_state):
                        for output_event in _handle_clean_content_chunk(clean_chunk):
                            yield output_event

                if stream_error is not None or complete_event is None:
                    streamed_response = "".join(round_content_parts)
                    final_response = streamed_response or "".join(response_parts) or config.LLM_BUSY_MESSAGE
                    response_parts.extend(round_content_parts)
                    for ev in await _build_terminal_events(
                        final_response,
                        finish_reason="stream_error" if stream_error is not None else "stream_no_complete",
                        has_streamed_content=emitted_content_this_round,
                        emitted_content_this_round=emitted_content_this_round,
                        emit_if_changed=True,
                        streamed_response=(streamed_response if emitted_content_this_round else ""),
                        recoverable_error=(f"{type(stream_error).__name__}: {stream_error}" if stream_error is not None else ""),
                    ):
                        yield ev
                    return

                usage_info, usage_source = self._accumulate_stream_usage(
                    usage_info, usage_source, prepared_messages, prepared_system_prompt, complete_event,
                )
                round_thinking = complete_event.get("thinking") or "".join(round_thinking_parts)
                thinking = complete_event.get("thinking") or thinking
                tool_call_dicts = complete_event.get("tool_calls") or []
                text_tool_calls = [] if tool_call_dicts else self._extract_text_tool_calls(complete_event.get("content") or "")
            else:
                round_thinking_override = self._resolve_round_thinking_override(
                    last_batch_results=last_batch_results,
                    pending_emit_card_retry=pending_emit_card_retry,
                )
                reasoning_kwargs = {
                    "tools": tools,
                    "system_prompt": _system_prompt if _system_prompt is not None else self.system_prompt,
                    "temperature": _temperature,
                }
                if round_thinking_override is not None:
                    reasoning_kwargs["enable_thinking_override"] = round_thinking_override
                reasoning = await self._reasoning(**reasoning_kwargs)
                raw_usage_info = reasoning.usage_info
                usage_info = reasoning.usage_info
                round_thinking = getattr(reasoning, "thinking", "") or ""
                thinking = round_thinking or thinking
                complete_event = {
                    "content": getattr(reasoning, "content", "") or "",
                    "timing": getattr(reasoning, "timing", {}) or {},
                }
                reasoning_message = reasoning.message
                tool_call_dicts = []
                text_tool_calls = []
                tool_call_objects_from_reasoning = list(reasoning.tool_calls or [])

            has_tool_calls = bool(tool_call_objects_from_reasoning if not _stream_llm else (tool_call_dicts or text_tool_calls))

            if not has_tool_calls:
                round_response = "".join(round_content_parts)
                final_response = self._strip_text_tool_call_blocks(
                    complete_event.get("content") or round_response or "".join(response_parts)
                )
                if pending_emit_card_retry:
                    if not emit_card_retry_requires_tool:
                        pending_emit_card_retry = False
                        last_emit_card_failure = None
                    else:
                        max_emit_card_retries = self._emit_card_retry_max_retries()
                        if emit_card_retry_used < max_emit_card_retries:
                            emit_card_retry_used += 1
                            self._append_emit_card_retry(
                                last_emit_card_failure or {
                                    "name": "emit_card",
                                    "output": json.dumps({
                                        "error_type": "invalid_arguments",
                                        "retryable": True,
                                        "message": "emit_card 未生成新的工具调用",
                                    }, ensure_ascii=False),
                                },
                                emit_card_retry_used,
                                attempted_response=final_response,
                                require_tool_call=True,
                            )
                            if _stream_llm and emit_status:
                                yield self._status_event("llm_retry", "卡片参数错误，正在重新调用 emit_card")
                            continue
                        final_response = self._emit_card_retry_exhausted_response(
                            last_emit_card_failure or {
                                "name": "emit_card",
                                "output": json.dumps({
                                    "error_type": "invalid_arguments",
                                    "message": "emit_card 未生成新的工具调用",
                                }, ensure_ascii=False),
                            }
                        )
                        for ev in await _build_terminal_events(final_response, finish_reason="emit_card_retry_exhausted"):
                            yield ev
                        return
                if self._is_effectively_blank_response(final_response):
                    if not blank_response_retry_used:
                        blank_response_retry_used = True
                        if _stream_llm:
                            if emit_status:
                                yield self._status_event("llm_retry", "模型返回空白内容，正在重试")
                            self._record_intermediate_step(
                                thinking=round_thinking,
                                content=final_response,
                                tool_calls=[],
                                timing=complete_event.get("timing") or {},
                            )
                        self._append_blank_response_retry(bool(tool_calls_log))
                        continue
                    business_card_recovery = await self._recover_business_result_card(
                        response_text=final_response,
                        tool_calls_log=tool_calls_log,
                        tool_results_log=tool_results_log,
                    )
                    if business_card_recovery is True:
                        self._record_intermediate_step(
                            thinking=round_thinking,
                            content=final_response,
                            tool_calls=[],
                            timing=complete_event.get("timing") or {},
                        )
                        for ev in await _build_terminal_events(
                            "",
                            finish_reason="business_result_card_recovery",
                            has_streamed_content=emitted_content_this_round,
                            emitted_content_this_round=emitted_content_this_round,
                            emit_if_changed=True,
                            streamed_response=(round_response if emitted_content_this_round else ""),
                            record_content_parts=True,
                        ):
                            yield ev
                        return
                    if business_card_recovery is False:
                        final_response = str(
                            (self.terminal_state or {}).get("summary")
                            or "查询已完成，但未能生成卡片：查询结果不符合当前卡片结构。"
                        )
                        for ev in await _build_terminal_events(
                            final_response,
                            finish_reason="business_result_card_recovery_failed",
                            has_streamed_content=emitted_content_this_round,
                            emitted_content_this_round=emitted_content_this_round,
                            emit_if_changed=True,
                            streamed_response=(round_response if emitted_content_this_round else ""),
                            record_content_parts=True,
                        ):
                            yield ev
                        return
                    final_response = self._blank_response_fallback(bool(tool_calls_log), final_response)
                if await self._recover_content_card(
                    final_response,
                    tool_calls_log=tool_calls_log,
                    tool_results_log=tool_results_log,
                ):
                    self._record_intermediate_step(
                        thinking=round_thinking,
                        content=final_response,
                        tool_calls=[],
                        timing=complete_event.get("timing") or {},
                    )
                    for ev in await _build_terminal_events(
                        "",
                        finish_reason="content_card_recovery",
                        has_streamed_content=emitted_content_this_round,
                        emitted_content_this_round=emitted_content_this_round,
                        emit_if_changed=True,
                        streamed_response=(round_response if emitted_content_this_round else ""),
                        record_content_parts=True,
                    ):
                        yield ev
                    return

                response_parts.extend(round_content_parts)
                for ev in await _build_terminal_events(
                    final_response,
                    finish_reason="content",
                    has_streamed_content=emitted_content_this_round,
                    emitted_content_this_round=emitted_content_this_round,
                    emit_if_changed=True,
                    streamed_response=(round_response if emitted_content_this_round else ""),
                    record_content_parts=True,
                    set_final_timing={"final": complete_event.get("timing") or {}},
                ):
                    yield ev
                return

            tool_call_objects = (
                tool_call_objects_from_reasoning
                if not _stream_llm
                else ([self._dict_tool_call_to_object(tc) for tc in tool_call_dicts] if tool_call_dicts else text_tool_calls)
            )
            tool_call_objects, deferred_skill_switch_count = self._split_for_skill_switch(tool_call_objects)
            has_skill_switch = bool(
                tool_call_objects and tool_call_objects[0].function.name == SWITCH_SKILL_TOOL_NAME
            )
            tool_call_objects, deferred_skill_exec_count = self._split_deferred_skill_exec_calls(tool_call_objects)
            if pending_emit_card_retry and emit_card_retry_requires_tool and not (
                len(tool_call_objects) == 1 and tool_call_objects[0].function.name == "emit_card"
            ):
                max_emit_card_retries = self._emit_card_retry_max_retries()
                if emit_card_retry_used < max_emit_card_retries:
                    emit_card_retry_used += 1
                    self._append_emit_card_retry(
                        last_emit_card_failure or {
                            "name": "emit_card",
                            "output": json.dumps({
                                "error_type": "invalid_arguments",
                                "retryable": True,
                                "message": "必须重新调用 emit_card",
                            }, ensure_ascii=False),
                        },
                        emit_card_retry_used,
                        require_tool_call=emit_card_retry_requires_tool,
                    )
                    if _stream_llm and emit_status:
                        yield self._status_event("llm_retry", "卡片参数错误，正在重新调用 emit_card")
                    continue
                final_response = self._emit_card_retry_exhausted_response(
                    last_emit_card_failure or {
                        "name": "emit_card",
                        "output": json.dumps({
                            "error_type": "invalid_arguments",
                            "message": "必须重新调用 emit_card",
                        }, ensure_ascii=False),
                    }
                )
                for ev in await _build_terminal_events(final_response, finish_reason="emit_card_retry_exhausted"):
                    yield ev
                return
            self._record_intermediate_step(
                thinking=round_thinking,
                content=complete_event.get("content") or "".join(round_content_parts),
                tool_calls=tool_call_objects,
                timing=complete_event.get("timing") or {},
            )
            if (
                not _stream_llm
                and not deferred_skill_exec_count
                and not deferred_skill_switch_count
                and getattr(reasoning_message, "tool_calls", None)
            ):
                message = reasoning_message
            else:
                message = SimpleNamespace(tool_calls=tool_call_objects)

            for tc in tool_call_objects:
                call_key = f"{tc.function.name}:{tc.function.arguments}"
                repeated_calls[call_key] = repeated_calls.get(call_key, 0) + 1
                if repeated_calls[call_key] >= 3:
                    self.logger.warning(f"⚠️ 重复调用检测: {tc.function.name} 已调用相同参数 {repeated_calls[call_key]} 次，强制终止")
                    await self._run_hooks("on_repeated_call", {
                        "tool_name": tc.function.name,
                        "call_key": call_key,
                        "count": repeated_calls[call_key],
                    })
                    for ev in await _build_terminal_events(
                        "多次重复调用同一工具仍未成功，任务已中断。请尝试换一种方式描述需求。",
                        finish_reason="repeated_tool_args",
                    ):
                        yield ev
                    return

            if _stream_llm:
                if emit_status and not has_skill_switch:
                    yield self._status_event("tool", "准备执行工具", tool_count=len(tool_call_objects))
                for tc in tool_call_objects:
                    routed_name, routed_arguments = self._prepare_tool_call_for_execution(
                        tc.function.name, tc.function.arguments,
                    )
                    if routed_name in {"skill_exec_command", SWITCH_SKILL_TOOL_NAME}:
                        continue
                    yield {
                        "type": "tool_start",
                        "tool_call_id": tc.id,
                        "name": routed_name,
                        "input": routed_arguments,
                    }

            ordered_result_call_ids = [tc.id for tc in tool_call_objects]

            before_calls = len(tool_calls_log)
            before_results = len(tool_results_log)
            if not _stream_llm:
                final_response = await self._acting(
                    message=message,
                    tool_calls_log=tool_calls_log,
                    tool_results_log=tool_results_log,
                )
            else:
                acting_task = None
                try:
                    acting_task = asyncio.ensure_future(self._acting(
                        message=message,
                        tool_calls_log=tool_calls_log,
                        tool_results_log=tool_results_log,
                    ))
                    while not acting_task.done():
                        try:
                            yield progress_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            await asyncio.sleep(0.05)
                    while not progress_queue.empty():
                        yield progress_queue.get_nowait()
                    final_response = acting_task.result()
                except (asyncio.CancelledError, GeneratorExit):
                    if acting_task is not None and not acting_task.done():
                        acting_task.cancel()
                    if acting_task is not None:
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await acting_task
                    raise
                except Exception as exc:
                    self.logger.opt(exception=exc).error(
                        f"{self._log_prefix()}🧰 TOOL_BATCH_EXCEPTION user={self.user_id} error={type(exc).__name__}: {exc}"
                    )
                    final_response = None
                    for call_index, tc in enumerate(tool_call_objects, start=1):
                        routed_name, routed_arguments = self._prepare_tool_call_for_execution(
                            tc.function.name, tc.function.arguments,
                        )
                        if not any(
                            call.get("name") == routed_name and call.get("input") == routed_arguments
                            for call in tool_calls_log[before_calls:]
                        ):
                            tool_calls_log.append({
                                "tool_call_id": tc.id,
                                "step_index": int((self.intermediate_steps[-1] or {}).get("index") or 1) if self.intermediate_steps else 1,
                                "call_index": call_index,
                                "name": routed_name,
                                "input": routed_arguments,
                                "timestamp": _event_timestamp(),
                            })
                        self.messages.append({
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": routed_name, "arguments": routed_arguments},
                            }],
                        })
                        error_result = f"[错误] 工具批量执行异常：{type(exc).__name__}: {str(exc)}"
                        self._append_tool_result_to_context(
                            tool_results_log=tool_results_log,
                            tool_name=routed_name,
                            tool_call_id=tc.id,
                            result=error_result,
                        )
                        tool_results_log[-1]["agent_internal_error"] = True
                finally:
                    if acting_task is not None and not acting_task.done():
                        acting_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await acting_task

            new_tool_results = tool_results_log[before_results:]
            last_batch_results = list(new_tool_results)
            self._attach_intermediate_tool_results(new_tool_results)
            made_progress, consecutive_failure = self._observe_tool_batch_results(
                new_tool_results, consecutive_failures,
            )
            emit_card_failure = next(
                (r for r in reversed(new_tool_results) if self._emit_card_argument_failure(r)),
                None,
            )
            if emit_card_failure is not None:
                last_emit_card_failure = emit_card_failure
                emit_card_retry_requires_tool = self._emit_card_failure_requires_tool_retry(emit_card_failure)
                if _stream_llm:
                    for result_index, result in enumerate(new_tool_results):
                        result_tool_call_id = ordered_result_call_ids[result_index] if result_index < len(ordered_result_call_ids) else ""
                        yield _make_tool_end_event(result, result_tool_call_id)
                max_emit_card_retries = self._emit_card_retry_max_retries()
                if emit_card_retry_used < max_emit_card_retries:
                    emit_card_retry_used += 1
                    pending_emit_card_retry = True
                    self._append_emit_card_retry(
                        emit_card_failure, emit_card_retry_used, require_tool_call=emit_card_retry_requires_tool,
                    )
                    if _stream_llm and emit_status:
                        yield self._status_event("llm_retry", "卡片参数错误，正在重新调用 emit_card")
                    continue
                for ev in await _build_terminal_events(
                    self._emit_card_retry_exhausted_response(emit_card_failure),
                    finish_reason="emit_card_retry_exhausted",
                ):
                    yield ev
                return
            if self._successful_emit_card_result(new_tool_results):
                pending_emit_card_retry = False
                emit_card_retry_requires_tool = True
                last_emit_card_failure = None
            if made_progress:
                no_progress_rounds = 0

            if _stream_llm:
                emitted_result_call_ids = set()
                for result_index, result in enumerate(new_tool_results):
                    if str(result.get("name") or "") == SWITCH_SKILL_TOOL_NAME:
                        continue
                    result_tool_call_id = ordered_result_call_ids[result_index] if result_index < len(ordered_result_call_ids) else ""
                    if result_tool_call_id:
                        emitted_result_call_ids.add(result_tool_call_id)
                    yield _make_tool_end_event(result, result_tool_call_id)

            if consecutive_failure is not None:
                _, _, failure = consecutive_failure
                self._set_consecutive_tool_failure_payload(failure)
                for ev in await _build_terminal_events(
                    failure.message,
                    finish_reason="consecutive_tool_failures",
                    after_finalize=lambda: self._set_consecutive_tool_failure_payload(failure),
                ):
                    yield ev
                return

            if has_skill_switch:
                self._append_skill_switch_continuation(deferred_skill_switch_count)
                continue

            if deferred_skill_exec_count:
                self._append_deferred_skill_exec_retry(deferred_skill_exec_count)
                if _stream_llm and emit_status:
                    yield self._status_event("tool", "已先获取前置信息，准备重新组装 Skill 调用")
                continue

            raw_cli_response = self._raw_cli_passthrough_response(tool_results_log, start_index=before_results)
            if raw_cli_response is not None:
                self._active_skill_constraint = ""
                streamed_response = "".join(response_parts)
                for ev in await _build_terminal_events(
                    raw_cli_response,
                    finish_reason="raw_cli_output",
                    passthrough_response=True,
                    has_streamed_content=bool(streamed_response),
                    emit_if_changed=True,
                    streamed_response=streamed_response,
                    record_content_parts=True,
                ):
                    yield ev
                return

            if final_response is not None:
                self._active_skill_constraint = ""
                candidate_source = "emit_card" if self._has_pending_card() else "tool_terminal"
                for ev in await _build_terminal_events(final_response, finish_reason=candidate_source):
                    yield ev
                return

            if _stream_llm and emit_status:
                yield self._status_event("tool", "工具执行完成，正在整理结果")

        self.logger.warning(f"⚠️ UNIFIED循环结束达到上限 user={self.user_id} calls={self._total_tool_calls}/{self.max_tool_calls}")
        await self._run_hooks("on_iteration_limit", {
            "total_calls": self._total_tool_calls,
            "reason": "iteration_limit",
        })
        for ev in await _build_terminal_events(
            "任务执行轮次过多，仍未完成。请尝试将任务拆分为更小的步骤，或者指定更明确的目标。",
            finish_reason="iteration_limit",
        ):
            yield ev

    async def chat(
        self,
        user_message: Union[str, List[Dict]],
        mode: str = "auto"
    ) -> Tuple[str, List[Dict], List[Dict], str, Dict, str]:
        """异步聊天入口

        统一处理 user_message 追加，避免重复追加问题。
        mode 参数仅为兼容旧 API；所有模式均使用统一 tool calling 执行器。

        user_message 可以是纯文本 or OpenAI content parts 数组。

        Returns:
            tuple: (response, tool_calls, tool_results, mode_used, usage_info, thinking)
                   usage_info = {"input_tokens": int, "output_tokens": int, "total_tokens": int} 或 None
        """
        if not self._has_current_user_message(user_message):
            self.messages.append({"role": "user", "content": user_message})

        response, tool_calls, tool_results, usage_info = await self._tool_calling_chat(
            system_prompt=self.system_prompt,
            temperature=None,
            iteration_limit=self.max_iterations
        )

        thinking = self.llm._last_thinking or ""
        return response, tool_calls, tool_results, "unified", usage_info, thinking
