"""AgentLoop 上下文装配、流式文本过滤、空白保底与 Usage 聚合模块。"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, Union

import config
from core.context_budget import (
    apply_context_budget,
    estimate_tokens,
    find_compressible_messages,
    find_latest_real_user_index,
)
from core.context_state import (
    attach_runtime_context_to_user_content,
    compress_messages_to_context_state,
    empty_context_state,
    render_runtime_context,
)
from core.execution_facts import (
    EXECUTION_FACTS_CONTEXT_END,
    EXECUTION_FACTS_CONTEXT_START,
    strip_execution_fact_blocks,
)
from core.loop_constants import (
    AgentStep,
    ReasoningResult,
    _add_usage_info,
    _empty_timing,
    _estimate_stream_usage,
    _event_timestamp,
    _llm_timing,
    _merge_timing_breakdown,
    _merge_usage_source,
    _normalize_usage_info,
    _timing,
)
from core.prompt_utils import strip_system_prompt_tool_list
from core.tool_call_text_parser import parse_text_tool_calls, strip_tool_call_text


class StreamAdapterMixin:
    """负责 LLM 上下文准备、轮内压缩、流式过滤、无工具直出与统计聚合。"""

    _INTERNAL_MESSAGE_PREFIXES = (
        "[系统提示]",
        "[系统纠偏]",
        "[系统完成校验未通过]",
    )

    def _strip_text_tool_call_blocks(self, content: str) -> str:
        """移除模型误写到正文里的工具调用协议块，避免泄露给用户。"""
        if not content:
            return ""
        return strip_tool_call_text(content)

    def _status_event(self, phase: str, message: str, **extra) -> Dict:
        """构造内部流式状态事件。"""
        event = {"type": "status", "phase": phase, "message": message}
        event.update(extra)
        return event

    def _direct_stream_system_prompt(self) -> str:
        """direct/no_tools 流式模式下的系统提示补充。"""
        base_prompt = strip_system_prompt_tool_list(self.system_prompt or "")
        direct_instruction = (
            "\n\n## 本轮直接回答约束\n"
            "本轮工具不可用。直接用自然语言回答用户，不要输出工具调用协议、"
            "JSON 参数、XML 参数或 `[TOOL_CALL]` 文本。"
        )
        return f"{base_prompt}{direct_instruction}"

    def _has_current_user_message(self, user_message: Union[str, List[Dict]]) -> bool:
        """判断当前请求的 user 消息是否已经放入上下文。"""
        if not self.messages:
            return False
        if (
            self.messages[-1].get("role") == "user"
            and self.messages[-1].get("content") == user_message
        ):
            return True
        return (
            len(self.messages) >= 3
            and self.messages[-1].get("role") == "tool"
            and self.messages[-2].get("role") == "assistant"
            and bool(self.messages[-2].get("tool_calls"))
            and self.messages[-3].get("role") == "user"
            and self.messages[-3].get("content") == user_message
        )

    @staticmethod
    def _suffix_matching_tag_prefix(text: str, tag: str) -> int:
        """返回 text 后缀中可能组成 tag 前缀的长度，用于跨 chunk 安全过滤。"""
        lower_text = text.lower()
        lower_tag = tag.lower()
        max_len = min(len(lower_text), len(lower_tag) - 1)
        for length in range(max_len, 0, -1):
            if lower_tag.startswith(lower_text[-length:]):
                return length
        return 0

    def _filter_stream_tagged_block_text(
        self,
        chunk: str,
        state: Dict,
        *,
        start_tag: str,
        end_tag: str,
    ) -> List[str]:
        if not chunk:
            return []

        pending = f"{state.get('pending', '')}{chunk}"
        in_block = bool(state.get("in_block", False))
        output = []

        while pending:
            lower_pending = pending.lower()
            if in_block:
                end_idx = lower_pending.find(end_tag.lower())
                if end_idx == -1:
                    keep = self._suffix_matching_tag_prefix(pending, end_tag)
                    pending = pending[-keep:] if keep else ""
                    break
                pending = pending[end_idx + len(end_tag):]
                in_block = False
                continue

            start_idx = lower_pending.find(start_tag.lower())
            if start_idx == -1:
                keep = self._suffix_matching_tag_prefix(pending, start_tag)
                safe_text = pending[:-keep] if keep else pending
                if safe_text:
                    output.append(safe_text)
                pending = pending[-keep:] if keep else ""
                break

            if start_idx > 0:
                output.append(pending[:start_idx])
            pending = pending[start_idx + len(start_tag):]
            in_block = True

        state["pending"] = pending
        state["in_block"] = in_block
        return output

    @staticmethod
    def _flush_stream_tagged_block_filter(state: Dict, *, start_tag: str) -> List[str]:
        if state.get("in_block"):
            state["pending"] = ""
            return []
        pending = state.get("pending", "")
        state["pending"] = ""
        if not pending:
            return []
        if start_tag.lower().startswith(pending.lower()):
            return []
        return [pending]

    def _filter_stream_tool_call_text(self, chunk: str, state: Dict) -> List[str]:
        """流式过滤工具协议和内部执行事实，避免 direct 模式泄露内部文本。"""
        tool_state = state.setdefault("tool_call", {})
        fact_state = state.setdefault("execution_facts", {})
        tool_chunks = self._filter_stream_tagged_block_text(
            chunk,
            tool_state,
            start_tag="[TOOL_CALL]",
            end_tag="[/TOOL_CALL]",
        )
        output = []
        for tool_chunk in tool_chunks:
            output.extend(self._filter_stream_tagged_block_text(
                tool_chunk,
                fact_state,
                start_tag=EXECUTION_FACTS_CONTEXT_START,
                end_tag=EXECUTION_FACTS_CONTEXT_END,
            ))
        return output

    def _flush_stream_tool_call_filter(self, state: Dict) -> List[str]:
        tool_state = state.setdefault("tool_call", {})
        fact_state = state.setdefault("execution_facts", {})
        output = []
        for tool_chunk in self._flush_stream_tagged_block_filter(
            tool_state,
            start_tag="[TOOL_CALL]",
        ):
            output.extend(self._filter_stream_tagged_block_text(
                tool_chunk,
                fact_state,
                start_tag=EXECUTION_FACTS_CONTEXT_START,
                end_tag=EXECUTION_FACTS_CONTEXT_END,
            ))
        output.extend(self._flush_stream_tagged_block_filter(
            fact_state,
            start_tag=EXECUTION_FACTS_CONTEXT_START,
        ))
        return output

    def _extract_text_tool_calls(self, content: str) -> List:
        """兼容模型把工具调用写成正文的情况。

        正常路径应使用 OpenAI tool_calls 字段；这个解析器只做防御性兜底。
        """
        if not content:
            return []

        parsed_calls = []
        for idx, parsed in enumerate(parse_text_tool_calls(content)):
            parsed_calls.append(SimpleNamespace(
                id=f"text_call_{idx}",
                function=SimpleNamespace(
                    name=parsed.name,
                    arguments=json.dumps(parsed.arguments, ensure_ascii=False)
                )
            ))

        if parsed_calls:
            self.logger.warning(f"⚠️ 模型将工具调用写入正文，已转为结构化工具调用: {[c.function.name for c in parsed_calls]}")
        return parsed_calls

    def _reset_intermediate_steps(self) -> None:
        self.intermediate_steps = []
        self._tool_call_log_refs = {}
        self.final_timing = {}
        self.terminal_state = {}
        self._model_protocol_correction_count = 0

    def _summarize_intermediate_tool_calls(self, tool_calls: List) -> List[Dict]:
        summaries = []
        for tc in tool_calls or []:
            function = getattr(tc, "function", None)
            name = getattr(function, "name", "") if function else ""
            arguments = getattr(function, "arguments", "") if function else ""
            try:
                name, arguments = self._prepare_tool_call_for_execution(name, arguments)
            except Exception:
                pass
            summaries.append({
                "tool_call_id": str(getattr(tc, "id", "") or ""),
                "name": name or "",
                "input": arguments or "",
                "timestamp": _event_timestamp(),
                "timing": _empty_timing(),
            })
        return summaries

    def _record_intermediate_step(
        self,
        *,
        thinking: str = "",
        content: str = "",
        tool_calls: List = None,
        timing: Dict = None,
    ) -> None:
        cleaned_content = self._strip_text_tool_call_blocks(content or "")
        tool_call_summaries = self._summarize_intermediate_tool_calls(tool_calls or [])
        has_timing = bool(timing) and isinstance(timing, dict) and (
            isinstance(timing.get("total"), dict)
            or isinstance(timing.get("breakdown"), dict)
        )
        if not (thinking or cleaned_content or tool_call_summaries or has_timing):
            return
        self.intermediate_steps.append({
            "index": len(self.intermediate_steps) + 1,
            "timestamp": _event_timestamp(),
            "thinking": thinking or "",
            "content": cleaned_content or "",
            "tool_calls": tool_call_summaries,
            "timing": _llm_timing(
                total=timing.get("total") if isinstance(timing, dict) else None,
                thinking=timing.get("thinking") if isinstance(timing, dict) else None,
                content=timing.get("content") if isinstance(timing, dict) else None,
                breakdown=timing.get("breakdown") if isinstance(timing, dict) else None,
            ),
        })

    def _attach_intermediate_tool_results(self, tool_results: List[Dict]) -> None:
        if not tool_results:
            return
        timestamped_results = []
        for result in tool_results:
            if isinstance(result, dict):
                item = dict(result)
                item.setdefault("timestamp", _event_timestamp())
                timestamped_results.append(item)
            else:
                timestamped_results.append({
                    "name": "",
                    "output": str(result),
                    "timestamp": _event_timestamp(),
                })
        for step in reversed(self.intermediate_steps):
            if step.get("tool_calls") and "tool_results" not in step:
                step["tool_results"] = timestamped_results
                for index, result in enumerate(timestamped_results):
                    if index >= len(step.get("tool_calls") or []):
                        break
                    if result.get("timing"):
                        step["tool_calls"][index]["timing"] = dict(result["timing"])
                return

    def _looks_like_user_waiting_response(self, response_text: str) -> bool:
        """判断模型回复是否是在向用户补充缺失参数。"""
        if not response_text:
            return False
        text = response_text.strip()
        explicit_markers = (
            "请提供",
            "请补充",
            "请确认",
            "请选择",
            "请告诉",
            "请告知",
            "需要提供",
            "需要你提供",
            "需要您提供",
            "麻烦提供",
            "缺少必要",
        )
        if any(marker in text for marker in explicit_markers):
            return True

        waiting_patterns = (
            r"(?:还|仍)?需要(?:你|您)?(?:再)?(?:提供|补充|确认|选择|告诉|告知)",
            r"(?:请|麻烦).{0,12}(?:提供|补充|确认|选择|告诉|告知)",
            r"(?:缺少|未提供).{0,24}(?:参数|信息|城市|文件|路径|日期|时间)",
            r"无法继续.{0,24}(?:提供|补充|确认|参数|信息)",
        )
        if any(re.search(pattern, text) for pattern in waiting_patterns):
            return True

        if text.endswith(("?", "？")) and re.search(
            r"(?:提供|补充|确认|选择|告诉|告知|输入|填写|参数|信息)",
            text,
        ):
            return True

        return False

    @staticmethod
    def _is_internal_user_message(msg: Dict) -> bool:
        if msg.get("role") != "user":
            return False
        if msg.get("_internal") is True:
            return True
        content = msg.get("content")
        return isinstance(content, str) and content.startswith(StreamAdapterMixin._INTERNAL_MESSAGE_PREFIXES)

    def _latest_user_text(self) -> str:
        for msg in reversed(self.messages):
            if msg.get("role") != "user":
                continue
            if self._is_internal_user_message(msg):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            parts.append(str(part.get("text") or ""))
                    else:
                        parts.append(str(part))
                return "\n".join(part for part in parts if part)
            return str(content or "")
        return ""

    @staticmethod
    def _is_effectively_blank_response(text: str) -> bool:
        normalized = str(text or "").strip()
        if not normalized:
            return True
        return not normalized.replace("\\n", "").replace("/n", "").strip()

    def _last_tool_name_from_results(self) -> str:
        """从 messages 中提取最近一条工具结果的工具名。"""
        for msg in reversed(self.messages):
            if msg.get("role") == "tool" and msg.get("name"):
                return str(msg["name"])
        return ""

    def _append_blank_response_retry(self, has_tool_results: bool):
        self.logger.warning(
            f"{self._log_prefix()}🤖 BLANK_MODEL_RESPONSE_RETRY "
            f"user={self.user_id} has_tool_results={has_tool_results}"
        )
        if has_tool_results:
            last_tool = self._last_tool_name_from_results()
            if last_tool:
                hint = f"你已执行了 `{last_tool}` 并获得了结果，请基于该结果直接给出回答。"
            else:
                hint = "请基于已有工具结果直接给出回答。"
        else:
            hint = "请基于当前对话上下文和用户请求给出简洁回答；如果信息不足，请明确说明原因。"
        self.messages.append({
            "role": "user",
            "content": (
                f"{self._INTERNAL_MESSAGE_PREFIXES[0]} 上一轮模型只返回了空白内容（例如换行），没有生成有效回答。"
                f"{hint}不要只输出空白。"
            ),
        })

    def _blank_response_fallback(self, has_tool_results: bool, raw_response: str = "") -> str:
        if has_tool_results:
            fallback = "工具已执行完成，但模型未生成有效回复。请稍后重试，或缩短上下文后再试。"
        else:
            fallback = "模型未生成有效回复，请稍后重试，或缩短上下文后再试。"
        raw_preview = repr(str(raw_response or ""))[:200]
        self.logger.warning(
            f"{self._log_prefix()}🤖 BLANK_MODEL_RESPONSE_FALLBACK "
            f"user={self.user_id} has_tool_results={has_tool_results} "
            f"total_tool_calls={self._total_tool_calls} raw_response_preview={raw_preview} "
            f"fallback_preview={fallback[:200]}"
        )
        return fallback

    def _final_content_events(
        self,
        final_response: str,
        *,
        has_streamed_content: bool,
        emit_status: bool = False,
        emitted_content_this_round: bool = False,
        emit_if_changed: bool = False,
        streamed_response: str = "",
    ) -> List[Dict]:
        """For terminal fallback text, emit a content event before done if nothing was streamed."""
        text = str(final_response or "")
        if has_streamed_content and emit_if_changed and text and text != str(streamed_response or ""):
            streamed_text = str(streamed_response or "")
            if streamed_text and text.startswith(streamed_text):
                suffix = text[len(streamed_text):]
                if not suffix:
                    return []
                events = []
                if emit_status and not emitted_content_this_round:
                    events.append(self._status_event("answer", "正在输出回复"))
                events.append({"type": "content", "chunk": suffix})
                return events
            events = []
            if emit_status and not emitted_content_this_round:
                events.append(self._status_event("answer", "正在输出回复"))
            events.append({"type": "content", "chunk": f"\n\n{text}" if streamed_response else text})
            return events
        if has_streamed_content or not text:
            return []

        events = []
        if emit_status and not emitted_content_this_round:
            events.append(self._status_event("answer", "正在输出回复"))
        events.append({"type": "content", "chunk": text})
        return events

    def _available_llm_tool_names(self) -> set:
        names = set()
        for tool in self._get_all_tools():
            function = tool.get("function") if isinstance(tool, dict) else None
            name = function.get("name") if isinstance(function, dict) else ""
            if name:
                names.add(str(name))
        return names

    def _drop_unavailable_tool_call_blocks(self, messages: List[Dict]) -> List[Dict]:
        """Remove assistant/tool protocol blocks whose tool is not available this turn."""
        available_tools = self._available_llm_tool_names()
        if not available_tools:
            return messages

        filtered = []
        dropped_tool_call_ids = set()
        dropped_tool_names = set()

        for msg in messages or []:
            if not isinstance(msg, dict):
                filtered.append(msg)
                continue

            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                kept_tool_calls = []
                for tool_call in msg.get("tool_calls") or []:
                    function = tool_call.get("function") if isinstance(tool_call, dict) else None
                    tool_name = str(function.get("name") or "") if isinstance(function, dict) else ""
                    if tool_name in available_tools:
                        kept_tool_calls.append(tool_call)
                    else:
                        call_id = str(tool_call.get("id") or "") if isinstance(tool_call, dict) else ""
                        if call_id:
                            dropped_tool_call_ids.add(call_id)
                        if tool_name:
                            dropped_tool_names.add(tool_name)

                if kept_tool_calls:
                    cloned = dict(msg)
                    cloned["tool_calls"] = kept_tool_calls
                    filtered.append(cloned)
                elif msg.get("content"):
                    cloned = dict(msg)
                    cloned.pop("tool_calls", None)
                    filtered.append(cloned)
                continue

            if msg.get("role") == "tool" and str(msg.get("tool_call_id") or "") in dropped_tool_call_ids:
                continue

            filtered.append(msg)

        if dropped_tool_names:
            self.logger.warning(
                f"{self._log_prefix()}🧰 DROPPED_UNAVAILABLE_TOOL_CALLS "
                f"user={self.user_id} tools={sorted(dropped_tool_names)}"
            )
        return filtered

    def _prepare_llm_context(self, system_prompt: str) -> Tuple[List[Dict], str]:
        """构造发给 LLM 的消息与纯静态 system_prompt。

        所有每轮动态上下文（时间、结构化 context_state、遗留 role="system" 历史片段）
        统一通过末尾 <runtime_context> 挂载到本轮最新 user 消息前，保证 system_prompt
        和历史对话前缀跨轮字节级不变以最大化 Prefix/KV Cache 命中率。
        """
        sanitized_messages = self._drop_unavailable_tool_call_blocks(self.messages)
        extra_runtime_sections = []
        messages_without_system = []
        for message in sanitized_messages:
            if message.get("role") != "system":
                messages_without_system.append(dict(message))
                continue
            content = message.get("content")
            if isinstance(content, str):
                rendered_content = content.strip()
            elif content is None:
                rendered_content = ""
            else:
                rendered_content = json.dumps(content, ensure_ascii=False, default=str)
            if rendered_content:
                extra_runtime_sections.append(rendered_content)

        runtime_block = str(getattr(self, "runtime_context", "") or "").strip()
        if extra_runtime_sections:
            if runtime_block:
                runtime_block = runtime_block + "\n\n" + "\n\n".join(extra_runtime_sections)
            else:
                runtime_block = render_runtime_context(
                    self.context_state,
                    extra_sections=extra_runtime_sections,
                    include_time=False,
                )

        if runtime_block and messages_without_system:
            target_idx = find_latest_real_user_index(messages_without_system)
            if target_idx is not None:
                messages_without_system[target_idx]["content"] = attach_runtime_context_to_user_content(
                    messages_without_system[target_idx].get("content"),
                    runtime_block,
                )

        static_system_prompt = system_prompt or ""
        messages, prepared_system_prompt, metadata = apply_context_budget(
            messages=messages_without_system,
            system_prompt=static_system_prompt,
        )
        if metadata.get("applied"):
            self.logger.info(
                f"{self._log_prefix()}🧠 CONTEXT_BUDGET_APPLIED "
                f"user={self.user_id} original={metadata.get('original_chars')} "
                f"final={metadata.get('final_chars')} original_tokens={metadata.get('original_tokens')} "
                f"final_tokens={metadata.get('final_tokens')} dropped={metadata.get('messages_dropped')} "
                f"truncated={metadata.get('messages_truncated')} "
                f"observations_masked={metadata.get('observations_masked', 0)} "
                f"system_truncated={metadata.get('system_truncated')}"
            )
        return messages, prepared_system_prompt

    async def _compress_messages_if_needed(self, system_prompt: str) -> None:
        """轮内超预算压缩：使用统一结构化压缩器合入 self.context_state 并直接移除滑出块，
        不再向 self.messages 插入破坏 user/assistant 交替结构的假 assistant 摘要消息。
        """
        to_compress = find_compressible_messages(self.messages, system_prompt or "")
        if not to_compress:
            return

        try:
            updated_state = await compress_messages_to_context_state(
                to_compress,
                self.context_state,
                self.llm,
            )
            first = to_compress[0]
            block_len = len(to_compress)
            for i, msg in enumerate(self.messages):
                if msg is first:
                    del self.messages[i:i + block_len]
                    self.context_state = updated_state
                    self.runtime_context = render_runtime_context(
                        self.context_state,
                        request_meta=getattr(self, "_runtime_context_request_meta", None) or None,
                        frontend_events=getattr(self, "_runtime_context_frontend_events", None) or None,
                        extra_sections=getattr(self, "_runtime_context_extra_sections", None) or None,
                    )
                    self.logger.info(
                        f"{self._log_prefix()}🧠 MEMORY_COMPRESSED "
                        f"user={self.user_id} dropped={block_len} "
                        f"entities={len(updated_state.get('entities') or {})} "
                        f"summary_len={len(updated_state.get('summary') or '')}"
                    )
                    break
        except Exception as exc:
            self.logger.warning(
                f"{self._log_prefix()}⚠️ MEMORY_COMPRESS_FAILED "
                f"user={self.user_id} error={type(exc).__name__}: {exc}"
            )

    async def _reasoning(
        self,
        *,
        tools: List[Dict],
        system_prompt: str,
        temperature: float,
        enable_thinking_override: Optional[bool] = None,
    ) -> ReasoningResult:
        started_at = time.monotonic()
        started_at_iso = _event_timestamp()
        prepare_started_at = time.monotonic()
        await self._compress_messages_if_needed(system_prompt)
        prepared_messages, prepared_system_prompt = self._prepare_llm_context(system_prompt)
        prepare_context_ms = int((time.monotonic() - prepare_started_at) * 1000)
        payload = {
            "messages": prepared_messages,
            "tools": tools,
            "system_prompt": prepared_system_prompt,
            "temperature": temperature,
        }
        before_hooks_started_at = time.monotonic()
        await self._run_hooks("before_reasoning", payload)
        before_reasoning_hooks_ms = int((time.monotonic() - before_hooks_started_at) * 1000)
        llm_request_started_at = time.monotonic()
        llm_kwargs = {
            "messages": payload["messages"],
            "tools": payload["tools"],
            "system_prompt": payload["system_prompt"],
            "temperature": payload["temperature"],
        }
        if enable_thinking_override is not None:
            llm_kwargs["enable_thinking_override"] = enable_thinking_override
        message, response, usage, thinking = await self.llm.chat_with_tools(**llm_kwargs)
        llm_request_ms = int((time.monotonic() - llm_request_started_at) * 1000)
        text_tool_calls = []
        if not getattr(message, "tool_calls", None):
            text_tool_calls = self._extract_text_tool_calls(getattr(message, "content", "") or "")
        result = ReasoningResult(
            message=message,
            usage_info=usage,
            thinking=thinking or "",
            text_tool_calls=text_tool_calls,
            content=getattr(message, "content", "") or "",
        )
        elapsed_before_after_hooks_ms = int((time.monotonic() - started_at) * 1000)
        result.timing = _llm_timing(
            total=_timing(started_at_iso, _event_timestamp(), elapsed_before_after_hooks_ms),
            breakdown={
                "prepare_context_ms": prepare_context_ms,
                "before_reasoning_hooks_ms": before_reasoning_hooks_ms,
                "llm_request_ms": llm_request_ms,
                "after_reasoning_hooks_ms": 0,
            },
        )
        await self._run_hooks("after_reasoning", {
            "result": result,
            "elapsed_ms": elapsed_before_after_hooks_ms,
        })
        after_reasoning_hooks_ms = max(0, int((time.monotonic() - started_at) * 1000) - elapsed_before_after_hooks_ms)
        ended_at_iso = _event_timestamp()
        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        result.timing = _llm_timing(
            total=_timing(started_at_iso, ended_at_iso, elapsed_ms),
            breakdown={
                "prepare_context_ms": prepare_context_ms,
                "before_reasoning_hooks_ms": before_reasoning_hooks_ms,
                "llm_request_ms": llm_request_ms,
                "after_reasoning_hooks_ms": after_reasoning_hooks_ms,
            },
        )
        self.steps.append(AgentStep(
            step_id=len(self.steps) + 1,
            phase="reasoning",
            tool_calls=[
                {
                    "name": getattr(tc.function, "name", ""),
                    "input": getattr(tc.function, "arguments", ""),
                }
                for tc in result.tool_calls
            ],
            elapsed_ms=elapsed_ms,
            finish_reason="tool_calls" if result.tool_calls else "content",
        ))
        return result

    async def _tool_calling_chat(
        self,
        system_prompt: str = None,
        temperature: float = None,
        iteration_limit: int = None,
    ) -> Tuple[str, List[Dict], List[Dict], Dict]:
        """异步 Tool Calling 模式（复用统一事件流核心，非流式聚合结果）。"""
        done_event = None
        async for event in self.chat_stream_events(
            "",
            mode="unified",
            force_no_tools=False,
            emit_status=False,
            _stream_llm=False,
            _append_user_message=False,
            _system_prompt=system_prompt,
            _temperature=temperature,
            _iteration_limit=iteration_limit,
        ):
            if event.get("type") == "done":
                done_event = event
        if not done_event:
            return "", [], [], None
        return (
            done_event.get("response", ""),
            done_event.get("tool_calls", []),
            done_event.get("tool_results", []),
            done_event.get("raw_usage_info"),
        )

    def _dict_tool_call_to_object(self, tool_call: Dict):
        function = tool_call.get("function", {})
        return self._normalize_tool_call_object(SimpleNamespace(
            id=tool_call.get("id", ""),
            function=SimpleNamespace(
                name=function.get("name", ""),
                arguments=function.get("arguments", "")
            )
        ))

    def _usage_done_fields(self, usage_info: Optional[Dict], usage_source: str) -> Dict:
        normalized = _normalize_usage_info(usage_info)
        source = usage_source if normalized else "none"
        return {
            "usage_info": normalized,
            "usage_source": source,
            "usage_estimated": source in {"estimated", "mixed"},
        }

    def _accumulate_stream_usage(
        self,
        current_usage: Optional[Dict],
        current_source: str,
        prepared_messages: List[Dict],
        prepared_system_prompt: str,
        complete_event: Optional[Dict],
    ) -> Tuple[Optional[Dict], str]:
        if not isinstance(complete_event, dict):
            return current_usage, current_source

        provider_usage = _normalize_usage_info(complete_event.get("usage_info"))
        if provider_usage:
            return (
                _add_usage_info(current_usage, provider_usage),
                _merge_usage_source(current_source, "provider"),
            )

        estimated_usage = _estimate_stream_usage(
            prepared_messages,
            prepared_system_prompt,
            complete_event,
        )
        if estimated_usage:
            return (
                _add_usage_info(current_usage, estimated_usage),
                _merge_usage_source(current_source, "estimated"),
            )

        return current_usage, current_source

    async def _chat_no_tools_stream_events(self, mode_used: str = "direct", emit_status: bool = False):
        """无工具流式输出：内容 chunk 到达后立即转发。"""
        usage_info, usage_source, thinking = None, "none", ""
        blank_response_retry_used, stream_attempt = False, 0

        if emit_status:
            yield self._status_event("llm", "正在生成回复", mode_used=mode_used)

        async def _direct_terminal(
            text: str,
            *,
            finish_reason: str,
            has_streamed: bool,
            streamed_text: str = "",
            recoverable_error: str = "",
        ) -> List[Dict]:
            finalized = await self._finalize(text, tool_calls_log=[], tool_results_log=[], finish_reason=finish_reason)
            events = list(self._final_content_events(
                finalized,
                has_streamed_content=has_streamed,
                emit_if_changed=has_streamed,
                streamed_response=streamed_text,
            ))
            done = {
                "type": "done", "response": finalized, "tool_calls": [], "tool_results": [],
                "mode_used": mode_used, **self._usage_done_fields(usage_info, usage_source),
                "thinking": thinking, "timing": self.final_timing,
            }
            if recoverable_error:
                done["recoverable_error"] = recoverable_error
            events.append(done)
            return events

        while True:
            stream_attempt += 1
            response_parts, complete_event = [], None
            filter_state = {"pending": "", "in_block": False}
            pending_prefix: List[str] = []
            streamed_nonblank, stream_error = False, None

            def _handle_chunk(clean_chunk: str) -> List[Dict]:
                nonlocal streamed_nonblank
                if not clean_chunk:
                    return []
                if not streamed_nonblank and self._is_effectively_blank_response(clean_chunk):
                    pending_prefix.append(clean_chunk)
                    return []
                events = [{"type": "content", "chunk": p} for p in pending_prefix]
                response_parts.extend(pending_prefix)
                pending_prefix.clear()
                response_parts.append(clean_chunk)
                streamed_nonblank = True
                events.append({"type": "content", "chunk": clean_chunk})
                return events

            try:
                started = time.monotonic()
                direct_sys_prompt = self._direct_stream_system_prompt()
                await self._compress_messages_if_needed(direct_sys_prompt)
                prepared_messages, prepared_system_prompt = self._prepare_llm_context(direct_sys_prompt)
                prep_ms = int((time.monotonic() - started) * 1000)
                async for event in self.llm.chat_with_tools_stream(
                    messages=prepared_messages, tools=[], system_prompt=prepared_system_prompt, temperature=None,
                ):
                    etype = event.get("type")
                    if etype == "thinking" and event.get("chunk"):
                        thinking += event["chunk"]
                        yield {"type": "thinking", "chunk": event["chunk"]}
                    elif etype == "content":
                        for clean in self._filter_stream_tool_call_text(event.get("chunk", ""), filter_state):
                            for out in _handle_chunk(clean):
                                yield out
                    elif etype == "retry" and emit_status:
                        yield self._status_event("llm_retry", "模型流式响应中断，正在重试")
                    elif etype == "complete":
                        event["timing"] = _merge_timing_breakdown(event.get("timing"), {"prepare_context_ms": prep_ms})
                        complete_event = event
            except Exception as exc:
                stream_error = exc
                self.logger.opt(exception=exc).warning(
                    f"{self._log_prefix()}🤖 LLM_DIRECT_STREAM_ERROR user={self.user_id} attempt={stream_attempt} error={type(exc).__name__}: {exc}"
                )

            if stream_error is not None:
                streamed = "".join(response_parts)
                for ev in await _direct_terminal(
                    streamed or config.LLM_BUSY_MESSAGE,
                    finish_reason="stream_interrupted_after_content" if streamed else "stream_error",
                    has_streamed=bool(streamed),
                    streamed_text=streamed,
                    recoverable_error=f"{type(stream_error).__name__}: {stream_error}",
                ):
                    yield ev
                return

            for clean in self._flush_stream_tool_call_filter(filter_state):
                for out in _handle_chunk(clean):
                    yield out

            if complete_event:
                usage_info, usage_source = self._accumulate_stream_usage(
                    usage_info, usage_source, prepared_messages, prepared_system_prompt, complete_event,
                )
                thinking = complete_event.get("thinking") or thinking
                self.final_timing = {"final": complete_event.get("timing") or {}}

            streamed = "".join(response_parts)
            final_response = streamed or (self._strip_text_tool_call_blocks(complete_event.get("content") or "") if complete_event else "")
            if self._is_effectively_blank_response(final_response):
                if not blank_response_retry_used:
                    blank_response_retry_used = True
                    if emit_status:
                        yield self._status_event("llm_retry", "模型返回空白内容，正在重试")
                    if complete_event:
                        self._record_intermediate_step(
                            thinking=complete_event.get("thinking") or "", content=final_response,
                            tool_calls=[], timing=complete_event.get("timing") or {},
                        )
                    self._append_blank_response_retry(False)
                    continue
                final_response = self._blank_response_fallback(False, final_response)
            for ev in await _direct_terminal(
                final_response, finish_reason="content", has_streamed=bool(response_parts), streamed_text=streamed,
            ):
                yield ev
            return
