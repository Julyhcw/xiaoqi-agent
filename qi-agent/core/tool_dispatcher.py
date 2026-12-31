"""AgentLoop 工具并发派发、Skill CWD/审批门控、错误分类与超大输出落盘模块。"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import config
from core.context_budget import estimate_tokens
from core.execution_facts import build_execution_facts
from core.loop_constants import (
    AgentStep,
    COMMON_TOOL_NAMES,
    GROUNDING_META_TOOLS,
    SKILL_BUSINESS_EVIDENCE_TOOLS,
    SKILL_BUSINESS_EXECUTION_TOOLS,
    SKILL_EXEC_DEPENDENCY_TOOLS,
    SKILL_FILE_DOCUMENT_EVIDENCE_TOOLS,
    SKILL_META_INFO_TOOLS,
    SYSTEM_INFO_TOOLS,
    SkillExecPlan,
    ToolFailureDisposition,
    UserFacingFailure,
    _empty_timing,
    _event_timestamp,
    _timing,
    _timing_breakdown,
)
from core.request_context import current_request_context
from core.runtime_monitor import (
    create_monitored_task,
    finish_tool_call,
    start_tool_call,
    to_thread_logged,
)
from core.tool_result_policy import (
    is_non_progress_tool_result as shared_is_non_progress_tool_result,
    normalize_tool_result,
    to_tool_result_log,
    tool_result_failure_reason as shared_tool_result_failure_reason,
    tool_result_has_evidence as shared_tool_result_has_evidence,
)
from storage.skill_experience import SkillExperience, get_experience_manager
from storage.user_space import get_user_space
from tools.restricted_cmd_tools import (
    current_request_session_id,
    normalize_lanke_session_id_args,
    parse_skill_cli_command,
)
from tools.skill_exec_approval import (
    explain_skill_exec_approval_requirement,
    wait_for_skill_exec_approval,
)
from tools.skill_schema_tools import (
    build_skill_schema_exec_args,
    mark_skill_exec_plan_approved,
    normalize_skill_schema_arguments,
    register_skill_schema_tools,
    reset_skill_exec_plan_approved,
)
from tools.skill_switch_tools import SWITCH_SKILL_TOOL_NAME
from tools.tool_output_store import (
    READ_TOOL_OUTPUT_TOOL_NAME,
    build_structured_preview,
    register_tool_output_tools,
    save_tool_output,
)


class ToolDispatcherMixin:
    """负责工具并发执行、Skill 激活/CWD 规范化、审批门控、错误归类与结果落盘。"""

    @staticmethod
    def _callback_accepts_args(callback: Callable, arg_count: int) -> bool:
        try:
            parameters = inspect.signature(callback).parameters.values()
        except (TypeError, ValueError):
            return True
        positional_count = 0
        for parameter in parameters:
            if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                return True
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                positional_count += 1
        return positional_count >= arg_count

    @staticmethod
    async def _maybe_await_callback(callback: Callable, *args) -> None:
        result = callback(*args)
        if inspect.isawaitable(result):
            await result

    async def _emit_tool_start_callback(
        self,
        name: str,
        arguments: str,
        tool_call_id: str,
    ) -> None:
        if not self.on_tool_start:
            return
        callback_args = (
            (name, arguments, tool_call_id)
            if self._callback_accepts_args(self.on_tool_start, 3)
            else (name, arguments)
        )
        try:
            await self._maybe_await_callback(self.on_tool_start, *callback_args)
        except Exception:
            pass

    def _approval_tool_input(self, name: str, arguments: str) -> Dict:
        try:
            args, _, _ = self._load_tool_arguments(arguments, name)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {"raw_arguments": arguments}
        if isinstance(args, dict):
            return args
        return {"arguments": args}

    @staticmethod
    def _skill_exec_plan_id(source: str, tool_input: Dict) -> str:
        payload = json.dumps(
            {"source": source, "tool_input": tool_input or {}},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _format_skill_exec_display_command(tool_input: Dict) -> str:
        if not isinstance(tool_input, dict):
            return ""
        pipeline = tool_input.get("pipeline")
        if isinstance(pipeline, list) and pipeline:
            parts = []
            for step in pipeline:
                if not isinstance(step, dict):
                    continue
                cli_name = str(step.get("cli_name") or "").strip()
                args = step.get("args") if isinstance(step.get("args"), list) else []
                if cli_name:
                    parts.append(" ".join([cli_name] + [str(arg) for arg in args]))
            return " | ".join(parts)
        target_type = str(tool_input.get("target_type") or "").strip().lower()
        target = (
            str(tool_input.get("cli_name") or "").strip()
            if target_type == "cli"
            else str(tool_input.get("script") or "").strip()
        )
        args = tool_input.get("args") if isinstance(tool_input.get("args"), list) else []
        return " ".join([target] + [str(arg) for arg in args]) if target else ""

    def _resolve_skill_exec_plan_dirs(self, tool_input: Dict) -> Tuple[str, str]:
        if not isinstance(tool_input, dict):
            return "", ""

        execution_cwd = ""
        target_type = str(tool_input.get("target_type") or "").strip().lower()
        target = (
            str(tool_input.get("cli_name") or "").strip()
            if target_type == "cli"
            else str(tool_input.get("script") or "").strip()
        )
        pipeline = tool_input.get("pipeline")
        if isinstance(pipeline, list) and pipeline:
            cwds = [
                str(step.get("_skill_exec_cwd") or "").strip()
                for step in pipeline
                if isinstance(step, dict) and str(step.get("_skill_exec_cwd") or "").strip()
            ]
            execution_cwd = cwds[0] if cwds else str(tool_input.get("_skill_exec_cwd") or "").strip()
            for step in pipeline:
                if isinstance(step, dict) and str(step.get("cli_name") or "").strip():
                    target = str(step.get("cli_name") or "").strip()
                    break
        else:
            execution_cwd = str(tool_input.get("_skill_exec_cwd") or "").strip()

        skill_scope_dir = ""
        ctx = current_request_context.get()
        active_skill_dir = str(getattr(ctx, "active_skill_dir", "") or "").strip() if ctx else ""
        if active_skill_dir:
            skill_scope_dir = active_skill_dir

        if target and self._is_lanke_cli_name(target):
            inferred = self._infer_skill_exec_cwd(target, target_type="cli")
            if inferred:
                skill_scope_dir = inferred
        elif execution_cwd and self._skill_exec_cwd_allowed(execution_cwd, target, target_type=target_type):
            skill_scope_dir = execution_cwd
        elif not skill_scope_dir and self._last_skill_dir:
            skill_scope_dir = self._last_skill_dir

        return skill_scope_dir, execution_cwd

    def _build_skill_exec_plan(self, name: str, arguments: str) -> Optional[SkillExecPlan]:
        """Build the canonical skill execution plan used by approval/audit."""
        source = ""
        original_name = name
        routed_name = name
        tool_input: Optional[Dict] = None
        plan_identity: Optional[Dict] = None

        schema_tool_names = getattr(self, "skill_schema_tool_names", set()) or set()
        if name in schema_tool_names:
            tool = self.registry.get(name) if self.registry else None
            if not tool:
                return None
            try:
                args, _, _ = self._load_tool_arguments(arguments, name)
            except (json.JSONDecodeError, TypeError, ValueError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            ok, _, normalized_schema_args = normalize_skill_schema_arguments(
                name,
                tool.parameters,
                args,
            )
            if not ok:
                return None
            ok, _, exec_args = build_skill_schema_exec_args(name, tool.parameters, args)
            if not ok:
                return None
            source = "schema_tool"
            routed_name = name
            tool_input = self._normalize_skill_exec_cwd_args("skill_exec_command", dict(exec_args))
            metadata = (tool.parameters or {}).get("_skill_exec") or {}
            plan_identity = {
                "tool_name": name,
                "skill_dir": metadata.get("skill_dir"),
                "script": metadata.get("script"),
                "timeout": metadata.get("timeout"),
                "arg_template": metadata.get("arg_template"),
                "arguments": normalized_schema_args,
                "session_id": current_request_session_id(),
            }
        else:
            routed_name, routed_arguments = self._route_tool_call(name, arguments)
            if routed_name != "skill_exec_command":
                return None
            try:
                args, _, _ = self._load_tool_arguments(routed_arguments, routed_name)
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
            if not isinstance(args, dict):
                return None
            source = "exec_command_routed" if name == "exec_command" else "skill_exec_command"
            tool_input = self._normalize_skill_exec_cwd_args(routed_name, args)
            arguments = json.dumps(tool_input, ensure_ascii=False)

        if not isinstance(tool_input, dict):
            return None

        skill_scope_dir, execution_cwd = self._resolve_skill_exec_plan_dirs(tool_input)
        plan_id = self._skill_exec_plan_id(source, plan_identity or tool_input)
        skill_name = self._last_skill_name
        if not skill_name and skill_scope_dir:
            skill_name = Path(skill_scope_dir).name
        return SkillExecPlan(
            plan_id=plan_id,
            source=source,
            original_name=original_name,
            routed_name=routed_name,
            arguments=arguments if routed_name == original_name else json.dumps(tool_input, ensure_ascii=False),
            tool_input=tool_input,
            approval_input=dict(tool_input),
            skill_name=skill_name,
            skill_scope_dir=skill_scope_dir,
            execution_cwd=execution_cwd,
            display_command=self._format_skill_exec_display_command(tool_input),
        )

    def _log_skill_exec_plan(self, plan: Optional[SkillExecPlan], phase: str) -> None:
        if not plan:
            return
        self.logger.info(
            f"{self._log_prefix()}🎯 SKILL_EXEC_PLAN phase={phase} plan_id={plan.plan_id} "
            f"source={plan.source} tool={plan.original_name}->{plan.routed_name} "
            f"skill={plan.skill_name} skill_scope_dir={plan.skill_scope_dir} "
            f"execution_cwd={plan.execution_cwd} command={plan.display_command[:300]}"
        )

    def _schema_skill_exec_args(self, name: str, arguments: str) -> Optional[Dict]:
        """Return underlying skill_exec_command args for a schema tool call."""
        if name not in (getattr(self, "skill_schema_tool_names", set()) or set()):
            return None
        tool = self.registry.get(name) if self.registry else None
        if not tool:
            return None
        try:
            args, _, _ = self._load_tool_arguments(arguments, name)
        except (json.JSONDecodeError, TypeError, ValueError):
            args = {}
        if not isinstance(args, dict):
            args = {}
        ok, _, exec_args = build_skill_schema_exec_args(name, tool.parameters, args)
        return exec_args if ok else None

    def _tool_call_requires_approval(self, name: str, arguments: str) -> bool:
        """Classify a call for the batch approval lane without creating a request."""
        try:
            plan = self._build_skill_exec_plan(name, arguments)
            if plan is not None:
                tool_input = plan.approval_input
            else:
                routed_name, routed_arguments = self._prepare_tool_call_for_execution(
                    name,
                    arguments,
                )
                schema_args = self._schema_skill_exec_args(routed_name, routed_arguments)
                if schema_args is None and routed_name != "skill_exec_command":
                    return False
                tool_input = schema_args or self._approval_tool_input(
                    routed_name,
                    routed_arguments,
                )
            required, _ = explain_skill_exec_approval_requirement(tool_input)
            return bool(required)
        except Exception as exc:
            self.logger.warning(
                f"{self._log_prefix()}⚠️ APPROVAL_TOOL_CLASSIFY_FAILED "
                f"user={self.user_id} name={name} error={type(exc).__name__}: {exc}"
            )
            # Keep the call in the guarded lane; execution-time approval applies
            # the configured fail-closed policy if classification also fails.
            return True

    def _reset_side_effect_execution_state(self) -> None:
        self._successful_side_effect_calls.clear()
        self._side_effect_execution_locks.clear()

    def _side_effect_schema_dedupe_key(self, name: str, arguments: str) -> str:
        if name not in (getattr(self, "skill_schema_tool_names", set()) or set()):
            return ""
        tool = self.registry.get(name) if self.registry else None
        metadata = (tool.parameters or {}).get("_skill_exec") if tool else None
        if not isinstance(metadata, dict) or metadata.get("side_effect") is not True:
            return ""
        plan = self._build_skill_exec_plan(name, arguments)
        if not plan or plan.source != "schema_tool":
            return ""
        return f"{name}:{plan.plan_id}"

    async def _claim_persistent_side_effect(self, dedupe_key: str) -> tuple[str, str, object]:
        """Claim a declared side effect across retries/processes when request context exists."""
        ctx = current_request_context.get()
        request_id = str(getattr(ctx, "request_id", "") or getattr(ctx, "trace_id", "") or "").strip()
        session_id = str(getattr(ctx, "session_id", "") or "").strip()
        if not request_id or not self.user_id or not session_id:
            return "disabled", "", None
        from storage.session_manager import get_session_manager
        manager = get_session_manager()
        key = f"{request_id}:{dedupe_key}"
        status, result = await manager.claim_side_effect_async(self.user_id, session_id, key)
        return status, result, (manager, session_id, key)

    async def _complete_persistent_side_effect(
        self,
        claim: object,
        result: str,
        *,
        success: bool,
    ) -> None:
        if not claim:
            return
        manager, session_id, key = claim
        await manager.complete_side_effect_async(
            self.user_id,
            session_id,
            key,
            result,
            success=success,
        )

    @staticmethod
    def _format_side_effect_duplicate_result(result: str) -> str:
        return (
            "[已跳过重复执行]\n"
            "相同参数的业务写操作已在本轮成功完成，未再次提交。\n"
            "首次执行结果：\n"
            f"{result}"
        )

    def _skill_exec_model_args_error(self, name: str, arguments: str) -> Optional[str]:
        """Reject model-supplied legacy/internal skill_exec_command arguments."""
        if name != "skill_exec_command":
            return None
        try:
            args, _, _ = self._load_tool_arguments(arguments, name)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if not isinstance(args, dict):
            return None

        legacy_keys = [key for key in ("script_path", "command", "cwd") if key in args]
        if legacy_keys:
            return json.dumps({
                "success": False,
                "status": "rejected",
                "error_type": "invalid_arguments",
                "retryable": True,
                "legacy_keys": legacy_keys,
                "message": (
                    "[错误] skill_exec_command 不支持旧参数："
                    f"{', '.join(legacy_keys)}。"
                    "请使用 target_type/cli_name/script/pipeline，"
                    "例如 {\"target_type\":\"cli\",\"cli_name\":\"lanke\",\"args\":[\"业务命令\", \"参数\"]}。"
                ),
            }, ensure_ascii=False)
        return None

    @staticmethod
    def _is_model_protocol_error_result(result: Dict) -> bool:
        """Whether a failure is caused by a model/tool protocol mismatch."""
        output = str((result or {}).get("output") or "").strip()
        if not output:
            return False
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError, ValueError):
            return False
        return bool(
            isinstance(parsed, dict)
            and str(parsed.get("error_type") or "").strip() == "invalid_arguments"
            and parsed.get("legacy_keys")
        )

    def _append_model_protocol_correction(self, result: Dict) -> None:
        if self._model_protocol_correction_count >= 1:
            return
        self._model_protocol_correction_count += 1
        self.messages.append({
            "role": "user",
            "content": (
                "[系统纠偏] 上一轮工具调用使用了已废弃的参数协议，本次没有执行。"
                "`skill_exec_command` 禁止使用 command/script_path/cwd；"
                "请改用 target_type、cli_name 或 script、args、pipeline。"
                "如果当前已经有 `emit_card`，应直接调用 `emit_card` 提交参数卡片，"
                "不要把 emit_card JSON 包装进 skill_exec_command。只允许再纠正一次。"
            ),
        })

    def _parse_tool_result_json(self, result) -> Optional[Dict]:
        if isinstance(result, dict):
            return result
        if not isinstance(result, str):
            return None
        text = result.strip()
        if not text or not text.startswith("{"):
            return None
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError, RecursionError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def _apply_tool_timing_to_call_log(self, tool_calls_log: List[Dict], tool_call_id: str) -> Dict:
        payload = self._tool_call_timings.get(tool_call_id or "", {})
        timing = payload.get("timing") if isinstance(payload, dict) else None
        if timing:
            call = self._tool_call_log_refs.get(tool_call_id or "")
            if call is not None:
                call["timing"] = dict(timing)
        return payload if isinstance(payload, dict) else {}

    def _tool_result_timing_kwargs(self, tool_call_id: str) -> Dict:
        payload = self._tool_call_timings.get(tool_call_id or "", {})
        if not isinstance(payload, dict):
            return {}
        result = {}
        if payload.get("timing"):
            result["timing"] = payload["timing"]
        return result

    def _record_tool_call_timing(
        self,
        tool_call_id: str,
        started_at: float,
        started_at_iso: str,
        status: str,
        breakdown: Dict = None,
    ) -> Dict:
        if not tool_call_id:
            return {}
        elapsed_ms = int((asyncio.get_running_loop().time() - started_at) * 1000)
        timing = _timing(started_at_iso, _event_timestamp(), elapsed_ms)
        if isinstance(breakdown, dict):
            timing["breakdown"] = _timing_breakdown(breakdown)
        payload = {
            "timing": timing,
            "status": status or "unknown",
        }
        self._tool_call_timings[tool_call_id] = payload
        return payload

    def _clean_tool_arguments_text(self, arguments: Union[str, Dict, List, None]) -> str:
        """清理模型生成的工具参数外壳，不改变 JSON 主体内容。"""
        if arguments is None:
            return ""
        if isinstance(arguments, (dict, list)):
            return json.dumps(arguments, ensure_ascii=False)

        clean_arguments = str(arguments).strip()
        if clean_arguments.startswith("```"):
            clean_arguments = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", clean_arguments).strip()
        while clean_arguments.endswith('---') or clean_arguments.endswith('```'):
            if clean_arguments.endswith('---'):
                clean_arguments = clean_arguments[:-3].strip()
            elif clean_arguments.endswith('```'):
                clean_arguments = clean_arguments[:-3].strip()
        return clean_arguments

    def _repair_tool_arguments_json(self, clean_arguments: str) -> Optional[str]:
        """保守修复常见的流式拼接尾部多 `}` 问题。

        只接受“前缀已是完整 JSON，尾部只剩一个或多个右花括号”的情况。
        这样不会把真正格式错误的参数误修成另一种含义。
        """
        if not clean_arguments:
            return None

        decoder = json.JSONDecoder()
        try:
            _, end = decoder.raw_decode(clean_arguments)
        except json.JSONDecodeError:
            return None

        trailing = clean_arguments[end:].strip()
        if trailing and set(trailing) <= {"}"}:
            return clean_arguments[:end].strip()
        return None

    def _load_tool_arguments(self, arguments: Union[str, Dict, List, None], tool_name: str = "") -> Tuple[Dict, str, bool]:
        """解析工具参数，返回 (args, normalized_json, repaired)。"""
        clean_arguments = self._clean_tool_arguments_text(arguments)
        if not clean_arguments:
            return {}, "", False

        repaired = False
        try:
            parsed = json.loads(clean_arguments)
            normalized_source = clean_arguments
        except json.JSONDecodeError:
            repaired_arguments = self._repair_tool_arguments_json(clean_arguments)
            if not repaired_arguments:
                raise
            parsed = json.loads(repaired_arguments)
            normalized_source = repaired_arguments
            repaired = True

        if not isinstance(parsed, dict):
            return {}, normalized_source, repaired

        normalized_json = json.dumps(parsed, ensure_ascii=False)
        if repaired:
            self.logger.warning(
                f"{self._log_prefix()}🧰 TOOL_ARGUMENTS_REPAIRED "
                f"user={self.user_id} name={tool_name} original={clean_arguments[:200]} "
                f"repaired={normalized_json[:200]}"
            )
        return parsed, normalized_json, repaired

    def _normalize_tool_call_object(self, tool_call):
        """复制工具调用对象，并修复参数 JSON，避免坏参数写入上下文。"""
        function = getattr(tool_call, "function", None)
        name = getattr(function, "name", "") if function else ""
        raw_arguments = getattr(function, "arguments", "") if function else ""
        try:
            _, normalized_arguments, _ = self._load_tool_arguments(raw_arguments, name)
            arguments = normalized_arguments if normalized_arguments else self._clean_tool_arguments_text(raw_arguments)
        except (json.JSONDecodeError, TypeError, ValueError):
            arguments = self._clean_tool_arguments_text(raw_arguments)

        return SimpleNamespace(
            id=getattr(tool_call, "id", ""),
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def _get_all_tools(self) -> List[Dict]:
        """获取所有工具（OpenAI 格式）"""
        tools = self.registry.to_openai_tools()
        if hasattr(self, 'extra_tools'):
            tools.extend(self.extra_tools)
        return tools

    def _unregister_skill_schema_tools(self):
        """从 registry 注销当前所有 schema 工具，防止切换 skill 时旧工具污染上下文。"""
        for name in self.skill_schema_tool_names:
            self.registry.unregister(name)
        self.skill_schema_tool_names.clear()

    def _tool_allows_empty_collection_result(self, tool_name: str) -> bool:
        tool = self.registry.get(str(tool_name or "")) if self.registry else None
        metadata = (tool.parameters or {}).get("_skill_exec") if tool else None
        if not isinstance(metadata, dict):
            return False
        # Schema 的 side_effect 是显式执行语义：False 表示只读，空集合是有效零结果；
        # True 或缺少元数据时一律保守处理，避免靠工具名猜测读写性质。
        return metadata.get("side_effect") is False

    def _tool_result_has_evidence(self, result: Dict) -> bool:
        return shared_tool_result_has_evidence(
            result,
            allow_empty_collection=self._tool_allows_empty_collection_result(
                str(result.get("name") or "")
            ),
        )

    def _execution_fact_tool_metadata(self) -> Dict[str, Dict]:
        metadata_by_name: Dict[str, Dict] = {}
        for tool_name in (getattr(self, "skill_schema_tool_names", set()) or set()):
            tool = self.registry.get(tool_name) if self.registry else None
            metadata = (tool.parameters or {}).get("_skill_exec") if tool else None
            if not isinstance(metadata, dict):
                continue
            side_effect = metadata.get("side_effect") is True
            metadata_by_name[tool_name] = {
                "enabled": True,
                "operation": "业务变更操作" if side_effect else "业务查询操作",
                "side_effect": side_effect,
            }
        if self.registry and self.registry.get("skill_exec_command"):
            metadata_by_name["skill_exec_command"] = {
                "enabled": True,
                "operation": "Skill 业务操作",
                "side_effect": False,
            }
        return metadata_by_name

    def build_turn_execution_facts(
        self,
        trace_id: str,
        tool_calls: List[Dict],
        tool_results: List[Dict],
    ) -> List[Dict]:
        normalized_results = []
        for result in tool_results or []:
            if not isinstance(result, dict):
                continue
            item = dict(result)
            failure_reason = self._tool_result_failure_reason(item)
            if not failure_reason:
                execution_status = "success"
            elif failure_reason == "invalid_arguments":
                execution_status = "needs_user_input"
            elif failure_reason in {
                "approval_denied",
                "approval_timeout",
                "timeout",
                "cancelled",
            }:
                execution_status = "interrupted"
            else:
                execution_status = "error"
            item["execution_status"] = execution_status
            normalized_results.append(item)
        return build_execution_facts(
            trace_id=trace_id,
            intermediate_steps=self.intermediate_steps,
            tool_calls=tool_calls,
            tool_results=normalized_results,
            tool_metadata=self._execution_fact_tool_metadata(),
        )

    def _has_current_active_skill(self) -> bool:
        return bool(
            self.required_skill_name
            or self._last_skill_name
            or self._last_skill_dir
            or (self.route_result or {}).get("matched_skill")
        )

    def _is_skill_related_tool(self, tool_name: str) -> bool:
        name = str(tool_name or "")
        if name in SKILL_META_INFO_TOOLS or name in SKILL_BUSINESS_EVIDENCE_TOOLS:
            return True
        if name in {"skill_write_file", "skill_mkdir"}:
            return True
        if name in (getattr(self, "skill_schema_tool_names", set()) or set()):
            return True
        return False

    def _is_skill_execution_evidence_tool(self, tool_name: str) -> bool:
        name = str(tool_name or "")
        if name in SKILL_META_INFO_TOOLS or name in SYSTEM_INFO_TOOLS:
            return False
        if name in SKILL_BUSINESS_EVIDENCE_TOOLS:
            return True
        if name in (getattr(self, "skill_schema_tool_names", set()) or set()):
            return True
        # http_request 在 skill 上下文中用于获取业务数据，算业务证据
        if name == "http_request":
            return True
        # Skill tool_schema tools are dynamic business tools. If a tool is not a
        # known built-in/common tool, treat a successful result as execution evidence.
        return name not in COMMON_TOOL_NAMES

    def _raw_cli_output_skill_enabled(self) -> bool:
        configured = getattr(config, "SKILL_RAW_CLI_OUTPUT_SKILLS", set())
        if isinstance(configured, str):
            configured_names = {
                item.strip().lower()
                for item in configured.split(",")
                if item.strip()
            }
        else:
            try:
                configured_names = {
                    str(item).strip().lower()
                    for item in configured
                    if str(item).strip()
                }
            except TypeError:
                configured_names = set()
        if not configured_names:
            return False

        candidates = [
            self.required_skill_name,
            self._last_skill_name,
        ]
        if isinstance(self.route_result, dict):
            candidates.extend([
                self.route_result.get("matched_skill"),
                self.route_result.get("skill_name"),
            ])
        return any(str(name or "").strip().lower() in configured_names for name in candidates)

    def _is_raw_cli_output_tool_result(self, result: Dict) -> bool:
        if not isinstance(result, dict) or not self._raw_cli_output_skill_enabled():
            return False
        name = str(result.get("name") or "").strip()
        if name != "skill_exec_command":
            return False
        output = str(result.get("output") or "")
        if not output.strip():
            return False
        return not self._is_tool_error_result(output, tool_name=name)

    def _raw_cli_passthrough_response(
        self,
        tool_results_log: List[Dict],
        start_index: int = 0,
    ) -> Optional[str]:
        current_results = (tool_results_log or [])[max(0, int(start_index or 0)):]
        for result in reversed(current_results):
            if self._is_raw_cli_output_tool_result(result):
                return str(result.get("output") or "")
        return None

    def _cli_result_preserve_skill_enabled(self) -> bool:
        configured_names = set()
        configured = getattr(config, "SKILL_CLI_RESULT_PRESERVE_SKILLS", None)
        if isinstance(configured, str):
            configured_names.update(
                item.strip().lower() for item in configured.split(",") if item.strip()
            )
        elif configured is not None:
            try:
                configured_names.update(
                    str(item).strip().lower() for item in configured if str(item).strip()
                )
            except TypeError:
                pass
        if not configured_names:
            return False

        candidates = [
            self.required_skill_name,
            self._last_skill_name,
        ]
        if isinstance(self.route_result, dict):
            candidates.extend([
                self.route_result.get("matched_skill"),
                self.route_result.get("skill_name"),
            ])
        return any(str(name or "").strip().lower() in configured_names for name in candidates)

    def _should_preserve_cli_tool_result(self, result: Dict) -> bool:
        if self._is_raw_cli_output_tool_result(result):
            return False
        if not isinstance(result, dict) or not self._cli_result_preserve_skill_enabled():
            return False
        name = str(result.get("name") or "").strip()
        if name != "skill_exec_command":
            return False
        output = str(result.get("output") or "")
        if not output.strip():
            return False
        return not self._is_tool_error_result(output, tool_name=name)

    def _cli_result_preserve_prompt(self, output: str) -> str:
        return (
            "[系统提示] 当前 Skill 要求最终回答尽量完整保留 skill_exec_command 的输出格式和关键内容。\n"
            "- 必须完整覆盖工具输出中的关键字段、行、表格、编号、状态、金额、日期、ID、错误码等。\n"
            "- 不要改写、合并、删除或重新解释关键内容。\n"
            "- 可以只做极少量格式清理，使其适合展示给用户。\n"
            "- 如果工具输出已经是可展示结果，直接按原结构输出。\n\n"
            f"[需要完整保留的工具输出]\n{str(output or '')}"
        )

    def _is_grounding_evidence_tool(
        self,
        tool_name: str,
        *,
        require_skill_business_evidence: bool,
    ) -> bool:
        name = str(tool_name or "")
        if name == "emit_card":
            return False
        # get_request_context 在非 skill 业务上下文中算有效证据（如查询 sessionid）
        if name == "get_request_context":
            return not require_skill_business_evidence
        if require_skill_business_evidence:
            return self._is_skill_execution_evidence_tool(name)
        return True

    def _tool_result_matches_current_skill_runtime(
        self,
        result: Dict,
        *,
        require_skill_business_evidence: bool,
    ) -> bool:
        if not require_skill_business_evidence:
            return True
        current_epoch = int(getattr(self, "skill_runtime_epoch", 1) or 1)
        result_epoch = result.get("skill_runtime_epoch") if isinstance(result, dict) else None
        result_skill = str((result or {}).get("skill_name") or "").strip()
        current_skill = str(
            self.required_skill_name
            or self._last_skill_name
            or (self.route_result or {}).get("matched_skill")
            or ""
        ).strip()

        # 兼容未发生切换的旧日志；一旦 epoch 增长，业务证据必须显式归属当前运行态。
        if result_epoch is None and not result_skill:
            return current_epoch <= 1
        try:
            if int(result_epoch) != current_epoch:
                return False
        except (TypeError, ValueError):
            return False
        if current_skill and result_skill.lower() != current_skill.lower():
            return False
        return True

    def _tool_result_failure_reason(self, result: Dict) -> str:
        return shared_tool_result_failure_reason(
            result,
            allow_empty_collection=self._tool_allows_empty_collection_result(
                str(result.get("name") or "")
            ),
        )

    @staticmethod
    def _safe_structured_tool_user_message(result: Dict) -> str:
        output = str((result or {}).get("output") or "").strip()
        if not output:
            return ""
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError, ValueError):
            return ""
        if not isinstance(parsed, dict):
            return ""
        for key in ("user_message", "display_message"):
            message = parsed.get(key)
            if isinstance(message, str) and message.strip():
                return message.strip()[:300]
        return ""

    @staticmethod
    def _current_trace_id() -> str:
        ctx = current_request_context.get()
        return str(getattr(ctx, "trace_id", "") or "").strip() if ctx else ""

    def _with_problem_reference(self, message: str) -> str:
        trace_id = self._current_trace_id()
        if not trace_id:
            return message
        return f"{message} 问题编号：`{trace_id}`。"

    def _business_tool_failure_descriptor(
        self,
        result: Dict,
        reason: str,
    ) -> UserFacingFailure:
        debug_detail = str((result or {}).get("output") or "").strip()
        safe_message = self._safe_structured_tool_user_message(result)
        if safe_message:
            return UserFacingFailure(
                category=reason,
                message=f"操作未完成：{safe_message}",
                debug_detail=debug_detail,
            )
        if reason == "approval_denied":
            return UserFacingFailure(
                category=reason,
                message="已取消，本次操作未执行。",
                debug_detail=debug_detail,
            )
        if reason == "approval_timeout":
            return UserFacingFailure(
                category=reason,
                message="执行确认已超时，本次操作未执行。如仍需执行，请重新发起。",
                debug_detail=debug_detail,
            )
        if reason == "timeout":
            return UserFacingFailure(
                category=reason,
                message="服务响应超时，本次操作尚未确认成功。请稍后重试。",
                retryable=True,
                debug_detail=debug_detail,
            )
        if reason == "invalid_arguments":
            return UserFacingFailure(
                category=reason,
                message="系统未能正确处理本次请求，本次操作没有完成。请重新尝试。",
                retryable=True,
                debug_detail=debug_detail,
            )
        if reason == "empty_output":
            return UserFacingFailure(
                category=reason,
                message="业务系统没有返回有效结果，本次操作尚未确认成功。请稍后重试。",
                retryable=True,
                debug_detail=debug_detail,
            )
        message = "系统执行过程中出现问题，本次操作没有完成。请稍后重试。"
        return UserFacingFailure(
            category=reason or "tool_error",
            message=self._with_problem_reference(message),
            retryable=True,
            debug_detail=debug_detail,
        )

    @staticmethod
    def _is_non_progress_tool_result(result: Dict) -> bool:
        return shared_is_non_progress_tool_result(result)

    def _observe_tool_batch_results(
        self,
        results: List[Dict],
        consecutive_failures: Dict[str, int],
        max_consecutive_failures: int = 3,
    ) -> Tuple[bool, Optional[Tuple[Dict, str, UserFacingFailure]]]:
        """记录本轮工具进展，并识别同一工具的连续失败。"""
        made_progress = False
        last_failure_by_name: Dict[str, Tuple[Dict, str]] = {}

        for result in results or []:
            if not isinstance(result, dict) or self._is_non_progress_tool_result(result):
                continue
            name = str(result.get("name") or "").strip()
            if not name:
                continue
            reason = self._tool_result_failure_reason(result)
            if reason:
                consecutive_failures[name] = consecutive_failures.get(name, 0) + 1
                last_failure_by_name[name] = (result, reason)
                if self._is_model_protocol_error_result(result):
                    self._append_model_protocol_correction(result)
                continue

            consecutive_failures[name] = 0
            made_progress = True

        for name, (result, reason) in last_failure_by_name.items():
            failure_count = consecutive_failures.get(name, 0)
            failure_limit = (
                2 if self._is_model_protocol_error_result(result)
                else max_consecutive_failures
            )
            if failure_count < failure_limit:
                continue
            failure = self._business_tool_failure_descriptor(result, reason)
            self.logger.warning(
                f"{self._log_prefix()}⚠️ TOOL_CONSECUTIVE_FAILURE_LIMIT "
                f"user={self.user_id} tool={name} count={failure_count} "
                f"limit={failure_limit} reason={reason}"
            )
            return made_progress, (result, reason, failure)

        return made_progress, None

    def _set_consecutive_tool_failure_payload(self, failure: UserFacingFailure) -> None:
        self._set_terminal_state(
            failure.message,
            status="error",
            error_type="consecutive_tool_failures",
        )

    def _make_tool_call_log(self, tool_call_id: str, name: str, arguments: str, *, call_index: int) -> Dict:
        return {
            "tool_call_id": tool_call_id,
            "step_index": int((self.intermediate_steps[-1] or {}).get("index") or 1) if self.intermediate_steps else 1,
            "call_index": call_index,
            "name": name,
            "input": arguments,
            "timestamp": _event_timestamp(),
            "timing": _empty_timing(),
        }

    def _append_assistant_tool_call(self, tool_call_id: str, name: str, arguments: str) -> None:
        self.messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": tool_call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }],
        })

    def _split_deferred_skill_exec_calls(self, tool_calls: List) -> Tuple[List, int]:
        """避免同一批次边查上下文/Schema 边执行 Skill，导致用未返回信息拼错参数。"""
        if not tool_calls:
            return tool_calls, 0
        raw_names = [getattr(tc.function, "name", "") for tc in tool_calls]
        if not any(name in {"skill_exec_command", "exec_command"} for name in raw_names):
            return tool_calls, 0

        routed_names = []
        for raw_name, tc in zip(raw_names, tool_calls):
            if raw_name == "exec_command":
                routed_name, _ = self._route_tool_call(raw_name, tc.function.arguments)
                routed_names.append(routed_name)
            else:
                routed_names.append(raw_name)

        has_skill_exec = any(name == "skill_exec_command" for name in routed_names)
        has_dependency = any(name in SKILL_EXEC_DEPENDENCY_TOOLS for name in routed_names)
        if not has_skill_exec or not has_dependency:
            return tool_calls, 0

        kept = [
            tc
            for tc, routed_name in zip(tool_calls, routed_names)
            if routed_name != "skill_exec_command"
        ]
        deferred_count = len(tool_calls) - len(kept)
        if not kept or deferred_count <= 0:
            return tool_calls, 0

        self.logger.warning(
            f"{self._log_prefix()}🎯 SKILL_EXEC_DEFERRED_FOR_DEPENDENCIES "
            f"user={self.user_id} deferred={deferred_count} "
            f"batch_tools={routed_names}"
        )
        return kept, deferred_count

    def _split_for_skill_switch(self, tool_calls: List) -> Tuple[List, int]:
        """切换是控制屏障：同批只执行第一个 switch_skill。"""
        if not tool_calls:
            return tool_calls, 0
        switch_call = next(
            (
                tool_call
                for tool_call in tool_calls
                if getattr(tool_call.function, "name", "") == SWITCH_SKILL_TOOL_NAME
            ),
            None,
        )
        if switch_call is None:
            return tool_calls, 0
        deferred_count = max(0, len(tool_calls) - 1)
        if deferred_count:
            self.logger.warning(
                f"{self._log_prefix()}SKILL_SWITCH_BATCH_DEFERRED "
                f"user={self.user_id} deferred={deferred_count} "
                f"batch_tools={[getattr(tc.function, 'name', '') for tc in tool_calls]}"
            )
        return [switch_call], deferred_count

    def _append_skill_switch_continuation(self, deferred_count: int = 0) -> None:
        deferred_hint = (
            f" 同批的其余 {deferred_count} 个工具调用已延后，不能视为已执行。"
            if deferred_count
            else ""
        )
        self.messages.append({
            "role": "user",
            "content": (
                "[系统提示] Skill 切换请求已经由控制层处理，请先检查上一条工具结果（含 activated_tools 与 skill_instructions）。"
                "如果切换成功，请严格按其中的 Selected Skill 说明与实际激活的工具继续；"
                "若发现当前 Skill 缺少完成需求所需的工具（如卡片渲染工具），可核对 Available Skills 并再次调用 `switch_skill` 切换。"
                "如果被拒绝，请按错误原因处理，不要假定切换成功。"
                f"{deferred_hint}"
            ),
        })

    def _append_deferred_skill_exec_retry(self, deferred_count: int):
        self.messages.append({
            "role": "user",
            "content": (
                f"[系统纠偏] 上一轮同一批工具调用里包含 {deferred_count} 个 `skill_exec_command`，"
                "同时也包含 Skill 说明、schema、目录、文件或请求上下文等前置查询工具。"
                "系统已先执行前置查询工具，并跳过该批次的 `skill_exec_command`，避免用尚未返回的信息组装参数。"
                "现在请基于刚返回的工具结果继续：如果已有 Skill 专用业务工具，必须优先调用专用工具；"
                "否则只调用一次 `skill_exec_command`，不要重复读取 `tool_schema.yaml`，不要同时拼两套参数。"
            ),
        })

    def _normalize_tool_result_for_context(
        self,
        *,
        tool_name: str,
        tool_call_id: str = "",
        result,
    ) -> Dict:
        normalized = normalize_tool_result(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            result=result,
        )
        if normalized.get("truncated"):
            self.logger.info(
                f"{self._log_prefix()}🧰 TOOL_RESULT_TRUNCATED "
                f"user={self.user_id} name={tool_name} "
                f"chars={normalized.get('size_chars')} bytes={normalized.get('size_bytes')} "
                f"artifact={normalized.get('artifact_path', '')}"
            )
        return normalized

    def _append_tool_result_to_context(
        self,
        *,
        tool_results_log: List[Dict],
        tool_name: str,
        tool_call_id: str,
        result,
        timing: Dict = None,
    ) -> Dict:
        normalized = self._normalize_tool_result_for_context(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            result=result,
        )
        result_log = to_tool_result_log(tool_name, normalized)
        result_log["tool_call_id"] = tool_call_id
        result_log.setdefault("timestamp", _event_timestamp())
        result_skill_name = str(
            self.required_skill_name or self._last_skill_name or ""
        ).strip()
        if (
            (self._is_skill_related_tool(tool_name) or tool_name == "emit_card")
            and result_skill_name
        ):
            result_log["skill_name"] = result_skill_name
            result_log["skill_runtime_epoch"] = int(
                getattr(self, "skill_runtime_epoch", 1) or 1
            )
        if timing:
            result_log["timing"] = dict(timing)
        tool_results_log.append(result_log)
        llm_tool_content = normalized.get("llm_content", normalized.get("output", ""))
        if isinstance(llm_tool_content, str) and tool_name != READ_TOOL_OUTPUT_TOOL_NAME:
            tool_char_limit = max(0, int(getattr(config, "CONTEXT_TOOL_RESULT_MAX_CHARS", 80000)))
            tool_token_limit = int(getattr(config, "CONTEXT_TOOL_RESULT_MAX_TOKENS", 0) or 0)
            over_char = tool_char_limit > 0 and len(llm_tool_content) > tool_char_limit
            over_token = tool_token_limit > 0 and estimate_tokens(llm_tool_content) > tool_token_limit
            if over_char or over_token:
                target_chars = tool_char_limit if tool_char_limit > 0 else len(llm_tool_content)
                if over_token:
                    target_chars = min(target_chars, max(64, int(tool_token_limit * 1.8)))
                req_ctx = current_request_context.get()
                effective_session_id = (
                    str(getattr(self, "session_id", "") or "").strip()
                    or (str(getattr(req_ctx, "session_id", "") or "").strip() if req_ctx is not None else "")
                )
                saved = None
                if self.user_id and effective_session_id:
                    try:
                        saved = save_tool_output(
                            self.user_id,
                            effective_session_id,
                            tool_name,
                            llm_tool_content,
                        )
                        if saved and self.registry.get(READ_TOOL_OUTPUT_TOOL_NAME) is None:
                            register_tool_output_tools(
                                self.registry,
                                self.user_id,
                                effective_session_id,
                            )
                    except Exception as exc:
                        self.logger.warning(
                            f"{self._log_prefix()}⚠️ 超大工具输出落盘失败 tool={tool_name} error={exc}"
                        )
                llm_tool_content = build_structured_preview(
                    llm_tool_content,
                    max_chars=target_chars,
                    ref_id=(saved or {}).get("ref_id", ""),
                    total_chars=(saved or {}).get("total_chars", len(llm_tool_content)),
                    total_lines=(saved or {}).get("total_lines"),
                )
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": llm_tool_content,
        })
        if self._is_skill_execution_tool(tool_name):
            self.messages.append({
                "role": "user",
                "content": self._skill_execution_result_semantics_prompt(),
            })
        if self._should_preserve_cli_tool_result(result_log):
            self.messages.append({
                "role": "user",
                "content": self._cli_result_preserve_prompt(
                    normalized.get("llm_content", normalized.get("output", ""))
                ),
            })
        return normalized

    @staticmethod
    def _skill_execution_result_semantics_prompt() -> str:
        return (
            "[系统提示] 业务执行工具的结果语义：工具已经返回结果。"
            "工具输出中的统计值为 0、数量为 0、0 条、无匹配数据、空列表或“暂无数据”，"
            "都可能是正常业务结果，不代表工具调用失败、参数错误或需要重试。"
            "除非工具输出明确包含 `[错误]`、`[退出码：`、Traceback、超时、异常等失败信号，"
            "必须基于本次工具结果继续回答；不要因为数值为 0 或结果为空而重复调用相同的业务执行工具。"
        )

    def _is_skill_execution_tool(self, tool_name: str) -> bool:
        return bool(
            tool_name == "skill_exec_command"
            or tool_name in (getattr(self, "skill_schema_tool_names", set()) or set())
        )

    async def _acting(
        self,
        *,
        message,
        tool_calls_log: List[Dict],
        tool_results_log: List[Dict],
    ) -> Optional[str]:
        started_at = time.monotonic()
        before_calls = len(tool_calls_log)
        before_results = len(tool_results_log)
        await self._run_hooks("before_acting", {"message": message})
        final_response = await self._execute_tool_calls_batch(
            message,
            tool_calls_log,
            tool_results_log,
        )
        step = AgentStep(
            step_id=len(self.steps) + 1,
            phase="acting",
            tool_calls=tool_calls_log[before_calls:],
            tool_results=tool_results_log[before_results:],
            elapsed_ms=int((time.monotonic() - started_at) * 1000),
            finish_reason="finish_tool" if final_response is not None else "",
        )
        self.steps.append(step)
        await self._run_hooks("after_acting", {
            "step": step,
            "final_response": final_response,
        })
        return final_response

    async def _execute_tool_calls_batch(
        self,
        message,
        tool_calls_log: List[Dict],
        tool_results_log: List[Dict]
    ) -> Optional[str]:
        """批量执行工具调用的公共方法（用于去重）

        Args:
            message: LLM 返回的消息对象（含 tool_calls）
            tool_calls_log: 工具调用日志列表（会被修改）
            tool_results_log: 工具结果日志列表（会被修改）

        Returns:
            如果调用了成功的终止式 emit_card，返回最终回复文本；否则返回 None。
        """
        if not message.tool_calls:
            return None
        tool_calls = [
            self._normalize_tool_call_object(tool_call)
            for tool_call in message.tool_calls
        ]

        # Skill names are routing metadata, never executable tools.  Record
        # them as non-progress observations before executing any valid calls;
        # they must not become business failures or consume the consecutive-
        # failure budget, and a valid emit_card in the same batch must survive.
        available_tool_names = set(self.registry.tools) if self.registry else set()
        protocol_correction_count_before = self._model_protocol_correction_count
        invalid_tool_calls = []
        for tool_call in tool_calls:
            raw_name = str(tool_call.function.name or "").strip()
            try:
                routed_name, _ = self._prepare_tool_call_for_execution(
                    raw_name,
                    tool_call.function.arguments,
                )
            except Exception:
                routed_name = raw_name
            # ``skill_exec_command`` and ``switch_skill`` are control-plane
            # tools handled by the Agent/runtime even when a minimal test or
            # transitional registry does not expose their callable entry.
            dynamic_tool_names = {
                "skill_exec_command",
                SWITCH_SKILL_TOOL_NAME,
                *(getattr(self, "skill_schema_tool_names", set()) or set()),
            }
            if (
                routed_name
                and routed_name not in available_tool_names
                and routed_name not in dynamic_tool_names
            ):
                invalid_tool_calls.append(tool_call)
        if invalid_tool_calls:
            invalid_names = sorted({str(tc.function.name).strip() for tc in invalid_tool_calls})
            self.logger.warning(
                f"{self._log_prefix()}🧰 UNKNOWN_TOOL_CALL_REJECTED "
                f"user={self.user_id} tools={invalid_names}"
            )
            if self._model_protocol_correction_count < 1:
                self._model_protocol_correction_count += 1
                names = "、".join(f"`{name}`" for name in invalid_names)
                self.messages.append({
                    "role": "user",
                    "content": (
                        f"[系统纠偏] {names} 不是当前可执行工具，而是 Skill 名称或不可用工具。"
                        "请调用 `switch_skill` 选择可用 Skill，或只调用当前 API tools 中列出的真实工具。"
                        "不要把 Skill 名称当作工具名，也不要编造工具。"
                    ),
                })
            invalid_ids = {tool_call.id for tool_call in invalid_tool_calls}
            for tool_call in invalid_tool_calls:
                name = str(tool_call.function.name or "").strip()
                arguments = str(tool_call.function.arguments or "")
                tool_calls_log.append(self._make_tool_call_log(tool_call.id, name, arguments, call_index=len(tool_calls_log) + 1))
                self._append_assistant_tool_call(tool_call.id, name, arguments)
                self._append_tool_result_to_context(
                    tool_results_log=tool_results_log, tool_name=name, tool_call_id=tool_call.id,
                    result="[未执行] 未知工具或 Skill 名称，当前请求未执行。请使用当前 API tools 中列出的真实工具。",
                )
            tool_calls = [tc for tc in tool_calls if tc.id not in invalid_ids]
            if not tool_calls:
                if protocol_correction_count_before >= 1:
                    response = "当前请求中的工具调用格式无法识别，本次操作没有执行。请重新尝试。"
                    self._set_terminal_state(response, status="error", error_type="invalid_model_tool_call")
                    return response
                return None

        other_calls = list(tool_calls)

        # 并发执行工具调用
        if other_calls:
            other_calls = self._merge_split_skill_exec_pipeline_calls(other_calls)
            has_card_call = any(
                tool_call.function.name == "emit_card"
                for tool_call in other_calls
            )
            has_non_card_call = any(
                tool_call.function.name != "emit_card"
                for tool_call in other_calls
            )
            deferred_card_call_ids = {
                tool_call.id
                for tool_call in other_calls
                if has_card_call
                and has_non_card_call
                and tool_call.function.name == "emit_card"
            }
            if deferred_card_call_ids:
                self.logger.warning(
                    f"{self._log_prefix()}🪪 CARD_MIXED_BATCH_DEFERRED "
                    f"user={self.user_id} card_calls={len(deferred_card_call_ids)}"
                )

            tasks = []
            unguarded_calls = []
            guarded_calls = []
            prepared_calls = {}
            for call_index, tool_call in enumerate(other_calls, start=1):
                name, arguments = self._prepare_tool_call_for_execution(
                    tool_call.function.name,
                    tool_call.function.arguments
                )
                prepared_calls[tool_call.id] = (name, arguments)

                call_log = self._make_tool_call_log(tool_call.id, name, arguments, call_index=call_index)
                tool_calls_log.append(call_log)
                self._tool_call_log_refs[tool_call.id] = call_log

                if tool_call.id in deferred_card_call_ids:
                    continue
                if self._tool_call_requires_approval(
                    tool_call.function.name,
                    tool_call.function.arguments,
                ):
                    guarded_calls.append(tool_call)
                else:
                    unguarded_calls.append(tool_call)
                    tasks.append(
                        self._execute_tool_for_call(
                            tool_call.function.name,
                            tool_call.function.arguments,
                            tool_call.id,
                        )
                    )
                self._total_tool_calls += 1
                self.logger.info(f"{self._log_prefix()}📞 执行tool_call user={self.user_id} name={name} _total_tool_calls={self._total_tool_calls}/{self.max_tool_calls}")

            async def execute_guarded_calls() -> Dict[str, object]:
                guarded_results = {}
                guarded_total = len(guarded_calls)
                if guarded_total:
                    self.logger.info(
                        f"{self._log_prefix()}🔐 APPROVAL_TOOL_QUEUE_START "
                        f"user={self.user_id} guarded_total={guarded_total}"
                    )
                for guarded_index, tool_call in enumerate(guarded_calls, start=1):
                    routed_name, _ = prepared_calls.get(tool_call.id) or (
                        self._prepare_tool_call_for_execution(
                            tool_call.function.name,
                            tool_call.function.arguments,
                        )
                    )
                    self.logger.info(
                        f"{self._log_prefix()}🔐 APPROVAL_TOOL_QUEUE_ITEM "
                        f"user={self.user_id} guarded_index={guarded_index} "
                        f"guarded_total={guarded_total} tool_call_id={tool_call.id} "
                        f"name={routed_name}"
                    )
                    try:
                        guarded_results[tool_call.id] = await self._execute_tool_for_call(
                            tool_call.function.name,
                            tool_call.function.arguments,
                            tool_call.id,
                        )
                    except Exception as exc:
                        guarded_results[tool_call.id] = exc
                return guarded_results

            # 多张卡片必须按模型给出的顺序执行，保证最后一次有效调用稳定覆盖前值。
            sequential_execution = sum(
                1 for tool_call in other_calls
                if tool_call.id not in deferred_card_call_ids
                and tool_call.function.name == "emit_card"
            ) > 1
            results_by_call_id = {}
            if sequential_execution:
                unguarded_results = []
                for task in tasks:
                    try:
                        unguarded_results.append(await task)
                    except Exception as exc:
                        unguarded_results.append(exc)
            else:
                batch_tasks = list(tasks)
                if guarded_calls:
                    batch_tasks.append(execute_guarded_calls())
                batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
                unguarded_results = batch_results[:len(tasks)]
                if guarded_calls:
                    guarded_result = batch_results[-1]
                    if isinstance(guarded_result, dict):
                        results_by_call_id.update(guarded_result)
                    elif isinstance(guarded_result, Exception):
                        for tool_call in guarded_calls:
                            results_by_call_id[tool_call.id] = guarded_result

            results_by_call_id.update({
                tool_call.id: result
                for tool_call, result in zip(unguarded_calls, unguarded_results)
            })
            for tool_call in other_calls:
                if tool_call.id in deferred_card_call_ids:
                    results_by_call_id[tool_call.id] = (
                        "[未执行] emit_card 必须作为独立的最终工具调用；"
                        "本批次已先执行其他工具，请基于工具结果重新调用 emit_card。"
                    )

            # 添加工具结果
            ordered_results = []
            for tool_call in other_calls:
                result = results_by_call_id.get(tool_call.id, "[错误] 执行失败")
                if isinstance(result, Exception):
                    result = f"[错误] {str(result)}"
                ordered_results.append(result)
                routed_name, routed_arguments = prepared_calls.get(tool_call.id) or (
                    self._prepare_tool_call_for_execution(
                        tool_call.function.name,
                        tool_call.function.arguments
                    )
                )

                self._append_assistant_tool_call(tool_call.id, routed_name, routed_arguments)
                self._append_tool_result_to_context(
                    tool_results_log=tool_results_log, tool_name=routed_name,
                    tool_call_id=tool_call.id, result=result,
                    **self._tool_result_timing_kwargs(tool_call.id),
                )
                self._apply_tool_timing_to_call_log(tool_calls_log, tool_call.id)

            card_only_batch = bool(other_calls) and all(
                tool_call.function.name == "emit_card"
                for tool_call in other_calls
            )
            card_failed = any(
                self._is_tool_error_result(str(result), tool_name="emit_card")
                for result in ordered_results
            )
            if card_only_batch and card_failed and self.card_collector is not None:
                self.card_collector.clear()
                self.logger.warning(
                    f"{self._log_prefix()}🪪 CARD_BATCH_ROLLED_BACK "
                    f"user={self.user_id} card_calls={len(other_calls)}"
                )
            if card_only_batch and not card_failed and self._has_pending_card():
                return self._complete_pending_card_turn()

        return None

    async def _execute_tool_for_call(self, name: str, arguments: str, tool_call_id: str = None) -> str:
        """执行单个工具调用，兼容测试中替换过的 _execute_tool。"""
        async def execute_once() -> str:
            try:
                parameters = inspect.signature(self._execute_tool).parameters
            except (TypeError, ValueError):
                parameters = {}
            if "tool_call_id" in parameters:
                return await self._execute_tool(name, arguments, tool_call_id=tool_call_id)
            return await self._execute_tool(name, arguments)

        dedupe_key = self._side_effect_schema_dedupe_key(name, arguments)
        if not dedupe_key:
            return await execute_once()

        dedupe_started_at = asyncio.get_running_loop().time()
        dedupe_started_at_iso = _event_timestamp()
        lock = self._side_effect_execution_locks.setdefault(dedupe_key, asyncio.Lock())
        async with lock:
            cached_result = self._successful_side_effect_calls.get(dedupe_key)
            if cached_result is not None:
                self._record_tool_call_timing(
                    tool_call_id or "",
                    dedupe_started_at,
                    dedupe_started_at_iso,
                    "duplicate_skipped",
                )
                self.logger.warning(
                    f"{self._log_prefix()}🎯 SKILL_SIDE_EFFECT_DUPLICATE_SKIPPED "
                    f"user={self.user_id} tool={name} dedupe_key={dedupe_key}"
                )
                return self._format_side_effect_duplicate_result(cached_result)

            persistent_status, persistent_result, persistent_claim = await self._claim_persistent_side_effect(dedupe_key)
            if persistent_status == "completed":
                return self._format_side_effect_duplicate_result(persistent_result)
            if persistent_status == "running":
                return "[错误] 相同业务写操作正在执行，未重复提交。"
            try:
                result = await execute_once()
            except BaseException:
                await self._complete_persistent_side_effect(
                    persistent_claim,
                    "",
                    success=False,
                )
                raise
            await self._complete_persistent_side_effect(
                persistent_claim,
                str(result),
                success=self._tool_result_has_evidence({"name": name, "output": result}),
            )
            if self._tool_result_has_evidence({"name": name, "output": result}):
                cached_result = str(result)
                self._successful_side_effect_calls[dedupe_key] = cached_result
                self.logger.info(
                    f"{self._log_prefix()}🎯 SKILL_SIDE_EFFECT_RESULT_CACHED "
                    f"user={self.user_id} tool={name} dedupe_key={dedupe_key}"
                )
            return result

    async def _execute_tool(
        self,
        name: str,
        arguments: str,
        max_retries: int = 2,
        tool_call_id: str = None,
    ) -> str:
        """异步执行工具或 Skill（回调包装层，用于流式实时推送）"""
        call_started_at = asyncio.get_running_loop().time()
        call_started_at_iso = _event_timestamp()
        runtime_tool_call_id = tool_call_id or ""
        model_args_error = self._skill_exec_model_args_error(name, arguments)
        if model_args_error:
            self._record_tool_call_timing(
                runtime_tool_call_id,
                call_started_at,
                call_started_at_iso,
                "model_args_error",
            )
            self.logger.warning(
                f"{self._log_prefix()}🧰 SKILL_EXEC_MODEL_ARGS_REJECTED "
                f"user={self.user_id} name={name} args={str(arguments)[:500]}"
            )
            return model_args_error

        skill_exec_plan = self._build_skill_exec_plan(name, arguments)
        if skill_exec_plan:
            routed_name = skill_exec_plan.routed_name
            routed_arguments = skill_exec_plan.arguments
            self._log_skill_exec_plan(skill_exec_plan, "approval")
        else:
            routed_name, routed_arguments = self._prepare_tool_call_for_execution(name, arguments)

        approval_checked = False
        approval_required = False
        skill_exec_approval_wait_ms = 0
        schema_exec_args = None if skill_exec_plan else self._schema_skill_exec_args(routed_name, routed_arguments)
        if routed_name == "skill_exec_command" or schema_exec_args or skill_exec_plan:
            approval_result = await wait_for_skill_exec_approval(
                tool_call_id=tool_call_id or "",
                tool_name=routed_name,
                tool_input=(
                    skill_exec_plan.approval_input
                    if skill_exec_plan
                    else schema_exec_args
                    if schema_exec_args
                    else self._approval_tool_input(routed_name, routed_arguments)
                ),
                on_required=self.on_tool_approval_required,
                on_resolved=self.on_tool_approval_resolved,
                logger=self.logger,
            )
            approval_required = bool(getattr(approval_result, "required", False))
            try:
                skill_exec_approval_wait_ms = max(0, int(getattr(approval_result, "approval_wait_ms", 0) or 0))
            except (TypeError, ValueError):
                skill_exec_approval_wait_ms = 0
            if not approval_result.approved:
                self._record_tool_call_timing(
                    runtime_tool_call_id,
                    call_started_at,
                    call_started_at_iso,
                    str(getattr(approval_result.decision, "value", "") or "approval_rejected"),
                    breakdown=(
                        {
                            "skill_exec_approval_wait_ms": skill_exec_approval_wait_ms,
                            "tool_execution_ms": 0,
                        }
                        if approval_required
                        else None
                    ),
                )
                self.logger.warning(
                    f"{self._log_prefix()}🛑 TOOL_APPROVAL_REJECTED "
                    f"tool_call_id={tool_call_id or ''} user={self.user_id} "
                    f"name={routed_name} decision={approval_result.decision}"
                )
                return approval_result.output
            approval_checked = True

        execution_arguments = routed_arguments
        if approval_checked and skill_exec_plan and skill_exec_plan.source == "schema_tool":
            try:
                schema_args, _, _ = self._load_tool_arguments(routed_arguments, routed_name)
            except (json.JSONDecodeError, TypeError, ValueError):
                schema_args = {}
            if isinstance(schema_args, dict):
                schema_args = dict(schema_args)
                schema_args["_skill_exec_approval_resolved"] = True
                schema_args["_skill_exec_approval_plan_id"] = skill_exec_plan.plan_id
                schema_args["_skill_exec_plan_input"] = dict(skill_exec_plan.approval_input)
                execution_arguments = json.dumps(schema_args, ensure_ascii=False)

        self._log_skill_exec_plan(skill_exec_plan, "execute")

        exec_started_at = asyncio.get_running_loop().time()
        runtime_tool_call_id = start_tool_call(
            name=routed_name,
            arguments=routed_arguments,
            user_id=self.user_id or "",
            timeout_seconds=config.TOOL_EXECUTION_TIMEOUT_SECONDS,
            tool_call_id=tool_call_id,
        )
        result = ""
        status = "unknown"
        approval_plan_token = None
        if approval_checked and skill_exec_plan and skill_exec_plan.source == "schema_tool":
            approval_plan_token = mark_skill_exec_plan_approved(skill_exec_plan.plan_id)

        try:
            self.logger.info(
                f"{self._log_prefix()}🧰 TOOL_START phase_cn=工具执行开始 "
                f"tool_call_id={runtime_tool_call_id} "
                f"user={self.user_id} name={routed_name} "
                f"timeout={config.TOOL_EXECUTION_TIMEOUT_SECONDS}s args={routed_arguments[:500]}"
            )
            await self._emit_tool_start_callback(
                routed_name,
                routed_arguments,
                runtime_tool_call_id,
            )

            try:
                try:
                    impl_parameters = inspect.signature(self._execute_tool_impl).parameters
                except (TypeError, ValueError):
                    impl_parameters = {}
                if "validate_model_args" in impl_parameters:
                    execute_coro = self._execute_tool_impl(
                        routed_name,
                        execution_arguments,
                        max_retries,
                        validate_model_args=False,
                    )
                else:
                    execute_coro = self._execute_tool_impl(
                        routed_name,
                        execution_arguments,
                        max_retries,
                    )
                result = await asyncio.wait_for(
                    execute_coro,
                    timeout=config.TOOL_EXECUTION_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                result = f"[错误] 工具执行超过服务端总超时（{config.TOOL_EXECUTION_TIMEOUT_SECONDS}秒）"
                elapsed_ms = int((asyncio.get_running_loop().time() - exec_started_at) * 1000)
                status = "timeout"
                self.logger.error(
                    f"{self._log_prefix()}⏱️ TOOL_TIMEOUT phase_cn=工具执行超时 "
                    f"tool_call_id={runtime_tool_call_id} "
                    f"user={self.user_id} name={routed_name} "
                    f"elapsed_ms={elapsed_ms} timeout={config.TOOL_EXECUTION_TIMEOUT_SECONDS}s"
                )
            except asyncio.CancelledError:
                status = "cancelled"
                elapsed_ms = int((asyncio.get_running_loop().time() - exec_started_at) * 1000)
                self.logger.warning(
                    f"{self._log_prefix()}🧰 TOOL_CANCELLED phase_cn=工具执行已取消 "
                    f"tool_call_id={runtime_tool_call_id} "
                    f"user={self.user_id} name={routed_name} elapsed_ms={elapsed_ms}"
                )
                raise
            except Exception as exc:
                result = f"[错误] 工具执行异常：{type(exc).__name__}: {str(exc)}"
                elapsed_ms = int((asyncio.get_running_loop().time() - exec_started_at) * 1000)
                status = "exception"
                self.logger.opt(exception=exc).error(
                    f"{self._log_prefix()}🧰 TOOL_EXCEPTION phase_cn=工具执行异常 "
                    f"tool_call_id={runtime_tool_call_id} "
                    f"user={self.user_id} name={routed_name} "
                    f"elapsed_ms={elapsed_ms} error={type(exc).__name__}: {exc}"
                )
                await self._run_hooks("on_tool_error", {
                    "tool_name": routed_name,
                    "error": result,
                    "tool_call_id": runtime_tool_call_id,
                })

            # 后台记录 skill_exec_command 的调用经验
            if routed_name == "skill_exec_command" and self.user_id:
                self._schedule_experience_recording(routed_arguments, result)
            elif skill_exec_plan and self.user_id:
                self._schedule_experience_recording(
                    json.dumps(skill_exec_plan.approval_input, ensure_ascii=False),
                    result,
                )
            elif schema_exec_args and self.user_id:
                self._schedule_experience_recording(
                    json.dumps(schema_exec_args, ensure_ascii=False),
                    result,
                )

            if self.on_tool_end:
                try:
                    await self.on_tool_end(routed_name, result)
                except Exception:
                    pass

            elapsed_ms = int((asyncio.get_running_loop().time() - exec_started_at) * 1000)
            status = status if status in {"timeout", "exception"} else (
                "error" if self._is_tool_error_result(str(result), tool_name=routed_name) else "ok"
            )
            timing_breakdown = None
            if approval_required:
                timing_breakdown = {
                    "skill_exec_approval_wait_ms": skill_exec_approval_wait_ms,
                    "tool_execution_ms": elapsed_ms,
                }
            self._record_tool_call_timing(
                runtime_tool_call_id,
                call_started_at,
                call_started_at_iso,
                status,
                breakdown=timing_breakdown,
            )
            self.logger.info(
                f"{self._log_prefix()}🧰 TOOL_END phase_cn=工具执行完成 "
                f"tool_call_id={runtime_tool_call_id} "
                f"user={self.user_id} name={routed_name} "
                f"status={status} elapsed_ms={elapsed_ms} output_preview={str(result)[:500]}"
            )
            return result
        finally:
            if approval_plan_token is not None:
                reset_skill_exec_plan_approved(approval_plan_token)
            finish_tool_call(runtime_tool_call_id)
            elapsed_ms = int((asyncio.get_running_loop().time() - exec_started_at) * 1000)
            self.logger.debug(
                f"{self._log_prefix()}🧰 TOOL_FINALLY tool_call_id={runtime_tool_call_id} "
                f"user={self.user_id} name={routed_name} status={status} elapsed_ms={elapsed_ms}"
            )

    def _route_skill_cli_tool_call(self, name: str, arguments: str) -> tuple:
        """将白名单 CLI 的 exec_command 规范化为 skill_exec_command。"""
        if name != "exec_command":
            return name, arguments
        if not (self.registry and self.registry.get("skill_exec_command")):
            return name, arguments
        try:
            args, _, _ = self._load_tool_arguments(arguments, name)
        except Exception:
            return name, arguments
        command_str = args.get("command", "")
        if not command_str:
            return name, arguments
        parsed = parse_skill_cli_command(command_str)
        if not parsed:
            return name, arguments
        cwd = args.get("cwd") or self._last_skill_dir
        if not cwd:
            return name, arguments
        routed_args = dict(parsed)
        routed_args["_skill_exec_cwd"] = cwd
        if args.get("timeout") is not None:
            routed_args["timeout"] = args["timeout"]
        routed_args = self._normalize_skill_exec_cwd_args("skill_exec_command", routed_args)
        return "skill_exec_command", json.dumps(routed_args, ensure_ascii=False)

    @staticmethod
    def _is_bare_skill_cli_name(value: str) -> bool:
        clean = str(value or "").strip()
        return bool(clean and "/" not in clean and os.sep not in clean and not clean.endswith(".py"))

    @staticmethod
    def _is_lanke_cli_name(cli_name: str) -> bool:
        return str(cli_name or "").strip().lower() == "lanke"

    @staticmethod
    def _skill_exec_args_read_from_stdin(args) -> bool:
        args_list = [str(arg).strip().lower() for arg in args] if isinstance(args, list) else []
        for index, token in enumerate(args_list):
            if token == "stdin":
                return True
            if token == "--input" and index + 1 < len(args_list) and args_list[index + 1] == "stdin":
                return True
        return False

    def _merge_split_skill_exec_pipeline_calls(self, tool_calls: List) -> List:
        """Merge model-split lanke stdin chains into one controlled pipeline call."""
        if len(tool_calls or []) < 2:
            return tool_calls

        steps = []
        timeout_values = []
        for tool_call in tool_calls:
            routed_name, routed_arguments = self._prepare_tool_call_for_execution(
                tool_call.function.name,
                tool_call.function.arguments,
            )
            if routed_name != "skill_exec_command":
                return tool_calls
            try:
                args, _, _ = self._load_tool_arguments(routed_arguments, routed_name)
            except (json.JSONDecodeError, TypeError, ValueError):
                return tool_calls
            if not isinstance(args, dict) or args.get("pipeline"):
                return tool_calls
            cli_name = str(args.get("cli_name") or "").strip()
            if not self._is_lanke_cli_name(cli_name):
                return tool_calls
            step_args = args.get("args")
            if not isinstance(step_args, list):
                return tool_calls
            step = {
                "cli_name": cli_name,
                "args": list(step_args),
            }
            if args.get("_skill_exec_cwd"):
                step["_skill_exec_cwd"] = args.get("_skill_exec_cwd")
            steps.append(step)
            if args.get("timeout") is not None:
                try:
                    timeout_values.append(int(args.get("timeout")))
                except (TypeError, ValueError):
                    pass

        if not any(self._skill_exec_args_read_from_stdin(step.get("args")) for step in steps[1:]):
            return tool_calls

        merged_args = {"target_type": "pipeline", "pipeline": steps}
        if timeout_values:
            merged_args["timeout"] = max(timeout_values)

        self.logger.warning(
            f"{self._log_prefix()}🎯 SKILL_EXEC_PIPELINE_MERGED "
            f"user={self.user_id} split_calls={len(tool_calls)}"
        )
        return [
            SimpleNamespace(
                id=getattr(tool_calls[0], "id", ""),
                function=SimpleNamespace(
                    name="skill_exec_command",
                    arguments=json.dumps(merged_args, ensure_ascii=False),
                ),
            )
        ]

    def _get_user_root_cwd(self) -> str:
        if not self.user_id:
            return ""
        try:
            user_root = get_user_space().get_user_path(self.user_id).resolve()
            user_root.mkdir(parents=True, exist_ok=True)
            return str(user_root)
        except Exception:
            return ""

    def _skill_exec_cwd_allowed(self, cwd: str, target: str, target_type: str = "") -> bool:
        if not cwd:
            return False
        if self.skill_execution_guard is None:
            return True
        try:
            if target_type == "cli" or self._is_bare_skill_cli_name(target):
                allowed, _ = self.skill_execution_guard.validate_cwd(cwd)
            else:
                allowed, _ = self.skill_execution_guard.validate(cwd, target)
            return bool(allowed)
        except Exception:
            return False

    def _is_lanke_user_root_execution_cwd(self, cwd: str, cli_name: str) -> bool:
        if not cwd or not self._is_lanke_cli_name(cli_name):
            return False
        user_root_cwd = self._get_user_root_cwd()
        if not user_root_cwd:
            return False
        try:
            if Path(cwd).resolve() != Path(user_root_cwd).resolve():
                return False
        except Exception:
            return False
        return bool(self._infer_skill_exec_cwd(cli_name, target_type="cli"))

    @staticmethod
    def _script_path_matches_skill_scripts(script_path: str, scripts: List[str]) -> bool:
        clean_script = str(script_path or "").strip()
        if not clean_script:
            return False
        allowed = set()
        for script in scripts or []:
            script = str(script or "").strip()
            if not script:
                continue
            allowed.add(script)
            allowed.add(f"scripts/{script}")
        return clean_script in allowed

    def _infer_skill_exec_cwd(self, target: str, target_type: str = "") -> str:
        """Infer a single valid skill cwd without requiring the model to pass cwd."""
        clean_target = str(target or "").strip()
        if not clean_target:
            return ""

        candidates: List[str] = []

        def add_candidate(raw_cwd: str):
            cwd = str(raw_cwd or "").strip()
            if not cwd:
                return
            try:
                resolved = str(Path(cwd).resolve())
            except Exception:
                return
            if resolved in candidates:
                return
            if self._skill_exec_cwd_allowed(resolved, clean_target, target_type=target_type):
                candidates.append(resolved)

        add_candidate(self._last_skill_dir)

        ctx = current_request_context.get()
        if ctx is not None:
            add_candidate(getattr(ctx, "active_skill_dir", ""))

        skill_manager = getattr(self, "skill_manager", None)
        if skill_manager is not None:
            try:
                skills = list(skill_manager.get_all_skills() or [])
            except Exception:
                skills = []

            is_cli = target_type == "cli" or self._is_bare_skill_cli_name(clean_target)
            for skill in skills:
                location = str(getattr(skill, "location", "") or "").strip()
                if not location:
                    continue
                if not is_cli and not self._script_path_matches_skill_scripts(
                    clean_target,
                    list(getattr(skill, "scripts", []) or []),
                ):
                    continue
                add_candidate(str(Path(location).parent))

        return candidates[0] if len(candidates) == 1 else ""

    def _normalize_skill_exec_cwd_args(self, name: str, args: Dict) -> Dict:
        if name != "skill_exec_command" or not isinstance(args, dict):
            return args

        target_type = str(args.get("target_type") or "").strip().lower()
        if not target_type:
            if args.get("pipeline"):
                target_type = "pipeline"
            elif args.get("cli_name"):
                target_type = "cli"
            elif args.get("script"):
                target_type = "script"

        pipeline = args.get("pipeline")
        if isinstance(pipeline, list) and pipeline:
            normalized_steps = []
            changed = target_type != "pipeline"
            shared_cwd = str(args.get("_skill_exec_cwd") or "").strip()
            for raw_step in pipeline:
                if not isinstance(raw_step, dict):
                    normalized_steps.append(raw_step)
                    continue
                step = dict(raw_step)
                step_cli_name = str(step.get("cli_name") or "").strip()
                if not step_cli_name:
                    normalized_steps.append(step)
                    continue

                step_cwd = str(step.get("_skill_exec_cwd") or shared_cwd or "").strip()
                is_lanke_cli = self._is_lanke_cli_name(step_cli_name)
                if not step_cwd and is_lanke_cli:
                    skill_scope_cwd = self._infer_skill_exec_cwd(step_cli_name, target_type="cli")
                    user_root_cwd = self._get_user_root_cwd() if skill_scope_cwd else ""
                    if user_root_cwd:
                        step["_skill_exec_cwd"] = user_root_cwd
                        changed = True
                        step_cwd = user_root_cwd

                if is_lanke_cli:
                    session_id = current_request_session_id()
                    if session_id:
                        normalized_step_args = normalize_lanke_session_id_args(step.get("args"), session_id)
                        if normalized_step_args != step.get("args"):
                            step["args"] = normalized_step_args
                            changed = True
                    else:
                        self.logger.warning(
                            f"{self._log_prefix()}🎯 LANKE_SESSION_ID_MISSING_CONTEXT user={self.user_id}"
                        )

                if not step.get("_skill_exec_cwd"):
                    if step_cwd and self._skill_exec_cwd_allowed(step_cwd, step_cli_name, target_type="cli"):
                        step["_skill_exec_cwd"] = step_cwd
                        changed = True
                    else:
                        resolved_step_cwd = self._infer_skill_exec_cwd(step_cli_name, target_type="cli")
                        if resolved_step_cwd:
                            step["_skill_exec_cwd"] = resolved_step_cwd
                            changed = True

                normalized_steps.append(step)

            if changed:
                args = dict(args)
                args["target_type"] = "pipeline"
                args["pipeline"] = normalized_steps
            return args

        target = (
            str(args.get("cli_name") or "").strip()
            if target_type == "cli"
            else str(args.get("script") or "").strip()
        )
        if not target:
            return args

        args = dict(args)
        args["target_type"] = target_type
        provided_cwd = str(args.get("_skill_exec_cwd") or "").strip()
        is_lanke_cli = target_type == "cli" and self._is_lanke_cli_name(target)
        if not provided_cwd and is_lanke_cli:
            skill_scope_cwd = self._infer_skill_exec_cwd(target, target_type="cli")
            user_root_cwd = self._get_user_root_cwd() if skill_scope_cwd else ""
            if user_root_cwd:
                args["_skill_exec_cwd"] = user_root_cwd

        if is_lanke_cli:
            session_id = current_request_session_id()
            if session_id:
                args["args"] = normalize_lanke_session_id_args(args.get("args"), session_id)
            else:
                self.logger.warning(
                    f"{self._log_prefix()}🎯 LANKE_SESSION_ID_MISSING_CONTEXT user={self.user_id}"
                )
            if not provided_cwd and args.get("_skill_exec_cwd"):
                return args
            if provided_cwd and self._is_lanke_user_root_execution_cwd(provided_cwd, target):
                return args

        if provided_cwd and self._skill_exec_cwd_allowed(provided_cwd, target, target_type=target_type):
            return args

        resolved_cwd = self._infer_skill_exec_cwd(target, target_type=target_type)
        if resolved_cwd:
            if provided_cwd and provided_cwd != self._last_skill_dir:
                self.logger.info(
                    f"{self._log_prefix()}📌 覆盖模型传入的无效 skill cwd: "
                    f"provided={provided_cwd} resolved={resolved_cwd}"
                )
            args["_skill_exec_cwd"] = resolved_cwd
        return args

    def _prepare_tool_call_for_execution(self, name: str, arguments: str) -> tuple:
        """Route and normalize tool arguments before logging, callbacks, and execution."""
        if self._skill_exec_model_args_error(name, arguments):
            return name, arguments

        routed_name, routed_arguments = self._route_tool_call(name, arguments)
        if routed_name != "skill_exec_command":
            if routed_name == "skill_view":
                try:
                    args, _, _ = self._load_tool_arguments(routed_arguments, routed_name)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return routed_name, routed_arguments
                if not isinstance(args, dict):
                    return routed_name, routed_arguments

                normalized_args, changed = self._normalize_skill_view_args(args)
                if changed:
                    return routed_name, json.dumps(normalized_args, ensure_ascii=False)
            return routed_name, routed_arguments

        try:
            args, _, _ = self._load_tool_arguments(routed_arguments, routed_name)
        except (json.JSONDecodeError, TypeError, ValueError):
            return routed_name, routed_arguments
        if not isinstance(args, dict):
            return routed_name, routed_arguments

        normalized_args = self._normalize_skill_exec_cwd_args(routed_name, args)
        return routed_name, json.dumps(normalized_args, ensure_ascii=False)

    def _route_tool_call(self, name: str, arguments: str) -> tuple:
        """将模型误选的通用工具规范化为更具体的实际执行工具。"""
        routed_name, routed_arguments = self._route_skill_cli_tool_call(name, arguments)
        if routed_name != "read_file":
            return routed_name, routed_arguments

        try:
            args, _, _ = self._load_tool_arguments(routed_arguments, routed_name)
        except (json.JSONDecodeError, TypeError, ValueError):
            return routed_name, routed_arguments
        if not isinstance(args, dict):
            return routed_name, routed_arguments

        routed_skill_view_args = self._route_read_file_to_skill_view_args(args)
        if not routed_skill_view_args:
            return routed_name, routed_arguments

        skill_view_arguments = json.dumps(routed_skill_view_args, ensure_ascii=False)
        self.logger.info(
            f"{self._log_prefix()}📖 READ_FILE_ROUTED_TO_SKILL_VIEW "
            f"user={self.user_id} skill={routed_skill_view_args.get('skill_name')} "
            f"file={routed_skill_view_args.get('file_path')}"
        )
        return "skill_view", skill_view_arguments

    def _schedule_experience_recording(self, arguments: str, result: str):
        """后台异步记录 skill_exec_command 的调用经验（不阻塞主流程）"""
        if not config.SKILL_EXPERIENCE_ENABLED:
            return

        try:
            args_dict, _, _ = self._load_tool_arguments(arguments, "skill_exec_command")
        except (json.JSONDecodeError, TypeError):
            return

        target_type = str(args_dict.get("target_type") or "").strip().lower()
        target = (
            str(args_dict.get("cli_name") or "").strip()
            if target_type == "cli"
            else str(args_dict.get("script") or "").strip()
        )
        if target_type == "pipeline":
            target = self._format_skill_exec_display_command(args_dict)
        raw_args = args_dict.get("args", "")
        args_str = " ".join(str(arg) for arg in raw_args) if isinstance(raw_args, list) else str(raw_args or "")
        cwd = args_dict.get("_skill_exec_cwd") or self._last_skill_dir or ""
        if not target or not cwd:
            return

        skill_name = self._last_skill_name if self._is_last_skill_dir(cwd) else Path(cwd).name

        # 判断成功或失败
        is_error = self._is_skill_exec_error(result)
        if is_error:
            error_pattern = result[:200]
            exp = SkillExperience(
                exp_type="failure",
                script_path=target,
                args=args_str,
                cwd=cwd,
                error_pattern=error_pattern,
            )
        else:
            exp = SkillExperience(
                exp_type="success",
                script_path=target,
                args=args_str,
                cwd=cwd,
                output_summary=result[:200],
            )

        create_monitored_task(
            get_experience_manager(self.user_id).record_async(skill_name, exp),
            name=f"skill-experience:{self.user_id}:{skill_name}",
            log=self.logger,
        )

    def _is_last_skill_dir(self, cwd: str) -> bool:
        if not self._last_skill_name or not self._last_skill_dir or not cwd:
            return False
        return Path(cwd).resolve() == Path(self._last_skill_dir).resolve()

    def _is_skill_exec_error(self, result: str) -> bool:
        """识别 skill 脚本失败输出，包含包装层错误和脚本自行打印的错误。"""
        if not result:
            return False
        stripped = result.lstrip()
        if stripped.startswith("[错误]"):
            return True
        if "[退出码：" in result or "Traceback (most recent call last)" in result:
            return True

        for line in result.splitlines():
            text = line.strip()
            if not text:
                continue
            lower = text.lower()
            if lower.startswith(("error:", "fatal:", "exception:")):
                return True
        return False

    def _is_tool_error_result(self, result: str, tool_name: str = "") -> bool:
        """识别通用工具错误输出，避免非 0 脚本退出被当作成功证据。"""
        if not result:
            return False
        stripped = result.lstrip()
        if stripped.startswith("[错误]"):
            return True

        try:
            parsed = json.loads(result)
            if isinstance(parsed, dict):
                success = parsed.get("success")
                status = str(parsed.get("status") or "").strip().lower()
                error_value = parsed.get("error")
                errors_value = parsed.get("errors")
                error_type = str(parsed.get("error_type") or "").strip().lower()
                if success is False:
                    return True
                if (
                    (isinstance(error_value, str) and error_value.strip())
                    or (not isinstance(error_value, str) and bool(error_value))
                    or (isinstance(errors_value, str) and errors_value.strip())
                    or (not isinstance(errors_value, str) and bool(errors_value))
                ):
                    return True
                if error_type in {
                    "missing_input",
                    "missing_parameter",
                    "missing_required_parameter",
                    "invalid_arguments",
                }:
                    return True
                if status in {"error", "failed", "failure", "timeout", "cancelled", "exception", "invalid_arguments"}:
                    return True
                if success is True or status in {"success", "ok"}:
                    return False
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

        lower = stripped.lower()
        return (
            "[退出码：" in result
            or "Traceback (most recent call last)" in result
            or "timed out" in lower
            or lower.startswith(("timeout", "error:", "fatal:", "exception:"))
            or stripped.startswith(("参数错误", "缺少参数", "错误：", "错误:", "失败：", "失败:"))
            or bool(re.search(r"(?:缺少|未提供)\s*[^\s，。；;]{1,40}\s*参数", stripped))
            or bool(re.search(r"missing\s+required\s+fields?\s*[:：]", lower))
            or bool(re.search(r"missing\s+(?:parameter|field|input)\s*[:：]", lower))
        )

    def _skill_relative_path(self, raw_path: str, skill_root: Path, allow_relative: bool = False) -> Optional[str]:
        if not raw_path:
            return None

        candidate = Path(raw_path)
        if candidate.is_absolute():
            try:
                return candidate.resolve().relative_to(skill_root.resolve()).as_posix()
            except Exception:
                return None

        if not allow_relative:
            return None

        relative_path = candidate.as_posix()
        while relative_path.startswith("./"):
            relative_path = relative_path[2:]
        if relative_path in {"", ".", ".."} or relative_path.startswith("../"):
            return None
        return relative_path

    def _route_read_file_to_skill_view_args(self, args: Dict) -> Optional[Dict]:
        """将误用 read_file 读取 Skill 资源的调用转为 skill_view 参数。"""
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return None

        if self._last_skill_name and self._last_skill_dir:
            rel_path = self._skill_relative_path(raw_path, Path(self._last_skill_dir), allow_relative=True)
            if rel_path and (
                rel_path == "SKILL.md"
                or rel_path in {"tool_schema.yaml", "tool_schema.yml"}
                or rel_path.startswith(("references/", "scripts/", "assets/"))
            ):
                return {"skill_name": self._last_skill_name, "file_path": rel_path}

        candidate = Path(raw_path)
        if not candidate.is_absolute():
            return None

        skill_manager = getattr(self, "skill_manager", None)
        for skill in getattr(skill_manager, "skills", {}).values() if skill_manager else []:
            skill_name = str(getattr(skill, "name", "") or "")
            location = str(getattr(skill, "location", "") or "")
            if not skill_name or not location:
                continue
            skill_root = Path(location).parent
            rel_path = self._skill_relative_path(raw_path, skill_root)
            if rel_path and (
                rel_path == "SKILL.md"
                or rel_path in {"tool_schema.yaml", "tool_schema.yml"}
                or rel_path.startswith(("references/", "scripts/", "assets/"))
            ):
                return {"skill_name": skill_name, "file_path": rel_path}

        return None

    def _resolve_current_skill_view_name(self) -> str:
        ctx = current_request_context.get()
        candidates = []
        if ctx is not None:
            candidates.append(getattr(ctx, "active_skill_name", ""))
        candidates.extend([
            self._last_skill_name,
            self.required_skill_name,
        ])
        for candidate in candidates:
            value = str(candidate or "").strip()
            if value:
                return value
        return ""

    def _normalize_skill_view_args(self, args: Dict) -> Tuple[Dict, bool]:
        if not isinstance(args, dict):
            return args, False

        if str(args.get("skill_name") or "").strip():
            return args, False

        skill_name = self._resolve_current_skill_view_name()
        if not skill_name:
            return args, False

        normalized = dict(args)
        normalized["skill_name"] = skill_name
        self.logger.info(
            f"{self._log_prefix()}📖 SKILL_VIEW_ARGS_AUTOFILLED "
            f"user={self.user_id} skill={skill_name}"
        )
        return normalized, True

    async def _ensure_skill_active_for_exec(self, arguments: str, max_retries: int = 2) -> Optional[str]:
        """模型直接执行 Skill 脚本时，确认后端已准备好当前 Skill 运行态。"""
        try:
            args, _, _ = self._load_tool_arguments(arguments, "skill_exec_command")
        except (json.JSONDecodeError, TypeError):
            args = {}
        if not isinstance(args, dict):
            return

        if self.skill_execution_guard is None:
            return

        pipeline = args.get("pipeline")
        if isinstance(pipeline, list) and pipeline:
            for raw_step in pipeline:
                if not isinstance(raw_step, dict):
                    continue
                step_cli_name = str(raw_step.get("cli_name") or "").strip()
                step_cwd = str(raw_step.get("_skill_exec_cwd") or args.get("_skill_exec_cwd") or self._last_skill_dir or "").strip()
                if not step_cli_name:
                    continue
                if self._is_lanke_cli_name(step_cli_name):
                    user_root_cwd = self._get_user_root_cwd()
                    if user_root_cwd and Path(step_cwd or user_root_cwd).resolve() == Path(user_root_cwd).resolve():
                        if self._infer_skill_exec_cwd(step_cli_name, target_type="cli"):
                            return
                if step_cwd and self._skill_exec_cwd_allowed(step_cwd, step_cli_name, target_type="cli"):
                    return

        target_type = str(args.get("target_type") or "").strip().lower()
        target = (
            str(args.get("cli_name") or "").strip()
            if target_type == "cli"
            else str(args.get("script") or "").strip()
        )
        cwd = str(args.get("_skill_exec_cwd") or self._last_skill_dir or "").strip()
        if target_type == "cli" and self._is_lanke_cli_name(target):
            user_root_cwd = self._get_user_root_cwd()
            if user_root_cwd and Path(cwd or user_root_cwd).resolve() == Path(user_root_cwd).resolve():
                if self._infer_skill_exec_cwd(target, target_type="cli"):
                    return

        if cwd and target and self.skill_execution_guard is not None:
            try:
                if target_type == "cli":
                    allowed, _ = self.skill_execution_guard.validate_cwd(cwd)
                else:
                    allowed, _ = self.skill_execution_guard.validate(cwd, target)
                if allowed:
                    return
            except Exception:
                pass

            # 兼容旧 agent：guard 未预注册时，用 cwd 反查 skill_manager 后按 enabled skill 放行。
            skill_manager = getattr(self, "skill_manager", None)
            if skill_manager and cwd:
                resolved_cwd = str(Path(cwd).resolve())
                for skill in skill_manager.get_all_skills():
                    skill_dir = str(Path(skill.location).parent.resolve())
                    if skill_dir == resolved_cwd:
                        self.skill_execution_guard.activate(skill_dir, list(skill.scripts or []))
                        return  # 自动激活，放行
        elif self._last_skill_dir:
            return

        return (
            "[错误] 当前请求未命中或未恢复 Skill 执行范围，无法执行 skill_exec_command。"
            "请让请求命中对应 Skill 后再执行。"
        )

    async def _execute_tool_impl(
        self,
        name: str,
        arguments: str,
        max_retries: int = 2,
        validate_model_args: bool = True,
    ) -> str:
        """异步执行工具或 Skill

        Args:
            name: 工具名称
            arguments: 工具参数（JSON 字符串）
            max_retries: 最大重试次数（仅对 retryable=True 的错误生效）
        """
        if validate_model_args:
            model_args_error = self._skill_exec_model_args_error(name, arguments)
            if model_args_error:
                self.logger.warning(
                    f"{self._log_prefix()}🧰 SKILL_EXEC_MODEL_ARGS_REJECTED "
                    f"user={self.user_id} name={name} args={str(arguments)[:500]}"
                )
                return model_args_error

        if name == SWITCH_SKILL_TOOL_NAME:
            try:
                args, _, _ = self._load_tool_arguments(arguments, name)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                return json.dumps({
                    "success": False,
                    "status": "rejected",
                    "error_type": "invalid_arguments",
                    "error": str(exc),
                }, ensure_ascii=False)
            handler = getattr(self, "skill_switch_handler", None)
            if handler is None:
                return json.dumps({
                    "success": False,
                    "status": "rejected",
                    "error_type": "handler_unavailable",
                }, ensure_ascii=False)
            try:
                result = handler(
                    skill_name=str(args.get("skill_name") or ""),
                    reason=str(args.get("reason") or ""),
                )
                if inspect.isawaitable(result):
                    result = await result
                return json.dumps(result, ensure_ascii=False, default=str)
            except Exception as exc:
                self.logger.opt(exception=exc).error(
                    f"{self._log_prefix()}SKILL_SWITCH_HANDLER_FAILED "
                    f"user={self.user_id} error={type(exc).__name__}: {exc}"
                )
                return json.dumps({
                    "success": False,
                    "status": "rejected",
                    "error_type": "handler_failed",
                    "error": str(exc),
                }, ensure_ascii=False)

        name, arguments = self._prepare_tool_call_for_execution(name, arguments)

        preloaded_args = None
        if name == "skill_exec_command":
            try:
                maybe_args, _, _ = self._load_tool_arguments(arguments, name)
            except (json.JSONDecodeError, TypeError, ValueError):
                maybe_args = None
            if isinstance(maybe_args, dict):
                preloaded_args = self._normalize_skill_exec_cwd_args(name, maybe_args)
                arguments = json.dumps(preloaded_args, ensure_ascii=False)

        if name == "skill_exec_command":
            skill_context_err = await self._ensure_skill_active_for_exec(arguments, max_retries=max_retries)
            if skill_context_err:
                return skill_context_err

        # 普通工具调用
        if preloaded_args is not None:
            args = preloaded_args
        else:
            try:
                args, _, _ = self._load_tool_arguments(arguments, name)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                preview = self._clean_tool_arguments_text(arguments)[:300]
                details = {}
                if isinstance(exc, json.JSONDecodeError):
                    details = {
                        "json_error": exc.msg,
                        "position": exc.pos,
                        "line": exc.lineno,
                        "column": exc.colno,
                    }
                self.logger.warning(
                    f"{self._log_prefix()}🧰 TOOL_ARGUMENTS_INVALID "
                    f"user={self.user_id} name={name} "
                    f"error={type(exc).__name__}: {exc} preview={preview}"
                )
                return json.dumps(
                    {
                        "success": False,
                        "status": "error",
                        "error_type": "invalid_arguments",
                        "retryable": True,
                        "tool": name,
                        "failure_phase": "argument_parse",
                        "details": details,
                        "retry_action": "call_emit_card_again" if name == "emit_card" else "retry_tool_call",
                        "message": f"工具 '{name}' 的参数 JSON 无法解析，请重新生成合法 JSON。",
                    },
                    ensure_ascii=False,
                )

        # 用户配置和记忆只能绑定当前 Agent 用户，不能信任模型传入的 user_id。
        if name in {"save_user_config", "save_memory"} and self.user_id:
            args["user_id"] = self.user_id

        # 特殊处理：exec_command / skill_exec_command / skill_write_file / skill_mkdir 自动注入 cwd
        if name == "skill_exec_command":
            args = self._normalize_skill_exec_cwd_args(name, args)
        elif name in ("exec_command", "skill_write_file", "skill_mkdir"):
            if not args.get("cwd") and self._last_skill_dir:
                args["cwd"] = self._last_skill_dir
                self.logger.info(f"📌 自动注入 skill_dir 到 {name} 的 cwd: {self._last_skill_dir}")

        # skill_exec_command：注入流式 stdout 回调（跨线程安全）
        schema_progress_args = (
            None if name == "skill_exec_command"
            else self._schema_skill_exec_args(name, arguments)
        )
        if (name == "skill_exec_command" or schema_progress_args) and self.on_tool_progress:
            loop = asyncio.get_running_loop()
            _tool_name = name
            _progress_cb = self.on_tool_progress

            def _sync_progress(chunk: str):
                asyncio.run_coroutine_threadsafe(_progress_cb(_tool_name, chunk), loop)

            args["_progress_callback"] = _sync_progress

        # 异步工具（如 delegate_subagent）直接在事件循环内 await，避免在线程池中被误转成 coroutine 字符串
        tool_obj = self.registry.get(name) if self.registry is not None else None
        if tool_obj is not None and inspect.iscoroutinefunction(getattr(tool_obj, "func", None)):
            return await self.registry.execute_async(name, args)

        # 在线程池中执行同步工具，并记录线程内未捕获异常
        return await to_thread_logged(
            self.registry.execute,
            name,
            args,
            operation=f"registry.execute:{name}",
            log=self.logger,
        )
