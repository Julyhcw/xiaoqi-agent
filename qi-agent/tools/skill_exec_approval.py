"""Approval gate for skill_exec_command before running local CLI."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import shlex
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import config
from core.approval_policy import get_approval_policy_provider
from core.request_context import current_request_context
from core.tool_approval import ApprovalDecision, PendingApproval, get_approval_service


@dataclass
class SkillExecApprovalResult:
    approved: bool
    output: str = ""
    pending: Optional[PendingApproval] = None
    decision: Optional[ApprovalDecision] = None
    required: bool = False
    approval_wait_ms: int = 0


async def _maybe_call(callback: Optional[Callable], *args):
    if callback is None:
        return
    try:
        result = callback(*args)
        if inspect.isawaitable(result):
            await result
    except Exception:
        return


def _elapsed_ms_since(started_at: Optional[float]) -> int:
    if started_at is None:
        return 0
    return max(0, int((time.monotonic() - started_at) * 1000))


def _safe_logger_call(logger, level: str, message: str) -> None:
    if logger is None:
        return
    try:
        getattr(logger, level)(message)
    except Exception:
        pass


def _approval_wait_ms_from_pending(pending: Optional[PendingApproval], fallback_ms: int = 0) -> int:
    if pending is not None:
        try:
            created_at = float(pending.created_at or 0)
            resolved_at = float(pending.resolved_at or 0)
        except (TypeError, ValueError):
            created_at = 0
            resolved_at = 0
        if created_at > 0 and resolved_at >= created_at:
            return max(0, int((resolved_at - created_at) * 1000))
    return max(0, int(fallback_ms or 0))


def _decision_output(decision: ApprovalDecision) -> str:
    if decision == ApprovalDecision.DENIED:
        return "[错误] 用户拒绝执行 skill_exec_command"
    if decision == ApprovalDecision.TIMEOUT:
        return "[错误] skill_exec_command 执行确认超时，未执行命令"
    return "[错误] skill_exec_command 未获得执行确认"


def _configured_lanke_command_groups() -> set:
    raw = getattr(config, "SKILL_EXEC_APPROVAL_LANKE_COMMAND_GROUPS", set())
    if isinstance(raw, str):
        values = raw.split(",")
    elif isinstance(raw, (set, list, tuple)):
        values = raw
    else:
        values = []
    return {
        str(item).strip().lower()
        for item in values
        if str(item).strip()
    }


def _normalize_args_list(args: Any) -> list:
    if args is None:
        return []
    if isinstance(args, (list, tuple)):
        return [str(item) for item in args]
    if isinstance(args, str):
        try:
            return shlex.split(args)
        except ValueError:
            return args.split()
    return [str(args)]


def _extract_lanke_command_group(tool_input: Dict[str, Any]) -> str:
    group, _subcommand = _extract_lanke_command_parts(tool_input)
    return group


def _extract_lanke_command_parts(tool_input: Dict[str, Any]) -> tuple[str, str]:
    args = _normalize_args_list((tool_input or {}).get("args"))
    skip_next = False
    parts = []
    for raw_token in args:
        token = str(raw_token or "").strip()
        if not token:
            continue
        if skip_next:
            skip_next = False
            continue
        if token == "--session_id":
            skip_next = True
            continue
        if token.startswith("--session_id="):
            continue
        if token.startswith("-"):
            continue
        parts.append(token.lower())
        if len(parts) >= 2:
            break
    group = parts[0] if parts else ""
    subcommand = parts[1] if len(parts) > 1 else "*"
    return group, subcommand


def _iter_lanke_tool_inputs(tool_input: Dict[str, Any]) -> list[Dict[str, Any]]:
    tool_input = tool_input or {}
    pipeline = tool_input.get("pipeline")
    if isinstance(pipeline, list) and pipeline:
        result = []
        for step in pipeline:
            if not isinstance(step, dict):
                continue
            if str(step.get("cli_name") or "").strip().lower() == "lanke":
                result.append({
                    "target_type": "cli",
                    "cli_name": "lanke",
                    "args": step.get("args"),
                })
        return result
    if (
        str(tool_input.get("target_type") or "").strip().lower() == "cli"
        and str(tool_input.get("cli_name") or "").strip().lower() == "lanke"
    ):
        return [tool_input]
    return []


def explain_skill_exec_approval_requirement(tool_input: Dict[str, Any]) -> tuple[bool, str]:
    lanke_inputs = _iter_lanke_tool_inputs(tool_input or {})
    if not lanke_inputs:
        if not getattr(config, "SKILL_EXEC_APPROVAL_ENABLED", False):
            return False, "approval_disabled"
        return False, "non_lanke_command"

    missing_group = False
    skip_reasons = []
    ctx = current_request_context.get()
    user_id = str(getattr(ctx, "user_id", "") or "").strip()
    for lanke_input in lanke_inputs:
        command_group, command_subcommand = _extract_lanke_command_parts(lanke_input)
        if not command_group:
            missing_group = True
            continue

        try:
            dynamic_result = get_approval_policy_provider().evaluate(
                user_id=user_id,
                group=command_group,
                subcommand=command_subcommand,
            )
        except Exception:
            dynamic_result = None
        if dynamic_result is not None:
            if dynamic_result.required:
                return True, dynamic_result.reason
            skip_reasons.append(dynamic_result.reason)
            continue

        if not getattr(config, "SKILL_EXEC_APPROVAL_ENABLED", False):
            skip_reasons.append("approval_disabled")
            continue
        configured_groups = _configured_lanke_command_groups()
        if command_group not in configured_groups:
            if not configured_groups:
                skip_reasons.append(f"lanke_group_whitelist_empty:{command_group}")
            else:
                skip_reasons.append(f"lanke_group_not_whitelisted:{command_group}")
            continue
        return True, f"matched_lanke_group:{command_group}"

    if skip_reasons:
        return False, "pipeline_" + "|".join(skip_reasons) if len(lanke_inputs) > 1 else skip_reasons[0]
    if missing_group:
        if getattr(config, "SKILL_EXEC_APPROVAL_ENABLED", False):
            return True, "unparseable_lanke_command_group"
        return False, "missing_lanke_command_group"
    return False, "non_lanke_command"


def _requires_skill_exec_approval(tool_input: Dict[str, Any]) -> bool:
    required, _ = explain_skill_exec_approval_requirement(tool_input)
    return required


async def wait_for_skill_exec_approval(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    on_required: Optional[Callable[[PendingApproval], Any]] = None,
    on_resolved: Optional[Callable[[PendingApproval, ApprovalDecision], Any]] = None,
    logger=None,
) -> SkillExecApprovalResult:
    """Pause skill_exec_command until the frontend approves it."""
    policy_started_at = time.monotonic()
    required, skip_reason = explain_skill_exec_approval_requirement(tool_input)
    _safe_logger_call(
        logger,
        "info",
        "APPROVAL_POLICY_CHECK "
        f"required={str(required).lower()} reason={skip_reason} "
        f"approval_policy_check_ms={_elapsed_ms_since(policy_started_at)}",
    )
    if not required:
        return SkillExecApprovalResult(approved=True, required=False)

    ctx = current_request_context.get()
    session_id = str(getattr(ctx, "session_id", "") or "")
    user_id = str(getattr(ctx, "user_id", "") or "").strip()
    trace_id = str(getattr(ctx, "trace_id", "") or "")
    fail_closed = bool(getattr(config, "SKILL_EXEC_APPROVAL_FAIL_CLOSED", True))

    if not session_id:
        _safe_logger_call(
            logger,
            "warning",
            "skill_exec approval requires session_id but request context is missing",
        )
        if fail_closed:
            return SkillExecApprovalResult(
                approved=False,
                output="[错误] 缺少 session_id，无法确认执行 skill_exec_command",
                decision=ApprovalDecision.DENIED,
                required=True,
            )
        return SkillExecApprovalResult(approved=True)

    if not user_id:
        _safe_logger_call(
            logger,
            "warning",
            "skill_exec approval requires user_id but request context is missing",
        )
        if fail_closed:
            return SkillExecApprovalResult(
                approved=False,
                output="[错误] 缺少 user_id，无法确认执行 skill_exec_command",
                decision=ApprovalDecision.DENIED,
                required=True,
            )
        return SkillExecApprovalResult(approved=True)

    timeout_seconds = float(getattr(config, "SKILL_EXEC_APPROVAL_TIMEOUT_SECONDS", 300))
    service = None
    pending = None
    approval_wait_started_at = None
    approval_wait_ms = 0

    async def _resolve_pending(decision: ApprovalDecision, reason: str):
        if service is None or pending is None:
            return
        with contextlib.suppress(Exception):
            resolved = await service.resolve_request(
                pending.request_id,
                decision,
                session_id=pending.session_id,
                user_id=pending.user_id,
                reason=reason,
            )
            if resolved is not None:
                await _maybe_call(on_resolved, resolved, decision)

    try:
        service = get_approval_service()
        pending = await service.create_pending(
            session_id=session_id,
            user_id=user_id,
            trace_id=trace_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_input=tool_input,
            timeout_seconds=timeout_seconds,
        )
        approval_wait_started_at = time.monotonic()
        await _maybe_call(on_required, pending)
        resolved_pending = await service.wait_for_request(
            pending.request_id,
            user_id=pending.user_id,
            timeout_seconds=timeout_seconds,
        )
        approval_wait_ms = _approval_wait_ms_from_pending(
            resolved_pending if resolved_pending is not None else pending,
            fallback_ms=_elapsed_ms_since(approval_wait_started_at),
        )
        if resolved_pending is not None:
            pending = resolved_pending
        decision = ApprovalDecision(str(pending.status))
        await _maybe_call(on_resolved, pending, decision)
    except asyncio.CancelledError:
        await _resolve_pending(ApprovalDecision.TIMEOUT, "approval wait cancelled")
        raise
    except Exception as exc:
        await _resolve_pending(ApprovalDecision.DENIED, "approval gate failed")
        _safe_logger_call(
            logger,
            "warning",
            f"skill_exec approval failed: {type(exc).__name__}: {exc}",
        )
        if fail_closed:
            return SkillExecApprovalResult(
                approved=False,
                output="[错误] skill_exec_command 执行确认失败，未执行命令",
                decision=ApprovalDecision.DENIED,
                required=True,
                approval_wait_ms=_elapsed_ms_since(approval_wait_started_at),
            )
        return SkillExecApprovalResult(approved=True)

    if decision == ApprovalDecision.APPROVED:
        return SkillExecApprovalResult(
            approved=True,
            pending=pending,
            decision=decision,
            required=True,
            approval_wait_ms=approval_wait_ms,
        )

    return SkillExecApprovalResult(
        approved=False,
        output=_decision_output(decision),
        pending=pending,
        decision=decision,
        required=True,
        approval_wait_ms=approval_wait_ms,
    )
