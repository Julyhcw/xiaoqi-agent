"""AgentLoop 共享常量、数据结构及计时/Token 统计辅助函数。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

def _event_timestamp() -> str:
    return datetime.now().isoformat()

def _empty_timing() -> Dict:
    return {"started_at": None, "ended_at": None, "elapsed_ms": 0}

def _timing(started_at: str = None, ended_at: str = None, elapsed_ms: int = 0) -> Dict:
    return {
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_ms": max(0, int(elapsed_ms or 0)),
    }

def _timing_breakdown(breakdown: Dict = None) -> Dict:
    if not isinstance(breakdown, dict):
        return {}
    result = {}
    for key, value in breakdown.items():
        try:
            result[str(key)] = max(0, int(value or 0))
        except (TypeError, ValueError):
            result[str(key)] = 0
    return result

def _llm_timing(
    total: Dict = None,
    thinking: Dict = None,
    content: Dict = None,
    breakdown: Dict = None,
) -> Dict:
    return {
        "total": dict(total or _empty_timing()),
        "thinking": dict(thinking or _empty_timing()),
        "content": dict(content or _empty_timing()),
        "breakdown": _timing_breakdown(breakdown),
    }

def _merge_timing_breakdown(timing: Dict = None, extra: Dict = None) -> Dict:
    result = dict(timing or {}) if isinstance(timing, dict) else {}
    breakdown = _timing_breakdown(result.get("breakdown"))
    for key, value in (extra or {}).items():
        try:
            breakdown[str(key)] = max(0, int(value or 0))
        except (TypeError, ValueError):
            breakdown[str(key)] = 0
    result["breakdown"] = breakdown
    return result

@dataclass
class ReasoningResult:
    message: object
    usage_info: Optional[Dict] = None
    thinking: str = ""
    text_tool_calls: List = field(default_factory=list)
    content: str = ""
    timing: Dict = field(default_factory=dict)

    @property
    def tool_calls(self) -> List:
        return list(getattr(self.message, "tool_calls", None) or self.text_tool_calls or [])

@dataclass
class AgentStep:
    step_id: int
    phase: str = ""
    tool_calls: List[Dict] = field(default_factory=list)
    tool_results: List[Dict] = field(default_factory=list)
    elapsed_ms: int = 0
    finish_reason: str = ""

@dataclass
class SkillExecPlan:
    plan_id: str
    source: str
    original_name: str
    routed_name: str
    arguments: str
    tool_input: Dict = field(default_factory=dict)
    approval_input: Dict = field(default_factory=dict)
    skill_name: str = ""
    skill_scope_dir: str = ""
    execution_cwd: str = ""
    display_command: str = ""

@dataclass(frozen=True)
class UserFacingFailure:
    category: str
    message: str
    retryable: bool = False
    debug_detail: str = ""

@dataclass(frozen=True)
class ToolFailureDisposition:
    """Runtime semantics for a failed tool result.

    The original tool result always remains in the model-visible tool history.
    This structure only controls whether the failure may be retried and which
    later success claims it can invalidate.
    """

    result: Dict
    reason: str
    category: str
    retryable: bool
    blocking_claims: Tuple[str, ...] = ()
    visible_to_agent: bool = True

USAGE_TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")

def _safe_token_int(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0

def _normalize_usage_info(usage_info: Optional[Dict]) -> Optional[Dict]:
    if not isinstance(usage_info, dict):
        return None
    input_tokens = _safe_token_int(usage_info.get("input_tokens"))
    output_tokens = _safe_token_int(usage_info.get("output_tokens"))
    total_tokens = _safe_token_int(usage_info.get("total_tokens"))
    if total_tokens == 0 and (input_tokens or output_tokens):
        total_tokens = input_tokens + output_tokens
    if not (input_tokens or output_tokens or total_tokens):
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }

def _estimate_tokens_from_text(text: str) -> int:
    if not text:
        return 0
    return int(len(text.encode("utf-8")) / 4 + 0.5)

def _estimate_stream_input_tokens(messages: List[Dict], system_prompt: str = "") -> int:
    payload = []
    if system_prompt:
        payload.append({"role": "system", "content": system_prompt})
    payload.extend(messages or [])
    try:
        text = json.dumps(payload, ensure_ascii=False, default=str)
    except Exception:
        text = str(payload)
    return _estimate_tokens_from_text(text)

def _stream_output_text_for_estimation(complete_event: Optional[Dict]) -> str:
    if not isinstance(complete_event, dict):
        return ""
    content = complete_event.get("content") or ""
    thinking = complete_event.get("thinking") or ""
    if content or thinking:
        return f"{thinking}\n{content}"
    tool_calls = complete_event.get("tool_calls") or []
    if tool_calls:
        try:
            return json.dumps(tool_calls, ensure_ascii=False, default=str)
        except Exception:
            return str(tool_calls)
    return ""

def _estimate_stream_usage(
    messages: List[Dict],
    system_prompt: str,
    complete_event: Optional[Dict],
) -> Optional[Dict]:
    input_tokens = _estimate_stream_input_tokens(messages, system_prompt)
    output_tokens = _estimate_tokens_from_text(_stream_output_text_for_estimation(complete_event))
    if not (input_tokens or output_tokens):
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }

def _merge_usage_source(current_source: str, next_source: str) -> str:
    current_source = current_source or "none"
    next_source = next_source or "none"
    if current_source == "none":
        return next_source
    if next_source == "none" or next_source == current_source:
        return current_source
    return "mixed"

def _add_usage_info(current: Optional[Dict], usage_info: Dict) -> Dict:
    current = _normalize_usage_info(current) or {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    normalized = _normalize_usage_info(usage_info) or {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    return {
        key: current.get(key, 0) + normalized.get(key, 0)
        for key in USAGE_TOKEN_FIELDS
    }

SKILL_META_INFO_TOOLS = {
    "skills_list",
    "skill_view",
}

SKILL_BUSINESS_EXECUTION_TOOLS = {
    "skill_exec_command",
}

SKILL_FILE_DOCUMENT_EVIDENCE_TOOLS = {
    "parse_document",
}

SYSTEM_INFO_TOOLS = {
    "get_current_datetime",
    "resolve_relative_date_range",
}

SKILL_EXEC_DEPENDENCY_TOOLS = {
    "skills_list",
    "skill_view",
    "read_file",
    "list_directory",
    "get_request_context",
}

GROUNDING_META_TOOLS = {
    "get_request_context",
    "update_plan",
    *SKILL_META_INFO_TOOLS,
}

SKILL_BUSINESS_EVIDENCE_TOOLS = (
    SKILL_BUSINESS_EXECUTION_TOOLS
    | SKILL_FILE_DOCUMENT_EVIDENCE_TOOLS
)

COMMON_TOOL_NAMES = {
    *SYSTEM_INFO_TOOLS,
    "exec_command",
    "read_file",
    "write_file",
    "list_directory",
    "delete_file",
    "http_request",
    "web_search",
    "save_user_config",
    "save_memory",
    "parse_phone_numbers",
    "parse_document",
    "skills_list",
    "skill_view",
    "skill_exec_command",
    "skill_write_file",
    "skill_mkdir",
    "update_plan",
    "delegate_subagent",
}

GROUNDING_POLICIES = {"off", "business_grounded", "strict"}
ACTIVE_TASK_CONTROL_RESPONSES = {
    "确认",
    "确定",
    "同意",
    "可以",
    "是",
    "是的",
    "好的",
    "好",
    "继续",
    "执行",
    "取消",
    "不确认",
    "不同意",
    "不用",
    "否",
    "不是",
    "yes",
    "no",
    "ok",
    "cancel",
}

