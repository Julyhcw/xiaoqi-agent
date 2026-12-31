"""
Tool result normalization.

Large tool outputs should not be injected into the next LLM request or SSE
event verbatim. This module converts tool output into a small inline preview
and, when appropriate, writes the full text to a server-managed artifact file.
"""
from __future__ import annotations

import re
import json
import uuid
from pathlib import Path
from typing import Dict

import config
from core.request_context import current_request_context
from core.logging_config import logger
from storage.user_space import get_user_space


_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _safe_name(value: str, fallback: str) -> str:
    text = _SAFE_NAME_RE.sub("_", str(value or "").strip()).strip("._")
    return text[:80] or fallback


def _preview(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    head = max(0, limit // 2)
    tail = max(0, limit - head)
    return f"{text[:head]}\n\n... [中间内容已省略] ...\n\n{text[-tail:]}"


def _artifact_root() -> Path:
    ctx = current_request_context.get()
    if ctx is not None and ctx.workspace_path:
        session_id = _safe_name(ctx.session_id, "session")
        # Keep the request-provided path unresolved until the centralized
        # workspace validator checks it.  Resolving here first would hide a
        # symlinked workspace root and could bless an external target.
        return Path(ctx.workspace_path).expanduser() / ".artifacts" / session_id

    # Fallback for unit tests or internal calls without request context.
    return Path(config.LOG_DIR).resolve() / "artifacts" / "no_context"


def _artifact_path(tool_name: str, tool_call_id: str) -> Path:
    safe_tool = _safe_name(tool_name, "tool")
    safe_call_id = _safe_name(tool_call_id, uuid.uuid4().hex[:12])
    return _artifact_root() / f"{safe_call_id}_{safe_tool}.txt"


def normalize_tool_result(
    *,
    tool_name: str,
    tool_call_id: str = "",
    result,
) -> Dict:
    """Normalize a tool result for LLM context, SSE, and session storage.

    Returns a dict that always contains:
    - output: inline text shown to the model/UI
    - llm_content: content for role=tool messages

    Small results intentionally keep the historical shape so existing callers
    that compare exact tool result dicts are not disturbed.
    """
    text = str(result)
    size_chars = len(text)
    size_bytes = len(text.encode("utf-8"))

    inline_limit = max(0, int(config.TOOL_RESULT_INLINE_MAX_CHARS))
    preview_limit = max(0, int(config.TOOL_RESULT_PREVIEW_CHARS))
    artifact_max_bytes = max(0, int(config.TOOL_RESULT_ARTIFACT_MAX_BYTES))

    if size_chars <= inline_limit:
        return {
            "output": text,
            "llm_content": text,
        }

    preview = _preview(text, preview_limit)
    base_metadata = {
        "truncated": True,
        "size_chars": size_chars,
        "size_bytes": size_bytes,
        "mime_type": "text/plain; charset=utf-8",
    }

    if artifact_max_bytes and size_bytes > artifact_max_bytes:
        output = (
            f"{preview}\n\n"
            "[工具结果过大，已超过服务端 artifact 写入上限；"
            "请让工具直接写入文件，或使用分页/过滤参数缩小输出。]"
        )
        return {
            **base_metadata,
            "artifact_error": "artifact_size_limit_exceeded",
            "output": output,
            "llm_content": output,
        }

    try:
        path = _artifact_path(tool_name, tool_call_id)
        ctx = current_request_context.get()
        if ctx is not None and ctx.workspace_path:
            path = get_user_space().validate_workspace_write_path(
                ctx.user_id,
                path,
                workspace_path=ctx.workspace_path,
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        artifact_path = str(path)
        output = (
            f"{preview}\n\n"
            f"[工具结果已截断，完整内容已保存为 artifact: {artifact_path}]"
        )
        artifact = {
            "path": artifact_path,
            "size_chars": size_chars,
            "size_bytes": size_bytes,
            "mime_type": "text/plain; charset=utf-8",
        }
        return {
            **base_metadata,
            "artifact_path": artifact_path,
            "artifact": artifact,
            "output": output,
            "llm_content": output,
        }
    except ValueError as exc:
        ctx = current_request_context.get()
        logger.warning(
            "{}WORKSPACE_WRITE_REJECTED source=artifact reason={}".format(
                f"[user={ctx.user_id} session={ctx.session_id}] " if ctx else "",
                exc,
            )
        )
        output = (
            f"{preview}\n\n"
            f"[工具结果已截断，但 artifact 写入失败：{type(exc).__name__}: {exc}]"
        )
        return {
            **base_metadata,
            "artifact_error": f"{type(exc).__name__}: {exc}",
            "output": output,
            "llm_content": output,
        }
    except Exception as exc:
        output = (
            f"{preview}\n\n"
            f"[工具结果已截断，但 artifact 写入失败：{type(exc).__name__}: {exc}]"
        )
        return {
            **base_metadata,
            "artifact_error": f"{type(exc).__name__}: {exc}",
            "output": output,
            "llm_content": output,
        }


def to_tool_result_log(tool_name: str, normalized: Dict) -> Dict:
    """Build the persisted/tool-log representation."""
    payload = {"name": tool_name, "output": normalized.get("output", "")}
    for key in (
        "truncated",
        "size_chars",
        "size_bytes",
        "mime_type",
        "artifact_path",
        "artifact",
        "artifact_error",
    ):
        if key in normalized:
            payload[key] = normalized[key]
    return payload


def is_non_progress_tool_result(result: Dict) -> bool:
    """Whether the result explicitly says that no new execution happened."""
    output = str((result or {}).get("output") or "").lstrip()
    return output.startswith(("[未执行]", "[已跳过重复执行]"))


def is_semantically_empty_tool_output(output) -> bool:
    """Treat empty protocol values as no business evidence."""
    stripped = str(output or "").strip()
    if not stripped or stripped == "[无输出]" or stripped.lower() in {"null", "none"}:
        return True
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    return (
        parsed is None
        or (isinstance(parsed, str) and not parsed.strip())
        or (isinstance(parsed, dict) and not parsed)
    )


def _is_tool_error_output(output: str) -> bool:
    """Recognize the common error envelope emitted by tools and CLI wrappers."""
    if not output:
        return False
    stripped = output.lstrip()
    if stripped.startswith("[错误]"):
        return True
    try:
        parsed = json.loads(output)
        if isinstance(parsed, dict):
            success = parsed.get("success")
            status = str(parsed.get("status") or "").strip().lower()
            error_value = parsed.get("error")
            errors_value = parsed.get("errors")
            error_type = str(parsed.get("error_type") or "").strip().lower()
            if success is False or error_value or errors_value:
                return True
            if error_type in {"missing_input", "missing_parameter", "missing_required_parameter", "invalid_arguments"}:
                return True
            if status in {"error", "failed", "failure", "timeout", "cancelled", "exception", "invalid_arguments"}:
                return True
            if success is True or status in {"success", "ok"}:
                return False
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    lower = stripped.lower()
    return (
        "[退出码：" in output
        or "traceback (most recent call last)" in lower
        or "timed out" in lower
        or lower.startswith(("timeout", "error:", "fatal:", "exception:"))
        or stripped.startswith(("参数错误", "缺少参数", "错误：", "错误:", "失败：", "失败:"))
        or bool(re.search(r"(?:缺少|未提供)\s*[^\s，。；;]{1,40}\s*参数", stripped))
        or bool(re.search(r"missing\s+(?:required\s+)?fields?\s*[:：]", lower))
        or bool(re.search(r"missing\s+(?:parameter|field|input)\s*[:：]", lower))
    )


def tool_result_failure_reason(result: Dict, *, allow_empty_collection: bool = False) -> str:
    """Return the shared failure category used by Agent and workflow paths."""
    output = str((result or {}).get("output") or "").strip()
    if not output or output == "[无输出]" or output.lower() in {"null", "none"}:
        return "empty_output"
    try:
        parsed = json.loads(output)
        if isinstance(parsed, list) and not parsed:
            return "" if allow_empty_collection else "empty_output"
        if parsed is None or (isinstance(parsed, str) and not parsed.strip()) or (isinstance(parsed, dict) and not parsed):
            return "empty_output"
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    if _is_tool_error_output(output):
        lower = output.lower()
        if "用户拒绝执行" in output or "approval denied" in lower:
            return "approval_denied"
        if "执行确认超时" in output or "approval timeout" in lower:
            return "approval_timeout"
        if "超时" in output or "timeout" in lower or "timed out" in lower:
            return "timeout"
        if "参数错误" in output or "缺少" in output or "invalid" in lower or "argument" in lower:
            return "invalid_arguments"
        if "[退出码：" in output or "exit code" in lower or "returncode" in lower:
            return "non_zero_exit"
        return "tool_error"
    return ""


def tool_result_has_evidence(result: Dict, *, allow_empty_collection: bool = False) -> bool:
    """Return true only when a tool produced usable business evidence."""
    if is_non_progress_tool_result(result):
        return False
    output = str((result or {}).get("output") or "").strip()
    if is_semantically_empty_tool_output(output):
        return False
    try:
        parsed = json.loads(output)
    except (json.JSONDecodeError, TypeError, ValueError):
        parsed = None
    if isinstance(parsed, list) and not parsed:
        return allow_empty_collection
    if tool_result_failure_reason(result, allow_empty_collection=allow_empty_collection):
        return False
    if result.get("artifact_error"):
        return bool(output and not output.startswith("[错误]"))
    return True
