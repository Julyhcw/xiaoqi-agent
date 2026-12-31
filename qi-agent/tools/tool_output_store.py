"""超大工具输出的会话隔离落盘存储、结构感知预览与按需分页回读工具。"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from core.request_context import current_request_context
from storage.user_space import get_user_space

READ_TOOL_OUTPUT_TOOL_NAME = "read_tool_output"

_SAFE_REF_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_READ_LIMIT = 16000
_DEFAULT_READ_LIMIT = 4000


def _sanitize_session_segment(session_id: str) -> str:
    raw = str(session_id or "").strip()
    if not raw:
        return ""
    cleaned = _SAFE_SESSION_RE.sub("_", raw).strip("._-")
    return cleaned[:96]


def _session_output_dir(user_id: str, session_id: str) -> Optional[Path]:
    uid = str(user_id or "").strip()
    seg = _sanitize_session_segment(session_id)
    if not uid or not seg:
        return None
    workspace = Path(get_user_space().get_workspace_path(uid)).resolve()
    root = (workspace / ".tool_outputs" / seg).resolve()
    if not root.is_relative_to(workspace):
        return None
    return root


def _resolve_ref_path(user_id: str, session_id: str, ref_id: str) -> Optional[Path]:
    clean_ref = str(ref_id or "").strip()
    if not _SAFE_REF_ID_RE.match(clean_ref):
        return None
    session_dir = _session_output_dir(user_id, session_id)
    if session_dir is None:
        return None
    target = (session_dir / f"{clean_ref}.txt").resolve()
    if not target.is_relative_to(session_dir):
        return None
    return target


def has_session_tool_outputs(user_id: str, session_id: str) -> bool:
    """检查当前用户当前会话是否已有超长工具输出落盘文件。"""
    session_dir = _session_output_dir(user_id, session_id)
    if session_dir is None or not session_dir.is_dir():
        return False
    try:
        return next(session_dir.glob("*.txt"), None) is not None
    except OSError:
        return False


def save_tool_output(
    user_id: str,
    session_id: str,
    tool_name: str,
    content: str,
) -> Optional[Dict[str, Any]]:
    """将超长工具输出落盘到当前用户当前会话的隔离目录，返回引用元数据。"""
    text = "" if content is None else str(content)
    session_dir = _session_output_dir(user_id, session_id)
    if session_dir is None:
        return None
    safe_tool = _SAFE_SESSION_RE.sub("_", str(tool_name or "tool").strip())[:24].strip("_") or "tool"
    ref_id = f"{safe_tool}_{uuid.uuid4().hex[:12]}"
    target = _resolve_ref_path(user_id, session_id, ref_id)
    if target is None:
        return None
    session_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return {
        "ref_id": ref_id,
        "total_chars": len(text),
        "total_lines": text.count("\n") + (1 if text else 0),
        "path": str(target),
    }


def read_tool_output(
    user_id: str,
    session_id: str,
    ref_id: str,
    *,
    offset: int = 0,
    limit: int = _DEFAULT_READ_LIMIT,
) -> str:
    """按 offset/limit 安全分页读取当前会话已落盘的完整工具输出。"""
    clean_ref = str(ref_id or "").strip()
    if not _SAFE_REF_ID_RE.match(clean_ref):
        return json.dumps(
            {"ok": False, "error": "无效的 ref_id 格式，拒绝访问"},
            ensure_ascii=False,
        )
    target = _resolve_ref_path(user_id, session_id, clean_ref)
    if target is None or not target.is_file():
        return json.dumps(
            {"ok": False, "error": f"未找到当前会话的工具输出引用: {clean_ref}"},
            ensure_ascii=False,
        )

    try:
        start = max(0, int(offset or 0))
    except (TypeError, ValueError):
        start = 0
    try:
        chunk_limit = max(1, min(int(limit or _DEFAULT_READ_LIMIT), _MAX_READ_LIMIT))
    except (TypeError, ValueError):
        chunk_limit = _DEFAULT_READ_LIMIT

    full_text = target.read_text(encoding="utf-8")
    total_chars = len(full_text)
    chunk = full_text[start : start + chunk_limit]
    next_offset = start + len(chunk)
    return json.dumps(
        {
            "ok": True,
            "ref_id": clean_ref,
            "offset": start,
            "limit": chunk_limit,
            "total_chars": total_chars,
            "next_offset": next_offset,
            "has_more": next_offset < total_chars,
            "content": chunk,
        },
        ensure_ascii=False,
    )


def _preview_json_list(items: list, max_chars: int, ref_id: str) -> str:
    shown = []
    # 为包装字段预留约 220 字符
    budget = max(200, max_chars - 240)
    used = 2
    for item in items:
        encoded = json.dumps(item, ensure_ascii=False, default=str)
        if shown and used + len(encoded) + 2 > budget:
            break
        if not shown and len(encoded) > budget:
            # 单条元素就超出预算时，转为字符串前缀保底
            shown.append(encoded[: max(64, budget - 20)] + "...")
            break
        shown.append(item)
        used += len(encoded) + 2
    payload: Dict[str, Any] = {
        "preview": shown,
        "truncated": True,
        "total_items": len(items),
        "shown_items": len(shown),
        "omitted_items": max(0, len(items) - len(shown)),
    }
    if ref_id:
        payload["output_ref"] = ref_id
        payload["read_hint"] = f"完整结果已保存，可调用 {READ_TOOL_OUTPUT_TOOL_NAME}(ref_id='{ref_id}', offset=0, limit=4000) 查看更多"
    return json.dumps(payload, ensure_ascii=False, default=str)


def _shrink_json_value(value: Any, item_budget: int) -> Any:
    if isinstance(value, str):
        if len(value) <= item_budget:
            return value
        return value[: max(32, item_budget - 16)] + "...[已截断]"
    if isinstance(value, list):
        kept = []
        used = 2
        for elem in value:
            encoded = json.dumps(elem, ensure_ascii=False, default=str)
            if kept and used + len(encoded) + 2 > item_budget:
                break
            if not kept and len(encoded) > item_budget:
                kept.append(_shrink_json_value(elem, max(80, item_budget - 32)))
                break
            kept.append(elem)
            used += len(encoded) + 2
        if len(kept) < len(value):
            return {
                "_items_preview": kept,
                "_total_items": len(value),
                "_omitted_items": len(value) - len(kept),
            }
        return kept
    if isinstance(value, dict):
        shrunk = {}
        keys = list(value.keys())
        per_key = max(80, item_budget // max(1, min(len(keys), 12)))
        for k in keys[:20]:
            shrunk[k] = _shrink_json_value(value[k], per_key)
        if len(keys) > 20:
            shrunk["_omitted_keys"] = len(keys) - 20
        return shrunk
    return value


def _preview_json_dict(obj: dict, max_chars: int, ref_id: str) -> str:
    budget = max(240, max_chars - 240)
    per_field = max(100, budget // max(1, min(len(obj), 10)))
    preview: Dict[str, Any] = {}
    used = 2
    omitted_keys = 0
    for key, val in obj.items():
        shrunk_val = _shrink_json_value(val, per_field)
        encoded = json.dumps({key: shrunk_val}, ensure_ascii=False, default=str)
        if preview and used + len(encoded) > budget:
            omitted_keys += 1
            continue
        preview[key] = shrunk_val
        used += len(encoded)
    preview["_truncated"] = True
    if omitted_keys:
        preview["_omitted_keys"] = omitted_keys
    if ref_id:
        preview["_output_ref"] = ref_id
        preview["_read_hint"] = f"完整结果已保存，可调用 {READ_TOOL_OUTPUT_TOOL_NAME}(ref_id='{ref_id}', offset=0, limit=4000) 查看更多"
    return json.dumps(preview, ensure_ascii=False, default=str)


def _preview_plain_text(text: str, max_chars: int, ref_id: str, total_chars: int, total_lines: int) -> str:
    hint = (
        f"\n\n... [工具输出已按预算截断，共 {total_chars} 字符 / {total_lines} 行"
        + (
            f"；完整内容引用 ref_id={ref_id}，可调用 {READ_TOOL_OUTPUT_TOOL_NAME}(ref_id='{ref_id}', offset=0, limit=4000) 分页查看"
            if ref_id
            else ""
        )
        + "] ...\n\n"
    )
    if max_chars <= len(hint) + 16:
        return text[: max(0, max_chars)]
    available = max_chars - len(hint)
    head_budget = int(available * 0.7)
    tail_budget = available - head_budget

    lines = text.splitlines()
    if len(lines) > 4:
        head_lines = []
        used = 0
        for line in lines:
            if head_lines and used + len(line) + 1 > head_budget:
                break
            head_lines.append(line)
            used += len(line) + 1
        tail_lines = []
        used_tail = 0
        for line in reversed(lines[len(head_lines) :]):
            if tail_lines and used_tail + len(line) + 1 > tail_budget:
                break
            tail_lines.append(line)
            used_tail += len(line) + 1
        tail_lines.reverse()
        head_str = "\n".join(head_lines)
        tail_str = "\n".join(tail_lines)
        if head_str or tail_str:
            candidate = f"{head_str}{hint}{tail_str}".strip()
            if len(candidate) <= max_chars + 120:
                return candidate

    return f"{text[:head_budget]}{hint}{text[-tail_budget:] if tail_budget > 0 else ''}"


def build_structured_preview(
    content: str,
    *,
    max_chars: int,
    ref_id: str = "",
    total_chars: Optional[int] = None,
    total_lines: Optional[int] = None,
) -> str:
    """对超长工具输出生成结构感知的合法预览（JSON 保证合法可解析，文本按行边界截取）。"""
    text = "" if content is None else str(content)
    limit = max(0, int(max_chars or 0))
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""

    t_chars = len(text) if total_chars is None else int(total_chars)
    t_lines = (text.count("\n") + (1 if text else 0)) if total_lines is None else int(total_lines)

    stripped = text.strip()
    if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
        try:
            parsed = json.loads(stripped)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, list):
            return _preview_json_list(parsed, limit, ref_id)
        if isinstance(parsed, dict):
            return _preview_json_dict(parsed, limit, ref_id)

    return _preview_plain_text(text, limit, ref_id, t_chars, t_lines)


def register_tool_output_tools(registry, user_id: str, session_id: str = "") -> bool:
    """向 per-agent registry 注册按需分页回读超大工具输出的 read_tool_output 工具。"""
    bound_user = str(user_id or "").strip()
    bound_session = str(session_id or "").strip()

    def _read_output(ref_id: str, offset: int = 0, limit: int = _DEFAULT_READ_LIMIT) -> str:
        ctx = current_request_context.get()
        effective_user = (
            str(getattr(ctx, "user_id", "") or "").strip() if ctx is not None else ""
        ) or bound_user
        effective_session = (
            str(getattr(ctx, "session_id", "") or "").strip() if ctx is not None else ""
        ) or bound_session
        return read_tool_output(
            effective_user,
            effective_session,
            ref_id,
            offset=offset,
            limit=limit,
        )

    registry.register(
        name=READ_TOOL_OUTPUT_TOOL_NAME,
        description=(
            "分页读取本会话中因超长而落盘的完整工具输出。"
            "当工具返回内容中带有 output_ref / _output_ref / ref_id 且需要查看更多细节时调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "ref_id": {
                    "type": "string",
                    "description": "工具截断预览中返回的引用 ID（如 output_ref / ref_id）",
                },
                "offset": {
                    "type": "integer",
                    "description": "读取起始字符偏移量，默认 0",
                    "default": 0,
                    "minimum": 0,
                },
                "limit": {
                    "type": "integer",
                    "description": "本次最多读取的字符数，默认 4000，上限 16000",
                    "default": _DEFAULT_READ_LIMIT,
                    "minimum": 1,
                    "maximum": _MAX_READ_LIMIT,
                },
            },
            "required": ["ref_id"],
        },
        func=_read_output,
    )
    return True
