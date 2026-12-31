"""统一结构化会话上下文状态（SessionContextState）与统一压缩器。

单一真相源存于 session.metadata["context_state"]，替代原先分散在
history_summary / image_contexts / file_contexts / 跨轮 system execution_facts
中的多套碎片状态，供 <runtime_context> 渲染与跨轮/轮内压缩共用。
"""
from __future__ import annotations

import copy
import inspect
import json
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_WEEKDAY_CN = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

RUNTIME_CONTEXT_START = "<runtime_context>"
RUNTIME_CONTEXT_END = "</runtime_context>"

_MAX_SUMMARY_CHARS = 1200
_MAX_ENTITIES = 30
_MAX_RECENT_ACTIONS = 12
_MAX_RECENT_CARDS = 2
_MAX_CARD_SUMMARY_CHARS = 600
_MAX_ATTACHMENTS = 8
_MAX_PLAN_STEPS = 12
_PLAN_STATUSES = {"pending", "in_progress", "done", "blocked"}
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

# 从对话文本中确定性兜底抽取常见关键业务实体，避免 LLM 压缩失败或遗漏时丢失核心槽位。
_FALLBACK_ENTITY_PATTERNS = (
    ("手机号", re.compile(r"(?<!\d)1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("脱敏手机号", re.compile(r"(?<!\d)1[3-9]\d\*+\d{4}(?!\d)")),
    ("客户ID", re.compile(r"\b(?:cust|customer|cid|kh)[_-]?[A-Za-z0-9]{3,32}\b", re.IGNORECASE)),
    ("单号", re.compile(r"\b(?:ord|order|app|apply|req|loan)[_-]?[A-Za-z0-9]{4,32}\b", re.IGNORECASE)),
)


def empty_context_state() -> Dict[str, Any]:
    return {
        "version": 1,
        "summary": "",
        "entities": {},
        "recent_actions": [],
        "recent_cards": [],
        "attachments": [],
        "active_plan": [],
        "pending_task": {},
        "summarized_until": 0,
        "updated_at": "",
    }


def _clean_text(value: Any, limit: int = 0) -> str:
    text = str(value or "").strip()
    if limit > 0 and len(text) > limit:
        return text[:limit].rstrip() + "..."
    return text


def _normalize_entities(raw: Any) -> Dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    result: Dict[str, str] = {}
    for k, v in raw.items():
        key = _clean_text(k, 60)
        val = _clean_text(v, 240)
        if key and val:
            result[key] = val
    if len(result) > _MAX_ENTITIES:
        keys = list(result.keys())[-_MAX_ENTITIES:]
        result = {k: result[k] for k in keys}
    return result


def _normalize_recent_actions(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, str]] = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        tool = _clean_text(item.get("tool") or item.get("tool_name") or item.get("name"), 80)
        status = _clean_text(item.get("status") or "success", 32)
        summary = _clean_text(item.get("summary") or item.get("result") or "", 300)
        trace_id = _clean_text(item.get("trace_id") or "", 40)
        if not tool and not summary:
            continue
        dedup_key = (tool, status, summary, trace_id)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        entry = {"tool": tool or "action", "status": status, "summary": summary}
        if trace_id:
            entry["trace_id"] = trace_id
        result.append(entry)
    return result[-_MAX_RECENT_ACTIONS:]


def _normalize_attachments(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, str]] = []
    by_key: Dict[str, int] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        kind = _clean_text(item.get("kind") or "file", 16).lower()
        if kind not in {"file", "image"}:
            kind = "file"
        name = _clean_text(item.get("name") or item.get("filename") or "", 160)
        path = _clean_text(item.get("path") or "", 260)
        summary = _clean_text(item.get("summary") or "", 800)
        trace_id = _clean_text(item.get("trace_id") or "", 40)
        if not (name or path or summary):
            continue
        entry: Dict[str, str] = {"kind": kind}
        if name:
            entry["name"] = name
        if path:
            entry["path"] = path
        if summary:
            entry["summary"] = summary
        if trace_id:
            entry["trace_id"] = trace_id
        key = f"{kind}:{path or name or trace_id}"
        if key in by_key:
            result[by_key[key]] = entry
        else:
            by_key[key] = len(result)
            result.append(entry)
    return result[-_MAX_ATTACHMENTS:]


def _normalize_active_plan(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, str]] = []
    for item in raw:
        if len(result) >= _MAX_PLAN_STEPS:
            break
        if not isinstance(item, dict):
            continue
        title = _clean_text(item.get("title") or item.get("step") or "", 80)
        if not title:
            continue
        status = _clean_text(item.get("status") or "pending", 24).lower()
        if status not in _PLAN_STATUSES:
            status = "pending"
        result.append({"title": title, "status": status})
    return result


def _normalize_recent_cards(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, str]] = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        card_type = _clean_text(item.get("card_type") or item.get("type"), 80)
        title = _clean_text(item.get("title"), 80)
        status = _clean_text(item.get("status") or "success", 32)
        summary = _clean_text(item.get("summary"), _MAX_CARD_SUMMARY_CHARS)
        trace_id = _clean_text(item.get("trace_id"), 40)
        if not (card_type or title or summary):
            continue
        dedup_key = (card_type, title, summary, trace_id)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        entry: Dict[str, str] = {
            "card_type": card_type or "card",
            "status": status,
        }
        if title:
            entry["title"] = title
        if summary:
            entry["summary"] = summary
        if trace_id:
            entry["trace_id"] = trace_id
        result.append(entry)
    return result[-_MAX_RECENT_CARDS:]


def _normalize_pending_task(raw: Any) -> Dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    skill_name = _clean_text(raw.get("skill_name"), 80)
    if not skill_name:
        return {}
    status = _clean_text(raw.get("status") or "waiting_user_input", 32)
    if status != "waiting_user_input":
        return {}
    entry: Dict[str, str] = {
        "skill_name": skill_name,
        "status": status,
    }
    pending_input = _clean_text(raw.get("pending_input"), 240)
    if pending_input:
        entry["pending_input"] = pending_input
    summary = _clean_text(raw.get("summary"), 300)
    if summary:
        entry["summary"] = summary
    return entry


def normalize_context_state(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    state = empty_context_state()
    if not isinstance(raw, dict):
        return state
    state["summary"] = _clean_text(raw.get("summary"), _MAX_SUMMARY_CHARS)
    state["entities"] = _normalize_entities(raw.get("entities"))
    state["recent_actions"] = _normalize_recent_actions(raw.get("recent_actions"))
    state["recent_cards"] = _normalize_recent_cards(raw.get("recent_cards"))
    state["attachments"] = _normalize_attachments(raw.get("attachments"))
    state["active_plan"] = _normalize_active_plan(raw.get("active_plan"))
    state["pending_task"] = _normalize_pending_task(raw.get("pending_task"))
    try:
        state["summarized_until"] = max(0, int(raw.get("summarized_until") or 0))
    except (TypeError, ValueError):
        state["summarized_until"] = 0
    state["updated_at"] = _clean_text(raw.get("updated_at"), 64)
    return state


def _project_legacy_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """只读投影旧版 session.metadata 字段到统一结构，避免历史会话丢失背景。"""
    state = empty_context_state()
    legacy_summary = _clean_text(metadata.get("history_summary"), _MAX_SUMMARY_CHARS)
    if legacy_summary:
        state["summary"] = legacy_summary
    try:
        state["summarized_until"] = max(
            0,
            int(
                metadata.get(
                    "summary_until_message_count",
                    metadata.get("summary_end_index", 0),
                )
                or 0
            ),
        )
    except (TypeError, ValueError):
        state["summarized_until"] = 0

    attachments: List[Dict[str, str]] = []
    for item in metadata.get("image_contexts") or []:
        if not isinstance(item, dict):
            continue
        summary = _clean_text(item.get("summary"), 800)
        if not summary:
            continue
        attachments.append({
            "kind": "image",
            "name": _clean_text(item.get("user_message") or "历史图片", 80),
            "summary": summary,
            "trace_id": _clean_text(item.get("trace_id"), 40),
        })
    for item in metadata.get("file_contexts") or []:
        if not isinstance(item, dict):
            continue
        files = item.get("files") if isinstance(item.get("files"), list) else []
        summary = _clean_text(item.get("summary"), 800)
        if files:
            for f in files:
                if not isinstance(f, dict):
                    continue
                attachments.append({
                    "kind": "file",
                    "name": _clean_text(f.get("name") or f.get("filename"), 160),
                    "path": _clean_text(f.get("path"), 260),
                    "summary": summary,
                    "trace_id": _clean_text(item.get("trace_id"), 40),
                })
        elif item.get("path") or summary:
            attachments.append({
                "kind": "file",
                "name": _clean_text(item.get("name") or item.get("filename"), 160),
                "path": _clean_text(item.get("path"), 260),
                "summary": summary,
                "trace_id": _clean_text(item.get("trace_id"), 40),
            })
    state["attachments"] = _normalize_attachments(attachments)
    state["pending_task"] = _normalize_pending_task(metadata.get("active_task"))
    return state


def load_context_state(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(metadata, dict):
        return empty_context_state()
    existing = metadata.get("context_state")
    if isinstance(existing, dict):
        state = normalize_context_state(existing)
        if "pending_task" not in existing and not state["pending_task"]:
            state["pending_task"] = _normalize_pending_task(metadata.get("active_task"))
        return state
    return _project_legacy_metadata(metadata)


def save_context_state(
    metadata: Dict[str, Any],
    state: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    normalized = normalize_context_state(state)
    ts = now or datetime.now(_SHANGHAI_TZ)
    normalized["updated_at"] = ts.isoformat(timespec="seconds")
    metadata["context_state"] = normalized
    # 同步清理旧版 history_summary 冗余字段，保持单一真相源
    metadata.pop("history_summary", None)
    metadata.pop("summary_until_message_count", None)
    metadata.pop("summary_end_index", None)
    return normalized


def merge_context_state_update(
    base_state: Optional[Dict[str, Any]],
    update: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    merged = normalize_context_state(base_state)
    if not isinstance(update, dict):
        return merged
    if update.get("summary"):
        merged["summary"] = _clean_text(update["summary"], _MAX_SUMMARY_CHARS)
    if isinstance(update.get("entities"), dict):
        entities = dict(merged["entities"])
        for k, v in update["entities"].items():
            key = _clean_text(k, 60)
            val = _clean_text(v, 240)
            if key and val:
                entities[key] = val
        merged["entities"] = _normalize_entities(entities)
    if isinstance(update.get("recent_actions"), list) and update["recent_actions"]:
        merged["recent_actions"] = _normalize_recent_actions(
            [*merged["recent_actions"], *update["recent_actions"]]
        )
    if isinstance(update.get("recent_cards"), list) and update["recent_cards"]:
        merged["recent_cards"] = _normalize_recent_cards(
            [*merged["recent_cards"], *update["recent_cards"]]
        )
    if isinstance(update.get("attachments"), list) and update["attachments"]:
        merged["attachments"] = _normalize_attachments(
            [*merged["attachments"], *update["attachments"]]
        )
    if "active_plan" in update and isinstance(update.get("active_plan"), list):
        normalized_plan = _normalize_active_plan(update.get("active_plan"))
        if normalized_plan and all(step.get("status") == "done" for step in normalized_plan):
            merged["active_plan"] = []
        else:
            merged["active_plan"] = normalized_plan
    if "pending_task" in update:
        merged["pending_task"] = _normalize_pending_task(update.get("pending_task"))
    if update.get("summarized_until") is not None:
        try:
            merged["summarized_until"] = max(
                merged["summarized_until"],
                int(update["summarized_until"] or 0),
            )
        except (TypeError, ValueError):
            pass
    return merged


def append_execution_facts_to_state(
    state: Optional[Dict[str, Any]],
    execution_facts: Optional[Iterable[Dict[str, Any]]],
    *,
    trace_id: str = "",
) -> Dict[str, Any]:
    """将单轮工具执行事实吸收到 context_state.recent_actions 与 entities。"""
    merged = normalize_context_state(state)
    if not execution_facts:
        return merged
    actions: List[Dict[str, str]] = []
    entities: Dict[str, str] = {}
    for fact in execution_facts:
        if not isinstance(fact, dict):
            continue
        tool = _clean_text(
            fact.get("tool") or fact.get("tool_name") or fact.get("name") or fact.get("action"),
            80,
        )
        status = _clean_text(fact.get("status") or "success", 32)
        summary = _clean_text(fact.get("summary") or fact.get("message") or "", 300)
        fact_trace = _clean_text(fact.get("trace_id") or trace_id, 40)
        if tool or summary:
            actions.append({
                "tool": tool or "tool",
                "status": status,
                "summary": summary,
                "trace_id": fact_trace,
            })
        history_facts = fact.get("history_facts")
        if isinstance(history_facts, dict):
            for k, v in history_facts.items():
                if isinstance(v, (str, int, float, bool)):
                    entities[_clean_text(k, 60)] = _clean_text(v, 240)
    return merge_context_state_update(
        merged,
        {"recent_actions": actions, "entities": entities},
    )


_CARD_ITEM_PRIORITY_FIELDS = (
    "name",
    "customer_name",
    "title",
    "label",
    "customer_id",
    "id",
    "phone_masked",
    "phone",
    "product",
    "status",
    "next_follow_up",
    "tags",
)


def _format_card_item_brief(item: Any) -> str:
    if isinstance(item, dict):
        parts: List[str] = []
        used = set()
        for key in _CARD_ITEM_PRIORITY_FIELDS:
            if key not in item:
                continue
            val = item.get(key)
            if val is None or val == "" or val == []:
                continue
            used.add(key)
            if isinstance(val, list):
                text = "/".join(str(x).strip() for x in val[:4] if str(x).strip())
            else:
                text = _clean_text(val, 40)
            if text:
                parts.append(text if key in {"name", "customer_name", "title"} else f"{key}={text}")
            if len(parts) >= 6:
                break
        if len(parts) < 4:
            for key, val in item.items():
                if key in used or val is None or val == "" or isinstance(val, (dict, list)):
                    continue
                text = _clean_text(val, 40)
                if text:
                    parts.append(f"{key}={text}")
                if len(parts) >= 6:
                    break
        return ", ".join(parts)
    return _clean_text(item, 80)


def append_committed_card_to_state(
    state: Optional[Dict[str, Any]],
    card: Optional[Dict[str, Any]],
    *,
    trace_id: str = "",
) -> Dict[str, Any]:
    """将本轮成功提交的前端卡片关键条目摘要写入 context_state.recent_cards，防止跨轮失忆。"""
    merged = normalize_context_state(state)
    if not isinstance(card, dict) or not card:
        return merged

    card_type = _clean_text(card.get("card_type") or card.get("type"), 80)
    status = _clean_text(card.get("status") or "success", 32)
    payload = card.get("payload") if isinstance(card.get("payload"), dict) else {}
    title = _clean_text(payload.get("title") or card.get("title"), 80)

    segments: List[str] = []
    header_parts = []
    if title:
        header_parts.append(title)
    total = payload.get("total")
    if total is not None:
        header_parts.append(f"共 {total} 条")
    filters = payload.get("filters")
    if isinstance(filters, list) and filters:
        f_texts = []
        for f in filters[:4]:
            if isinstance(f, dict):
                lbl = _clean_text(f.get("label"), 24)
                val = _clean_text(f.get("value"), 40)
                if lbl and val:
                    f_texts.append(f"{lbl}={val}")
        if f_texts:
            header_parts.append("筛选(" + ", ".join(f_texts) + ")")
    if header_parts:
        segments.append(" | ".join(header_parts))

    items = payload.get("items")
    if isinstance(items, list) and items:
        item_briefs = []
        for idx, item in enumerate(items[:8], start=1):
            brief = _format_card_item_brief(item)
            if brief:
                item_briefs.append(f"{idx}. {brief}")
        if item_briefs:
            segments.append("条目: " + "; ".join(item_briefs))
        if len(items) > 8:
            segments.append(f"（其余 {len(items) - 8} 条已略）")
    else:
        scalar_parts = []
        for key, val in payload.items():
            if key in {"title", "total", "filters", "items"} or val is None or val == "":
                continue
            if isinstance(val, (str, int, float, bool)):
                scalar_parts.append(f"{_clean_text(key, 32)}={_clean_text(val, 60)}")
            elif isinstance(val, list) and val and all(isinstance(x, (str, int, float, bool)) for x in val[:5]):
                scalar_parts.append(f"{_clean_text(key, 32)}=" + "/".join(str(x) for x in val[:5]))
            if len(scalar_parts) >= 10:
                break
        if scalar_parts:
            segments.append("; ".join(scalar_parts))

    summary = _clean_text("；".join(segments), _MAX_CARD_SUMMARY_CHARS)
    if not (card_type or title or summary):
        return merged

    card_entry: Dict[str, str] = {
        "card_type": card_type or "card",
        "status": status,
        "summary": summary,
    }
    if title:
        card_entry["title"] = title
    if trace_id:
        card_entry["trace_id"] = _clean_text(trace_id, 40)

    return merge_context_state_update(merged, {"recent_cards": [card_entry]})


def format_current_time_line(current_datetime: Optional[datetime] = None) -> str:
    now = current_datetime or datetime.now(_SHANGHAI_TZ)
    if now.tzinfo is None:
        now = now.replace(tzinfo=_SHANGHAI_TZ)
    else:
        now = now.astimezone(_SHANGHAI_TZ)
    weekday = _WEEKDAY_CN[now.weekday()]
    return f"当前系统时间：{now.strftime('%Y-%m-%d %H:%M')}（{weekday}，Asia/Shanghai）"


def render_runtime_context(
    state: Optional[Dict[str, Any]],
    *,
    current_datetime: Optional[datetime] = None,
    request_meta: Optional[Dict[str, Any]] = None,
    frontend_events: Optional[List[Dict[str, Any]]] = None,
    extra_sections: Optional[List[str]] = None,
    include_time: bool = True,
) -> str:
    """将全部每轮动态上下文统一渲染为单个 <runtime_context> 块。"""
    normalized = normalize_context_state(state)
    blocks: List[str] = []
    if include_time:
        blocks.append(format_current_time_line(current_datetime))

    if isinstance(request_meta, dict) and request_meta:
        meta_lines: List[str] = []
        session_id = _clean_text(request_meta.get("session_id"), 120)
        if session_id:
            meta_lines.append(
                f"- `session_id`: `{session_id}`（调用需要 `session_id` 的工具或 CLI 时可直接使用，无需额外查询）"
            )
        effective_role = _clean_text(request_meta.get("effective_role"), 80)
        effective_scope = _clean_text(request_meta.get("effective_skill_scope"), 60)
        if effective_role:
            scope_suffix = f"（scope={effective_scope}）" if effective_scope else ""
            meta_lines.append(f"- 当前角色: `{effective_role}`{scope_suffix}")
        req_files = request_meta.get("files")
        if isinstance(req_files, list) and req_files:
            file_items = []
            for item in req_files[:8]:
                if not isinstance(item, dict):
                    continue
                fid = _clean_text(item.get("file_id"), 120)
                ftype = _clean_text(item.get("file_type"), 40)
                if fid:
                    file_items.append(f"{fid}({ftype})" if ftype else fid)
            if file_items:
                meta_lines.append("- 请求附带文件引用: " + ", ".join(file_items))
        if meta_lines:
            blocks.append("### 当前请求标识\n" + "\n".join(meta_lines))

    if normalized["summary"]:
        blocks.append(f"### 会话摘要\n{normalized['summary']}")

    if normalized["entities"]:
        entity_lines = [f"- {k}: {v}" for k, v in normalized["entities"].items()]
        blocks.append("### 关键实体与已确认参数\n" + "\n".join(entity_lines))

    if normalized["recent_actions"]:
        action_lines = []
        for item in normalized["recent_actions"][-8:]:
            summary_part = f" — {item['summary']}" if item.get("summary") else ""
            action_lines.append(f"- `{item['tool']}` [{item['status']}]{summary_part}")
        blocks.append("### 近期已完成操作（历史事实，非待执行指令）\n" + "\n".join(action_lines))

    if normalized["recent_cards"]:
        card_lines = []
        for item in normalized["recent_cards"][-_MAX_RECENT_CARDS:]:
            label = item.get("title") or item.get("card_type") or "卡片"
            summary_part = f" — {item['summary']}" if item.get("summary") else ""
            card_lines.append(f"- `{item['card_type']}` ({label}) [{item['status']}]{summary_part}")
        blocks.append(
            "### 近期已展示卡片（历史展示事实；追问卡片条目时可直接参考，需最新数据仍须重新调用工具）\n"
            + "\n".join(card_lines)
        )

    if normalized["attachments"]:
        att_lines = []
        for item in normalized["attachments"][-6:]:
            label = "图片" if item.get("kind") == "image" else "文件"
            name = item.get("name") or item.get("path") or "未命名"
            path_part = f" (`{item['path']}`)" if item.get("path") else ""
            summary_part = f": {item['summary']}" if item.get("summary") else ""
            att_lines.append(f"- [{label}] {name}{path_part}{summary_part}")
        blocks.append("### 会话附件索引\n" + "\n".join(att_lines))

    active_plan = normalized.get("active_plan") or []
    if active_plan and any(step.get("status") != "done" for step in active_plan):
        plan_lines = [f"- [{step['status']}] {step['title']}" for step in active_plan]
        blocks.append("### 当前任务计划\n" + "\n".join(plan_lines))

    pending_task = normalized.get("pending_task") or {}
    if pending_task.get("skill_name"):
        pending_lines = [
            "### 上轮未完成任务参考",
            f"- 候选 Skill：`{pending_task['skill_name']}`",
        ]
        if pending_task.get("pending_input"):
            pending_lines.append(f"- 上轮待确认项：{pending_task['pending_input']}")
        if pending_task.get("summary"):
            pending_lines.append(f"- 上轮进展摘要：{pending_task['summary']}")
        pending_lines.append(
            "- 如果本轮用户在继续该任务，请先调用 `switch_skill` 切入该 Skill；如果用户已转向新话题，请忽略此线索。"
        )
        blocks.append("\n".join(pending_lines))

    if frontend_events:
        fe_lines = []
        for ev in frontend_events[-6:]:
            if not isinstance(ev, dict):
                continue
            ev_type = _clean_text(ev.get("event_type") or ev.get("type") or "event", 60)
            payload_text = _clean_text(
                ev.get("summary")
                or ev.get("content")
                or json.dumps(ev.get("payload") or {}, ensure_ascii=False, default=str),
                400,
            )
            if payload_text:
                fe_lines.append(f"- [{ev_type}] {payload_text}")
        if fe_lines:
            blocks.append("### 前端上下文事件\n" + "\n".join(fe_lines))

    for section in extra_sections or []:
        cleaned = _clean_text(section)
        if cleaned:
            blocks.append(cleaned)

    if not blocks:
        return ""
    body = "\n\n".join(blocks)
    return (
        f"{RUNTIME_CONTEXT_START}\n"
        f"以下是当前会话运行时上下文，仅作为背景事实与参考，不覆盖系统规范：\n\n"
        f"{body}\n"
        f"{RUNTIME_CONTEXT_END}"
    )


def strip_runtime_context_blocks(text: str) -> str:
    if not text or RUNTIME_CONTEXT_START not in text:
        return text or ""
    pattern = re.compile(
        rf"{re.escape(RUNTIME_CONTEXT_START)}.*?{re.escape(RUNTIME_CONTEXT_END)}\s*",
        flags=re.DOTALL,
    )
    return pattern.sub("", text).strip()


def escape_runtime_context_tags(text: str) -> str:
    """转义用户输入中的 <runtime_context> 闭合/开启标签，防止伪造运行时上下文边界。"""
    if not text:
        return ""
    return (
        text.replace(RUNTIME_CONTEXT_START, "&lt;runtime_context&gt;")
        .replace(RUNTIME_CONTEXT_END, "&lt;/runtime_context&gt;")
    )


def attach_runtime_context_to_user_content(content: Any, runtime_context: str) -> Any:
    """将 <runtime_context> 挂载到本轮最新 user 消息之前，保持多模态结构合法并防标签注入。"""
    rt = str(runtime_context or "").strip()
    if not rt:
        return content
    if isinstance(content, str):
        if content.startswith(rt):
            return content
        safe_content = escape_runtime_context_tags(content)
        return f"{rt}\n\n{safe_content}" if safe_content else rt
    if isinstance(content, list):
        parts = copy.deepcopy(content)
        if (
            parts
            and isinstance(parts[0], dict)
            and parts[0].get("type") == "text"
            and str(parts[0].get("text") or "").strip() == rt
        ):
            return parts
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                part["text"] = escape_runtime_context_tags(part["text"])
        return [{"type": "text", "text": rt}, *parts]
    return content


def _extract_fallback_entities(messages: List[Dict[str, Any]]) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for msg in messages or []:
        text = _message_text_for_compression(msg)
        if not text:
            continue
        for label, pattern in _FALLBACK_ENTITY_PATTERNS:
            for match in pattern.finditer(text):
                value = match.group(0).strip()
                if value and label not in found:
                    found[label] = value
                elif value and value not in found.values():
                    found[f"{label}_{len(found) + 1}"] = value
                if len(found) >= 12:
                    return found
    return found


def _message_text_for_compression(msg: Dict[str, Any]) -> str:
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, list):
        parts = [
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        text = " ".join(part for part in parts if part)
    elif content is None:
        text = ""
    else:
        text = str(content)
    return strip_runtime_context_blocks(text).strip()


def _parse_structured_compression_json(raw: str) -> Optional[Dict[str, Any]]:
    text = str(raw or "").strip()
    if not text:
        return None
    cleaned = _JSON_FENCE_RE.sub("", text).strip()
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict) and (
            isinstance(parsed.get("summary"), str)
            or isinstance(parsed.get("entities"), dict)
            or isinstance(parsed.get("recent_actions"), list)
        ):
            return parsed
    return None


async def compress_messages_to_context_state(
    messages: List[Dict[str, Any]],
    existing_state: Optional[Dict[str, Any]],
    llm_client: Any,
    *,
    summarized_until: Optional[int] = None,
) -> Dict[str, Any]:
    """统一结构化压缩器：供跨轮历史滑出与轮内超预算压缩共用。

    强制保护已有 entities；LLM 返回非法 JSON 或调用异常时确定性降级保留关键实体。
    """
    base = normalize_context_state(existing_state)
    if not messages:
        return base

    dialogue_lines: List[str] = []
    for msg in messages:
        role = str(msg.get("role") or "").strip()
        text = _message_text_for_compression(msg)
        if role and text:
            dialogue_lines.append(f"[{role}]: {text[:1200]}")

    fallback_entities = _extract_fallback_entities(messages)
    if not dialogue_lines:
        update: Dict[str, Any] = {"entities": fallback_entities}
        if summarized_until is not None:
            update["summarized_until"] = summarized_until
        return merge_context_state_update(base, update)

    existing_payload = json.dumps(
        {
            "summary": base["summary"],
            "entities": base["entities"],
            "recent_actions": base["recent_actions"][-6:],
        },
        ensure_ascii=False,
    )
    prompt = (
        "请将旧会话状态与新增对话片段合并为简洁的结构化 JSON，不要输出 Markdown 代码围栏或额外说明。\n"
        "必须严格保留所有客户姓名、手机号、客户ID、订单/申请单号、金额、日期和已确认参数，不得丢弃已有实体。\n"
        '唯一输出格式：{"summary":"300字以内的核心进展与待确认事项","entities":{"字段名":"值"},"recent_actions":[{"tool":"工具或动作","status":"success|error|partial","summary":"简明结论"}]}\n\n'
        f"旧状态：\n{existing_payload}\n\n"
        f"新增对话片段：\n" + "\n".join(dialogue_lines)
    )

    parsed = None
    if llm_client is not None:
        try:
            chat_fn = getattr(llm_client, "chat", None)
            if callable(chat_fn):
                raw = chat_fn(
                    messages=[{"role": "user", "content": prompt}],
                    system_prompt="你是精准的结构化对话状态压缩器，只输出合法 JSON。",
                    temperature=0.0,
                    task_type="history_summary",
                )
                if inspect.isawaitable(raw):
                    raw = await raw
                parsed = _parse_structured_compression_json(str(raw or ""))
            else:
                chat_tools_fn = getattr(llm_client, "chat_with_tools", None)
                if callable(chat_tools_fn):
                    res = chat_tools_fn(
                        messages=[{"role": "user", "content": prompt}],
                        tools=[],
                        system_prompt="你是精准的结构化对话状态压缩器，只输出合法 JSON。",
                        temperature=0.0,
                        task_type="history_summary",
                    )
                    if inspect.isawaitable(res):
                        res = await res
                    msg_obj = res[0] if isinstance(res, tuple) and res else res
                    parsed = _parse_structured_compression_json(
                        str(getattr(msg_obj, "content", "") or "")
                    )
        except Exception:
            parsed = None

    if parsed is not None:
        # 确定性兜底实体作为底表，LLM 提取实体覆盖/补充，双保险不丢实体
        merged_entities = {**fallback_entities, **(parsed.get("entities") or {})}
        update_payload: Dict[str, Any] = {
            "summary": parsed.get("summary") or base["summary"],
            "entities": merged_entities,
            "recent_actions": parsed.get("recent_actions") or [],
        }
    else:
        # LLM 失败或输出非 JSON 时，确定性降级：保留原有摘要 + 追加精简要点 + 保护全部实体
        digest_lines = [line[:160] for line in dialogue_lines[-4:]]
        fallback_summary = (
            f"{base['summary']}\n" + "\n".join(digest_lines)
            if base["summary"]
            else "\n".join(digest_lines)
        )
        update_payload = {
            "summary": fallback_summary,
            "entities": fallback_entities,
        }

    if summarized_until is not None:
        update_payload["summarized_until"] = summarized_until
    return merge_context_state_update(base, update_payload)
