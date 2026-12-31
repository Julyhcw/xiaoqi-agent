"""
LLM context budget helpers.

The service uses character budgets as a cheap proxy for token pressure. The
goal is defensive: prevent oversized history/tool/user content from making a
single model request too large while keeping current intent and recent context.
"""
from __future__ import annotations

import copy
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import config
from tools.tool_output_store import build_structured_preview

_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_ARTIFACT_HINT_RE = re.compile(r"artifact:\s*[^\s\]\n]+")
_INTERNAL_USER_PREFIXES = (
    "[系统提示]",
    "[系统纠偏]",
    "[系统完成校验未通过]",
)


def is_internal_user_message(msg: Any) -> bool:
    """识别服务端注入的内部纠偏/重试消息，避免混淆真实用户输入锚点。"""
    if not isinstance(msg, dict) or msg.get("role") != "user":
        return False
    if msg.get("_internal") is True:
        return True
    content = msg.get("content")
    return isinstance(content, str) and content.startswith(_INTERNAL_USER_PREFIXES)


def find_latest_real_user_index(messages: List[Dict]) -> Optional[int]:
    """定位最后一条真实用户消息下标；若全部为内部消息则兜底回退到最后一条 user。"""
    fallback_idx: Optional[int] = None
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        if fallback_idx is None:
            fallback_idx = idx
        if not is_internal_user_message(msg):
            return idx
    return fallback_idx


def _mask_old_tool_observation(msg: Dict, *, min_chars: int) -> bool:
    """将早期已完成的大工具输出折叠为短占位摘要（Observation Masking），保留动作骨架与关键线索。"""
    if not isinstance(msg, dict) or msg.get("role") != "tool":
        return False
    raw = msg.get("content")
    if not isinstance(raw, str) or len(raw) <= min_chars:
        return False
    if raw.startswith("[历史工具输出已折叠"):
        return False
    tool_name = str(msg.get("name") or "tool")
    artifact_match = _ARTIFACT_HINT_RE.search(raw)
    artifact_part = f" | {artifact_match.group(0)}" if artifact_match else ""
    compact = re.sub(r"\s+", " ", raw).strip()
    head = compact[:160]
    tail = compact[-80:] if len(compact) > 260 else ""
    snippet = f"{head} ... {tail}" if tail else head
    msg["content"] = (
        f"[历史工具输出已折叠 | tool={tool_name} | 原始长度={len(raw)}字符{artifact_part}]\n"
        f"摘要片段: {snippet}"
    )
    return True


_SERVICE_SECTION_HEADINGS = (
    "## Available Skills",
    "## Selected Skill",
    "## 可用工具",
    "## 本轮可用工具",
    "## 任务处理方式",
    "## Routed Skill Context",
    "## Routed Skill Constraint",
    "## Routed Skill Request",
)


def estimate_tokens(value: Any) -> int:
    """中英/JSON 分权重快速 Token 估算（零外部依赖）。

    中文/CJK 约 1.5 字符/token，ASCII/代码/JSON 约 3.5 字符/token，图片按固定成本计。
    """
    if value is None:
        return 0
    if isinstance(value, str):
        if not value:
            return 0
        cjk_count = len(_CJK_RE.findall(value))
        other_count = max(0, len(value) - cjk_count)
        return max(1, int(math.ceil(cjk_count / 1.5 + other_count / 3.5)))
    if _is_image_content_part(value):
        return max(0, int(getattr(config, "CONTEXT_IMAGE_PART_TOKEN_COST", 256)))
    if isinstance(value, list):
        return sum(estimate_tokens(part) for part in value)
    try:
        return estimate_tokens(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return estimate_tokens(str(value))


def _message_tokens(message: Dict) -> int:
    total = 4  # 消息角色与结构基础开销
    total += estimate_tokens(message.get("content"))
    if message.get("tool_calls"):
        total += estimate_tokens(message.get("tool_calls"))
    if message.get("tool_call_id"):
        total += estimate_tokens(str(message.get("tool_call_id")))
    if message.get("name"):
        total += estimate_tokens(str(message.get("name")))
    return total


def _total_tokens(messages: List[Dict], system_prompt: str = "") -> int:
    return estimate_tokens(system_prompt or "") + sum(_message_tokens(msg) for msg in messages)


def _effective_token_limit(token_attr: str, char_limit: int) -> int:
    configured = int(getattr(config, token_attr, 0) or 0)
    if configured > 0:
        return configured
    # 未显式配置 Token 上限时，按字符上限宽松换算（约 2 字符/token）以保证纯中文场景不超 Token 预算
    return max(1, int(math.ceil(max(0, char_limit) / 2.0))) if char_limit > 0 else 0


def _content_chars(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    if _is_image_content_part(content):
        return max(0, int(config.CONTEXT_IMAGE_PART_CHAR_COST))
    if isinstance(content, list):
        return sum(_content_chars(part) for part in content)
    try:
        return len(json.dumps(content, ensure_ascii=False, default=str))
    except Exception:
        return len(str(content))


def _message_chars(message: Dict) -> int:
    total = _content_chars(message.get("content"))
    total += _content_chars(message.get("tool_calls"))
    if message.get("tool_call_id"):
        total += len(str(message.get("tool_call_id")))
    if message.get("name"):
        total += len(str(message.get("name")))
    return total


def _truncate_text(text: str, limit: int) -> Tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    if limit <= 0:
        return "", bool(text)
    marker = "\n\n... [上下文内容已按预算截断] ...\n\n"
    if limit <= len(marker) + 2:
        return text[:limit], True
    available = limit - len(marker)
    head = max(0, available // 2)
    tail = max(0, available - head)
    return f"{text[:head]}{marker}{text[-tail:]}", True


def _top_level_section_bounds(text: str, marker: str) -> Tuple[int, int]:
    start = text.find(marker)
    if start < 0:
        return -1, -1
    search_from = start + len(marker)
    candidates = []
    for heading in _SERVICE_SECTION_HEADINGS:
        idx = text.find(f"\n{heading}", search_from)
        if idx >= 0:
            candidates.append(idx)
    end = min(candidates) if candidates else len(text)
    return start, end


def _truncate_system_prompt(text: str, limit: int) -> Tuple[str, bool]:
    """Truncate system prompt while preserving current-request Skill instructions first."""
    if len(text) <= limit:
        return text, False
    if limit <= 0:
        return "", bool(text)

    active_start, active_end = _top_level_section_bounds(text, "## Selected Skill")
    preserved_label = "Selected Skill"
    if active_start < 0:
        active_start, active_end = _top_level_section_bounds(text, "## Current Active Skill")
        preserved_label = "Current Active Skill"
    if active_start < 0:
        return _truncate_text(text, limit)

    active_section = text[active_start:active_end]
    if len(active_section) >= limit:
        return _truncate_text(active_section, limit)

    marker = f"\n\n... [系统提示其他部分已按预算截断，{preserved_label} 已保留] ...\n\n"
    remaining = limit - len(active_section) - len(marker)
    if remaining <= 0:
        return _truncate_text(active_section, limit)

    before = text[:active_start]
    after = text[active_end:]
    before_budget = remaining // 2
    after_budget = remaining - before_budget
    before_part = before[:before_budget]
    after_part = after[-after_budget:] if after_budget > 0 else ""
    return f"{before_part}{marker}{active_section}{after_part}", True


def _is_image_content_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "image_url"


def _truncate_content(
    content: Any,
    limit: int,
    *,
    image_limit: int = None,
) -> Tuple[Any, bool]:
    if isinstance(content, str):
        return _truncate_text(content, limit)
    if isinstance(content, list):
        changed = False
        remaining = limit
        items = []
        image_count = 0
        max_images = None if image_limit is None else max(0, int(image_limit))
        for part in content:
            if _is_image_content_part(part):
                if max_images is not None and image_count >= max_images:
                    changed = True
                    continue
                image_count += 1
                items.append(copy.deepcopy(part))
                continue

            if remaining <= 0:
                changed = True
                continue

            if not isinstance(part, dict):
                text = str(part)
                truncated, did = _truncate_text(text, max(0, remaining))
                items.append(truncated)
                remaining -= len(truncated)
                changed = changed or did
                continue
            cloned = dict(part)
            if cloned.get("type") == "text" and isinstance(cloned.get("text"), str):
                truncated, did = _truncate_text(cloned["text"], max(0, remaining))
                cloned["text"] = truncated
                remaining -= len(truncated)
                changed = changed or did
            else:
                remaining -= _content_chars(cloned)
            items.append(cloned)
        return items, changed
    return content, False


def _total_chars(messages: List[Dict], system_prompt: str = "") -> int:
    return len(system_prompt or "") + sum(_message_chars(msg) for msg in messages)


def find_compressible_messages(
    messages: List[Dict],
    system_prompt: str = "",
) -> List[Dict]:
    """Return the first coherent cross-turn history block that would be dropped by apply_context_budget.

    Returns an empty list if no dropping is needed or no safe block is found.
    Current-turn messages (at or after latest real user) are never counted as cross-turn history.
    """
    max_total = max(1, int(config.CONTEXT_MAX_CHARS))
    max_history = max(0, int(config.CONTEXT_HISTORY_MAX_CHARS))
    max_total_tokens = _effective_token_limit("CONTEXT_MAX_TOKENS", max_total)
    max_history_tokens = _effective_token_limit("CONTEXT_HISTORY_MAX_TOKENS", max_history)

    latest_user_index = find_latest_real_user_index(messages)
    history_end = latest_user_index if latest_user_index is not None else len(messages)

    def history_chars() -> int:
        return sum(_message_chars(m) for m in messages[:history_end])

    def history_tokens() -> int:
        return sum(_message_tokens(m) for m in messages[:history_end])

    if (
        _total_chars(messages, system_prompt) <= max_total
        and history_chars() <= max_history
        and (max_total_tokens <= 0 or _total_tokens(messages, system_prompt) <= max_total_tokens)
        and (max_history_tokens <= 0 or history_tokens() <= max_history_tokens)
    ):
        return []

    for idx in range(history_end):
        start, end = _drop_bounds_for_message(messages, idx)
        if end > history_end:
            continue
        return messages[start:end]
    return []


def _drop_bounds_for_message(messages: List[Dict], index: int) -> Tuple[int, int]:
    """Return [start, end) bounds for dropping a coherent message block."""
    start = index
    end = index + 1

    if messages[index].get("role") == "tool":
        cursor = index - 1
        while cursor >= 0 and messages[cursor].get("role") == "tool":
            cursor -= 1
        if cursor >= 0 and messages[cursor].get("role") == "assistant" and messages[cursor].get("tool_calls"):
            start = cursor
            end = index + 1

    if messages[start].get("role") == "assistant" and messages[start].get("tool_calls"):
        end = max(end, start + 1)
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1

    return start, end


def apply_context_budget(
    *,
    messages: List[Dict],
    system_prompt: str = "",
) -> Tuple[List[Dict], str, Dict]:
    """Return budgeted messages/system prompt plus metadata.

    The original message list is not mutated.
    """
    budgeted_messages = copy.deepcopy(messages or [])
    system_char_limit = max(0, int(config.CONTEXT_SYSTEM_MAX_CHARS))
    system_token_limit = int(getattr(config, "CONTEXT_SYSTEM_MAX_TOKENS", 0) or 0)
    effective_system_limit = system_char_limit
    if system_token_limit > 0 and estimate_tokens(system_prompt or "") > system_token_limit:
        effective_system_limit = min(system_char_limit, max(1, int(system_token_limit * 1.8)))
    budgeted_system, system_truncated = _truncate_system_prompt(
        system_prompt or "",
        effective_system_limit,
    )
    metadata = {
        "applied": False,
        "original_chars": _total_chars(budgeted_messages, system_prompt or ""),
        "final_chars": 0,
        "original_tokens": _total_tokens(budgeted_messages, system_prompt or ""),
        "final_tokens": 0,
        "system_truncated": system_truncated,
        "messages_dropped": 0,
        "messages_truncated": 0,
        "observations_masked": 0,
    }

    if system_truncated:
        metadata["applied"] = True

    latest_user_index = find_latest_real_user_index(budgeted_messages)

    tool_char_limit = max(0, int(config.CONTEXT_TOOL_RESULT_MAX_CHARS))
    tool_token_limit = int(getattr(config, "CONTEXT_TOOL_RESULT_MAX_TOKENS", 0) or 0)
    user_char_limit = max(0, int(config.CONTEXT_USER_INPUT_MAX_CHARS))
    user_token_limit = int(getattr(config, "CONTEXT_USER_INPUT_MAX_TOKENS", 0) or 0)

    for idx, msg in enumerate(budgeted_messages):
        role = msg.get("role")
        if role == "tool":
            raw_content = msg.get("content")
            if isinstance(raw_content, str):
                over_char = len(raw_content) > tool_char_limit
                over_token = tool_token_limit > 0 and estimate_tokens(raw_content) > tool_token_limit
                if over_char or over_token:
                    target_chars = tool_char_limit
                    if over_token:
                        target_chars = min(target_chars, max(64, int(tool_token_limit * 1.8)))
                    msg["content"] = build_structured_preview(raw_content, max_chars=target_chars)
                    metadata["messages_truncated"] += 1
                    metadata["applied"] = True
            else:
                content, did = _truncate_content(raw_content, tool_char_limit)
                if did:
                    msg["content"] = content
                    metadata["messages_truncated"] += 1
                    metadata["applied"] = True
        elif idx == latest_user_index:
            target_chars = user_char_limit
            if user_token_limit > 0 and estimate_tokens(msg.get("content")) > user_token_limit:
                target_chars = min(target_chars, max(64, int(user_token_limit * 1.8)))
            image_limit = int(config.CONTEXT_USER_IMAGE_MAX_COUNT)
            content, did = _truncate_content(
                msg.get("content"),
                max(0, target_chars),
                image_limit=image_limit,
            )
            if did:
                msg["content"] = content
                metadata["messages_truncated"] += 1
                metadata["applied"] = True

    max_total = max(1, int(config.CONTEXT_MAX_CHARS))
    max_history = max(0, int(config.CONTEXT_HISTORY_MAX_CHARS))
    max_total_tokens = _effective_token_limit("CONTEXT_MAX_TOKENS", max_total)
    max_history_tokens = _effective_token_limit("CONTEXT_HISTORY_MAX_TOKENS", max_history)
    keep_recent_tools = max(1, int(getattr(config, "CONTEXT_OBSERVATION_MASK_KEEP_RECENT", 2)))
    mask_min_chars = max(200, int(getattr(config, "CONTEXT_OBSERVATION_MASK_MIN_CHARS", 800)))

    def _over_total_budget() -> bool:
        return (
            _total_chars(budgeted_messages, budgeted_system) > max_total
            or (max_total_tokens > 0 and _total_tokens(budgeted_messages, budgeted_system) > max_total_tokens)
        )

    def history_chars() -> int:
        end_idx = latest_user_index if latest_user_index is not None else len(budgeted_messages)
        return sum(_message_chars(msg) for msg in budgeted_messages[:end_idx])

    def history_tokens() -> int:
        end_idx = latest_user_index if latest_user_index is not None else len(budgeted_messages)
        return sum(_message_tokens(msg) for msg in budgeted_messages[:end_idx])

    def _over_history_budget() -> bool:
        return (
            history_chars() > max_history
            or (max_history_tokens > 0 and history_tokens() > max_history_tokens)
        )

    # Level 1：总预算超限时，优先折叠本轮较早的大工具输出（Observation Masking），保留最近 N 条工具原文及当前激活的 switch_skill 说明
    if _over_total_budget() and latest_user_index is not None:
        current_turn_tool_indices = [
            idx for idx in range(latest_user_index + 1, len(budgeted_messages))
            if budgeted_messages[idx].get("role") == "tool"
        ]
        latest_switch_idx = None
        for idx in reversed(current_turn_tool_indices):
            if str(budgeted_messages[idx].get("name") or "").strip() == "switch_skill":
                latest_switch_idx = idx
                break
        maskable_indices = (
            [
                idx for idx in current_turn_tool_indices[:-keep_recent_tools]
                if idx != latest_switch_idx
            ]
            if len(current_turn_tool_indices) > keep_recent_tools
            else []
        )
        for idx in maskable_indices:
            if not _over_total_budget():
                break
            if _mask_old_tool_observation(budgeted_messages[idx], min_chars=mask_min_chars):
                metadata["observations_masked"] += 1
                metadata["applied"] = True

    # Level 2：仅按块淘汰跨轮历史（messages[:latest_user_index]），绝不因历史预算误删本轮工具结果
    while _over_history_budget() or _over_total_budget():
        history_end = latest_user_index if latest_user_index is not None else len(budgeted_messages)
        drop_bounds = None
        for idx in range(history_end):
            start, end = _drop_bounds_for_message(budgeted_messages, idx)
            if end > history_end:
                continue
            drop_bounds = (start, end)
            break
        if drop_bounds is None:
            break
        drop_start, drop_end = drop_bounds
        del budgeted_messages[drop_start:drop_end]
        if latest_user_index is not None and drop_start < latest_user_index:
            latest_user_index -= (drop_end - drop_start)
        metadata["messages_dropped"] += (drop_end - drop_start)
        metadata["applied"] = True

    # Level 3：极端兜底——跨轮历史已清空但仍超总预算时，才淘汰本轮最早已完成工具块（始终保护最新工具块与本轮用户输入）
    while _over_total_budget() and latest_user_index is not None:
        tail_blocks: List[Tuple[int, int]] = []
        cursor = latest_user_index + 1
        while cursor < len(budgeted_messages):
            start, end = _drop_bounds_for_message(budgeted_messages, cursor)
            tail_blocks.append((start, end))
            cursor = max(cursor + 1, end)
        if len(tail_blocks) <= 1:
            break
        drop_start, drop_end = tail_blocks[0]
        del budgeted_messages[drop_start:drop_end]
        metadata["messages_dropped"] += (drop_end - drop_start)
        metadata["applied"] = True

    metadata["final_chars"] = _total_chars(budgeted_messages, budgeted_system)
    metadata["final_tokens"] = _total_tokens(budgeted_messages, budgeted_system)
    return budgeted_messages, budgeted_system, metadata


__all__ = [
    "apply_context_budget",
    "estimate_tokens",
    "find_compressible_messages",
    "find_latest_real_user_index",
    "is_internal_user_message",
]
