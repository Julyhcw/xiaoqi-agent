"""
Parse and remove tool-call protocols that models sometimes emit as text.

This is a defensive compatibility layer for local/Qwen-style providers that
return tool calls inside content instead of the structured ``tool_calls`` field.
"""
import html
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ParsedTextToolCall:
    name: str
    arguments: Dict[str, Any]
    raw: str
    start: int
    end: int
    kind: str = "text"


@dataclass
class _ToolCallBlock:
    raw: str
    start: int
    end: int
    kind: str


_BRACKET_TOOL_CALL_RE = re.compile(r"\[TOOL_CALL\](.*?)\[/TOOL_CALL\]", re.IGNORECASE | re.DOTALL)
_XML_TOOL_CALL_RE = re.compile(r"<tool_call\b[^>]*>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_XML_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.IGNORECASE | re.DOTALL)
_PARAMETER_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.IGNORECASE | re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
_ACTION_RE = re.compile(
    r"(Action\s*:\s*(?P<name>[^\n]+)\n\s*Action\s*Input\s*:\s*(?P<input>.*?))"
    r"(?=\n\s*(?:Observation|Final Answer|Thought|Action\s*:)|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def _json_loads_maybe(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _coerce_arguments(raw_args: Any) -> Dict[str, Any]:
    args = _json_loads_maybe(raw_args)
    if isinstance(args, dict):
        return args
    if args in (None, ""):
        return {}
    return {"command": str(args)}


def _parse_json_tool_call(raw: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    try:
        data = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    function = data.get("function") if isinstance(data.get("function"), dict) else {}
    name = (
        data.get("tool")
        or data.get("name")
        or data.get("tool_name")
        or data.get("function_name")
        or function.get("name")
        or ""
    )
    name = str(name).strip()
    if not name:
        return None

    raw_args = (
        data.get("args")
        if "args" in data
        else data.get("arguments")
        if "arguments" in data
        else data.get("parameters")
        if "parameters" in data
        else function.get("arguments", {})
    )
    return name, _coerce_arguments(raw_args)


def _parse_arrow_tool_call(raw: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    name_match = re.search(r'(?:tool|name)\s*=>\s*"([^"]+)"', raw, re.IGNORECASE)
    if not name_match:
        return None

    name = name_match.group(1).strip()
    args: Dict[str, Any] = {}
    skill_match = re.search(
        r'--?skill[_-]?name\s*"?([^"\s}]+)"?',
        raw,
        re.IGNORECASE,
    ) or re.search(
        r'skill[_-]?name\s*(?::|=>)\s*"([^"]+)"',
        raw,
        re.IGNORECASE,
    )
    if skill_match:
        args["skill_name"] = skill_match.group(1).strip()
    return name, args


def _parse_xml_tool_call(raw: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    function_match = _XML_FUNCTION_RE.search(raw)
    if not function_match:
        return None

    name = html.unescape(function_match.group(1).strip())
    body = function_match.group(2)
    args: Dict[str, Any] = {}
    for param_match in _PARAMETER_RE.finditer(body):
        key = html.unescape(param_match.group(1).strip())
        value = html.unescape(param_match.group(2).strip())
        parsed_value = _json_loads_maybe(value)
        args[key] = parsed_value
    return name, args


def _parse_action_tool_call(raw: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    match = _ACTION_RE.fullmatch(raw.strip())
    if not match:
        return None
    name = match.group("name").strip().strip("`")
    raw_input = match.group("input").strip()
    return name, _coerce_arguments(raw_input)


def _parse_tool_call_payload(raw: str, kind: str = "") -> Optional[Tuple[str, Dict[str, Any]]]:
    parsers = (
        _parse_json_tool_call,
        _parse_xml_tool_call,
        _parse_action_tool_call,
        _parse_arrow_tool_call,
    )
    for parser in parsers:
        parsed = parser(raw)
        if parsed:
            return parsed
    return None


def _find_balanced_json_object(text: str, start: int) -> Optional[int]:
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _iter_inline_tool_call_blocks(text: str) -> List[_ToolCallBlock]:
    blocks: List[_ToolCallBlock] = []
    for match in re.finditer(r"\bTOOL_CALL\b\s*:?", text, re.IGNORECASE):
        json_start = text.find("{", match.end())
        if json_start == -1:
            continue
        json_end = _find_balanced_json_object(text, json_start)
        if json_end is None:
            continue
        raw = text[json_start:json_end]
        if _parse_json_tool_call(raw):
            blocks.append(_ToolCallBlock(raw=raw, start=match.start(), end=json_end, kind="inline_json"))
    return blocks


def _iter_tool_call_blocks(text: str) -> List[_ToolCallBlock]:
    blocks: List[_ToolCallBlock] = []
    for match in _BRACKET_TOOL_CALL_RE.finditer(text):
        blocks.append(_ToolCallBlock(raw=match.group(1).strip(), start=match.start(), end=match.end(), kind="bracket"))
    for match in _XML_TOOL_CALL_RE.finditer(text):
        blocks.append(_ToolCallBlock(raw=match.group(1).strip(), start=match.start(), end=match.end(), kind="xml"))
    for match in _XML_FUNCTION_RE.finditer(text):
        blocks.append(_ToolCallBlock(raw=match.group(0).strip(), start=match.start(), end=match.end(), kind="xml_function"))
    for match in _FENCED_JSON_RE.finditer(text):
        raw = match.group(1).strip()
        if _parse_json_tool_call(raw):
            blocks.append(_ToolCallBlock(raw=raw, start=match.start(), end=match.end(), kind="fenced_json"))
    for match in _ACTION_RE.finditer(text):
        blocks.append(_ToolCallBlock(raw=match.group(1).strip(), start=match.start(), end=match.end(), kind="action"))
    blocks.extend(_iter_inline_tool_call_blocks(text))

    blocks.sort(key=lambda block: (block.start, -(block.end - block.start)))
    non_overlapping: List[_ToolCallBlock] = []
    covered_until = -1
    for block in blocks:
        if block.start < covered_until:
            continue
        non_overlapping.append(block)
        covered_until = block.end
    return non_overlapping


def parse_text_tool_calls(text: str) -> List[ParsedTextToolCall]:
    if not text:
        return []
    parsed: List[ParsedTextToolCall] = []
    for block in _iter_tool_call_blocks(text):
        payload = _parse_tool_call_payload(block.raw, block.kind)
        if not payload:
            continue
        name, args = payload
        parsed.append(
            ParsedTextToolCall(
                name=name,
                arguments=args,
                raw=block.raw,
                start=block.start,
                end=block.end,
                kind=block.kind,
            )
        )
    return parsed


def strip_tool_call_text(text: str) -> str:
    if not text:
        return ""
    blocks = _iter_tool_call_blocks(text)
    if not blocks:
        return text
    pieces: List[str] = []
    cursor = 0
    for block in blocks:
        pieces.append(text[cursor:block.start])
        cursor = block.end
    pieces.append(text[cursor:])
    cleaned = "".join(pieces)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


__all__ = ["ParsedTextToolCall", "parse_text_tool_calls", "strip_tool_call_text"]
