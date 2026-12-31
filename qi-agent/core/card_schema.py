"""Skill card schema loading and payload validation."""

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import unquote

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError


CARD_SCHEMA_VERSION = 1
DEFAULT_MAX_CARD_PAYLOAD_BYTES = 64 * 1024
_CARD_SCHEMA_FILENAMES = ("card_schema.yaml", "card_schema.yml")
_LOCAL_CARD_TYPE_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$")
_SCHEMA_MAP_KEYWORDS = {
    "$defs",
    "definitions",
    "properties",
    "patternProperties",
    "dependentSchemas",
}
_SCHEMA_SINGLE_KEYWORDS = {
    "additionalProperties",
    "unevaluatedProperties",
    "propertyNames",
    "contains",
    "items",
    "unevaluatedItems",
    "not",
    "if",
    "then",
    "else",
    "contentSchema",
}
_SCHEMA_ARRAY_KEYWORDS = {"allOf", "anyOf", "oneOf", "prefixItems"}


@dataclass(frozen=True)
class CardDefinition:
    card_type: str
    version: int
    description: str
    payload_schema: Dict


@dataclass
class CardSchemaLoadResult:
    schema_present: bool = False
    definitions: Dict[str, CardDefinition] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    schema_file: str = ""


def _find_card_schema_file(skill_dir: str) -> Optional[Path]:
    root = Path(skill_dir)
    for filename in _CARD_SCHEMA_FILENAMES:
        candidate = root / filename
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _close_object_schemas(schema):
    if not isinstance(schema, dict):
        return schema

    normalized = dict(schema)
    for key in _SCHEMA_MAP_KEYWORDS:
        value = normalized.get(key)
        if isinstance(value, dict):
            normalized[key] = {
                name: _close_object_schemas(child)
                for name, child in value.items()
            }
    for key in _SCHEMA_SINGLE_KEYWORDS:
        value = normalized.get(key)
        if isinstance(value, dict):
            normalized[key] = _close_object_schemas(value)
        elif key == "items" and isinstance(value, list):
            normalized[key] = [_close_object_schemas(child) for child in value]
    for key in _SCHEMA_ARRAY_KEYWORDS:
        value = normalized.get(key)
        if isinstance(value, list):
            normalized[key] = [_close_object_schemas(child) for child in value]
    dependencies = normalized.get("dependencies")
    if isinstance(dependencies, dict):
        normalized["dependencies"] = {
            name: _close_object_schemas(child) if isinstance(child, dict) else child
            for name, child in dependencies.items()
        }
    if normalized.get("type") == "object":
        normalized.setdefault("additionalProperties", False)
    return normalized


def _iter_child_schemas(schema):
    if not isinstance(schema, dict):
        return
    for key in _SCHEMA_MAP_KEYWORDS:
        value = schema.get(key)
        if isinstance(value, dict):
            yield from value.values()
    for key in _SCHEMA_SINGLE_KEYWORDS:
        value = schema.get(key)
        if isinstance(value, (dict, bool)):
            yield value
        elif key == "items" and isinstance(value, list):
            yield from value
    for key in _SCHEMA_ARRAY_KEYWORDS:
        value = schema.get(key)
        if isinstance(value, list):
            yield from value
    dependencies = schema.get("dependencies")
    if isinstance(dependencies, dict):
        for value in dependencies.values():
            if isinstance(value, (dict, bool)):
                yield value


def _has_container_cycle(value, active_ids=None) -> bool:
    if not isinstance(value, (dict, list)):
        return False
    active_ids = active_ids if active_ids is not None else set()
    value_id = id(value)
    if value_id in active_ids:
        return True
    active_ids.add(value_id)
    children = value.values() if isinstance(value, dict) else value
    try:
        return any(_has_container_cycle(child, active_ids) for child in children)
    finally:
        active_ids.remove(value_id)


def _ensure_standard_json(value) -> None:
    def visit(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ValueError("JSON 对象键必须是字符串")
                visit(child)
            return
        if isinstance(item, list):
            for child in item:
                visit(child)
            return
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float) and math.isfinite(item):
            return
        raise ValueError(f"不支持的值类型: {type(item).__name__}")

    visit(value)
    json.dumps(value, ensure_ascii=False, allow_nan=False)


def _resolve_local_json_pointer(root, reference: str):
    if reference == "#":
        return root
    if not reference.startswith("#/"):
        raise ValueError(f"引用 `{reference}` 只允许本地 JSON Pointer（# 或 #/...）")

    current = root
    fragment = unquote(reference[2:])
    for raw_part in fragment.split("/") if fragment else []:
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and part in current:
            current = current[part]
            continue
        if isinstance(current, list):
            try:
                current = current[int(part)]
                continue
            except (ValueError, IndexError):
                pass
        raise ValueError(f"本地引用 `{reference}` 无法解析")
    return current


def _validate_schema_references(schema) -> None:
    def visit(item):
        if not isinstance(item, dict):
            return
        for key in ("$ref", "$dynamicRef"):
            if key not in item:
                continue
            reference = item[key]
            if not isinstance(reference, str):
                raise ValueError(f"{key} 必须是字符串")
            target = _resolve_local_json_pointer(schema, reference)
            if not isinstance(target, (dict, bool)):
                raise ValueError(f"本地引用 `{reference}` 的目标必须是 JSON Schema")
        for child in _iter_child_schemas(item):
            visit(child)

    visit(schema)


def load_card_schema(skill_dir: str, skill_name: str) -> CardSchemaLoadResult:
    schema_file = _find_card_schema_file(skill_dir)
    if not schema_file:
        return CardSchemaLoadResult()

    result = CardSchemaLoadResult(schema_present=True, schema_file=str(schema_file))
    try:
        with open(schema_file, "r", encoding="utf-8") as file_obj:
            data = yaml.safe_load(file_obj) or {}
    except Exception as exc:
        result.errors.append(f"{schema_file.name} 读取失败: {type(exc).__name__}: {exc}")
        return result

    if not isinstance(data, dict):
        result.errors.append(f"{schema_file.name} 顶层必须是对象")
        return result
    raw_schema_version = data.get("schema_version")
    if (
        not isinstance(raw_schema_version, int)
        or isinstance(raw_schema_version, bool)
        or raw_schema_version != CARD_SCHEMA_VERSION
    ):
        result.errors.append(
            f"{schema_file.name} schema_version 必须是 {CARD_SCHEMA_VERSION}"
        )
        return result

    cards = data.get("cards")
    if not isinstance(cards, list) or not cards:
        result.errors.append(f"{schema_file.name} cards 必须是非空数组")
        return result

    clean_skill_name = str(skill_name or "").strip()
    for index, raw_card in enumerate(cards):
        prefix = f"cards[{index}]"
        if not isinstance(raw_card, dict):
            result.errors.append(f"{prefix} 必须是对象")
            continue

        raw_local_type = raw_card.get("type")
        local_type = raw_local_type.strip() if isinstance(raw_local_type, str) else ""
        version = raw_card.get("version")
        raw_description = raw_card.get("description")
        description = raw_description.strip() if isinstance(raw_description, str) else ""
        raw_payload_schema = raw_card.get("payload_schema")

        card_errors = []
        if not isinstance(raw_local_type, str):
            card_errors.append("type 必须是字符串")
        elif not _LOCAL_CARD_TYPE_RE.fullmatch(local_type):
            card_errors.append("type 格式无效")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            card_errors.append("version 必须是大于等于 1 的整数")
        if not isinstance(raw_description, str) or not description:
            card_errors.append("description 必须是非空字符串")
        if not isinstance(raw_payload_schema, dict) or raw_payload_schema.get("type") != "object":
            card_errors.append("payload_schema 必须是 type=object 的 JSON Schema")

        payload_schema = {}
        if isinstance(raw_payload_schema, (dict, list)) and _has_container_cycle(raw_payload_schema):
            card_errors.append("payload_schema 不允许 YAML 对象循环引用")
        if not card_errors:
            try:
                payload_schema = _close_object_schemas(deepcopy(raw_payload_schema))
                _ensure_standard_json(payload_schema)
                Draft202012Validator.check_schema(payload_schema)
                _validate_schema_references(payload_schema)
            except SchemaError as exc:
                card_errors.append(f"payload_schema 无效: {exc.message}")
            except (TypeError, ValueError) as exc:
                card_errors.append(f"payload_schema 必须是标准 JSON 且引用安全: {exc}")

        card_type = f"{clean_skill_name}.{local_type}" if clean_skill_name and local_type else ""
        if card_type in result.definitions:
            card_errors.append(f"卡片类型重复: {card_type}")

        if card_errors:
            result.errors.extend(f"{prefix} {error}" for error in card_errors)
            continue

        result.definitions[card_type] = CardDefinition(
            card_type=card_type,
            version=version,
            description=description,
            payload_schema=payload_schema,
        )

    return result


def validate_card_payload(
    definition: CardDefinition,
    payload: Dict,
    *,
    max_payload_bytes: int = DEFAULT_MAX_CARD_PAYLOAD_BYTES,
) -> Dict:
    if not isinstance(payload, dict):
        raise ValueError("payload 必须是对象")

    normalized = deepcopy(payload)
    validator = Draft202012Validator(definition.payload_schema)
    errors = sorted(validator.iter_errors(normalized), key=lambda item: list(item.absolute_path))
    if errors:
        error = errors[0]
        path = ".".join(str(part) for part in error.absolute_path)
        detail = f"{path}: {error.message}" if path else error.message
        raise ValueError(f"卡片 payload 校验失败: {detail}")

    try:
        serialized = json.dumps(
            normalized,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"卡片 payload 必须可编码为标准 JSON: {exc}") from exc
    payload_bytes = len(serialized.encode("utf-8"))
    if payload_bytes > max_payload_bytes:
        raise ValueError(
            f"卡片 payload 大小 {payload_bytes} bytes，超过限制 {max_payload_bytes} bytes"
        )
    return normalized
