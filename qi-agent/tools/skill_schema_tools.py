"""
Skill 专用工具 schema 支持。

Skill 可以在目录下提供 tool_schema.yaml，将业务参数映射为稳定的
skill_exec_command 调用，避免模型直接拼 CLI、脚本路径、内部执行目录或 JSON 字符串。
"""
import json
import contextvars
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from core.logging_config import get_logger
from core.request_context import get_request_log_prefix
from permission import Permission
from tools.base import validate_strict_schema_errors
from tools.restricted_cmd_tools import RestrictedCmdTools
from tools.skill_exec_approval import explain_skill_exec_approval_requirement


logger = get_logger("skill_schema_tools")

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$")
_SCHEMA_FILENAMES = ("tool_schema.yaml", "tool_schema.yml")
_RESERVED_TOOL_NAMES = {
    "skills_list",
    "skill_view",
    "exec_command",
    "skill_exec_command",
    "skill_write_file",
    "skill_mkdir",
    "finish",
    "emit_card",
}
_SKILL_EXEC_METADATA_KEY = "_skill_exec"
_APPROVED_SKILL_EXEC_PLAN_IDS = contextvars.ContextVar(
    "approved_skill_exec_plan_ids",
    default=frozenset(),
)


@dataclass
class SkillSchemaRegistrationResult:
    schema_present: bool = False
    registered_tools: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def mark_skill_exec_plan_approved(plan_id: str):
    clean_plan_id = str(plan_id or "").strip()
    current = set(_APPROVED_SKILL_EXEC_PLAN_IDS.get() or frozenset())
    if clean_plan_id:
        current.add(clean_plan_id)
    return _APPROVED_SKILL_EXEC_PLAN_IDS.set(frozenset(current))


def reset_skill_exec_plan_approved(token) -> None:
    _APPROVED_SKILL_EXEC_PLAN_IDS.reset(token)


def _is_skill_exec_plan_approved(plan_id: str) -> bool:
    clean_plan_id = str(plan_id or "").strip()
    return bool(clean_plan_id and clean_plan_id in (_APPROVED_SKILL_EXEC_PLAN_IDS.get() or frozenset()))


def _find_schema_file(skill_dir: str) -> Optional[Path]:
    root = Path(skill_dir)
    for filename in _SCHEMA_FILENAMES:
        candidate = root / filename
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _load_schema(skill_dir: str) -> Dict:
    schema_file = _find_schema_file(skill_dir)
    if not schema_file:
        return {}
    with open(schema_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{schema_file.name} 顶层必须是对象")
    return data


def _get_value(data: Dict, expr: str):
    field = expr[1:] if expr.startswith("$") else expr
    if not field:
        return None
    current = data
    for part in field.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _resolve_value(value, arguments: Dict):
    if isinstance(value, str):
        if value.startswith("$") and value.count("$") == 1 and value[1:].replace(".", "").replace("_", "").isalnum():
            return _get_value(arguments, value)

        def replace_var(match):
            resolved = _get_value(arguments, match.group(0))
            if resolved is None:
                return ""
            if isinstance(resolved, (dict, list)):
                return json.dumps(resolved, ensure_ascii=False)
            return str(resolved)

        return re.sub(r"\$[a-zA-Z_][a-zA-Z0-9_.]*", replace_var, value)

    if isinstance(value, list):
        return [_resolve_value(item, arguments) for item in value]

    if isinstance(value, dict):
        return {key: _resolve_value(item, arguments) for key, item in value.items()}

    return value


def _omit_null_values(value):
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            resolved = _omit_null_values(item)
            if resolved is not None:
                cleaned[key] = resolved
        return cleaned

    if isinstance(value, list):
        cleaned = []
        for item in value:
            resolved = _omit_null_values(item)
            if resolved is not None:
                cleaned.append(resolved)
        return cleaned

    return value


def _to_cli_arg(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _render_arg_item(item, arguments: Dict) -> List[str]:
    if isinstance(item, str):
        return [_to_cli_arg(_resolve_value(item, arguments))]

    if isinstance(item, (int, float, bool)):
        return [_to_cli_arg(item)]

    if not isinstance(item, dict):
        return [_to_cli_arg(item)]

    if "json" in item:
        resolved = _omit_null_values(_resolve_value(item["json"], arguments))
        if resolved is None:
            return [""]
        return [json.dumps(resolved, ensure_ascii=False)]

    if "join" in item:
        spec = item.get("join") or {}
        value = _resolve_value(spec.get("value"), arguments)
        sep = str(spec.get("sep", ","))
        if value is None:
            return [""]
        if isinstance(value, list):
            return [sep.join(_to_cli_arg(v) for v in value)]
        return [_to_cli_arg(value)]

    if "if" in item:
        spec = item.get("if") or {}
        field = spec.get("field")
        current = _get_value(arguments, f"${field}") if field else None
        matched = False
        if "equals" in spec:
            matched = current == spec.get("equals")
        elif spec.get("exists"):
            matched = current is not None and current != ""
        else:
            matched = bool(current)
        branch = spec.get("then" if matched else "else", [])
        return _render_args(branch, arguments)

    return [_to_cli_arg(_resolve_value(item, arguments))]


def _is_option_flag(arg: str) -> bool:
    return isinstance(arg, str) and arg.startswith("-") and arg not in {"-", "--"} and "=" not in arg


def _is_empty_option_assignment(arg: str) -> bool:
    return isinstance(arg, str) and arg.startswith("-") and "=" in arg and arg.split("=", 1)[1] == ""


def _render_args(template, arguments: Dict) -> List[str]:
    if template is None:
        return []
    items = template if isinstance(template, list) else [template]
    rendered = []
    for item in items:
        for arg in _render_arg_item(item, arguments):
            if arg == "":
                if rendered and _is_option_flag(rendered[-1]):
                    rendered.pop()
                continue
            if _is_empty_option_assignment(arg):
                continue
            rendered.append(arg)
    return rendered


def _apply_defaults(parameters: Dict, arguments: Dict) -> Dict:
    merged = dict(arguments or {})
    for name, schema in (parameters.get("properties") or {}).items():
        if name not in merged and isinstance(schema, dict) and "default" in schema:
            merged[name] = deepcopy(schema["default"])
    return merged


def _type_matches(value, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def _type_label(expected_type: str) -> str:
    return {
        "string": "字符串",
        "array": "数组",
        "object": "对象",
        "boolean": "布尔值",
        "integer": "整数",
        "number": "数字",
    }.get(expected_type, expected_type)


def _validate_value(name: str, value, schema: Dict) -> List[str]:
    errors = []
    expected_type = schema.get("type")
    if expected_type and not _type_matches(value, expected_type):
        errors.append(f"{name} 必须是{_type_label(expected_type)}")

    enum = schema.get("enum")
    if enum and value not in enum:
        errors.append(f"{name} 只允许: {', '.join(str(item) for item in enum)}")

    if expected_type == "array" and isinstance(value, list):
        item_schema = schema.get("items") or {}
        item_type = item_schema.get("type")
        if item_type:
            invalid_type_indexes = [
                str(index)
                for index, item in enumerate(value)
                if not _type_matches(item, item_type)
            ]
            if invalid_type_indexes:
                errors.append(
                    f"{name} 第 {', '.join(invalid_type_indexes)} 项必须是{_type_label(item_type)}"
                )
        item_enum = item_schema.get("enum")
        if item_enum:
            invalid = [item for item in value if item not in item_enum]
            if invalid:
                errors.append(
                    f"{name} 包含不支持的值: {', '.join(str(item) for item in invalid)}；"
                    f"允许: {', '.join(str(item) for item in item_enum)}"
                )

    return errors


def _validate_arguments(tool_name: str, parameters: Dict, arguments: Dict) -> Tuple[bool, str, Dict]:
    parameters = parameters or {"type": "object", "properties": {}}
    arguments = _apply_defaults(parameters, arguments)
    properties = parameters.get("properties") or {}
    required = parameters.get("required") or []
    errors = []

    for name in required:
        if name not in arguments or arguments[name] in (None, ""):
            errors.append(f"缺少必填参数: {name}")

    extra = sorted(set(arguments.keys()) - set(properties.keys()))
    if extra:
        errors.append(f"不支持的参数: {', '.join(extra)}")

    for name, value in arguments.items():
        schema = properties.get(name)
        if isinstance(schema, dict):
            errors.extend(_validate_value(name, value, schema))

    if not errors:
        deep_errors, _ = validate_strict_schema_errors(parameters, arguments)
        for err in deep_errors:
            errors.append(f"{err['path']}: {err['message']}")

    if errors:
        return False, f"[错误] Skill 专用工具 '{tool_name}' 参数错误：{'；'.join(errors)}", arguments
    return True, "", arguments


def build_skill_schema_exec_args(
    tool_name: str,
    tool_parameters: Dict,
    arguments: Dict,
) -> Tuple[bool, str, Dict]:
    """Resolve a schema tool call into the underlying skill_exec_command args."""
    ok, error, normalized = normalize_skill_schema_arguments(
        tool_name,
        tool_parameters,
        arguments,
    )
    if not ok:
        return False, error, {}

    metadata = (tool_parameters or {}).get(_SKILL_EXEC_METADATA_KEY) or {}

    script = str(metadata.get("script") or "").strip()
    if not script:
        return False, f"[错误] Skill 专用工具 '{tool_name}' 未配置 script", {}
    is_cli = "/" not in script and "\\" not in script and not script.endswith(".py")

    exec_args = {
        "target_type": "cli" if is_cli else "script",
        "args": _render_args(metadata.get("arg_template", []), normalized),
        "timeout": int(metadata.get("timeout") or 30),
        "_skill_exec_cwd": str(metadata.get("skill_dir") or "").strip(),
    }
    if is_cli:
        exec_args["cli_name"] = script
    else:
        exec_args["script"] = script
    return True, "", exec_args


def normalize_skill_schema_arguments(
    tool_name: str,
    tool_parameters: Dict,
    arguments: Dict,
) -> Tuple[bool, str, Dict]:
    """Validate Schema tool arguments and return defaults-applied business values."""
    metadata = (tool_parameters or {}).get(_SKILL_EXEC_METADATA_KEY) or {}
    if not isinstance(metadata, dict):
        return False, f"[错误] Skill 专用工具 '{tool_name}' 缺少执行元数据", {}

    parameters = metadata.get("parameters") or {"type": "object", "properties": {}}
    public_args = {k: v for k, v in (arguments or {}).items() if not str(k).startswith("_")}
    return _validate_arguments(tool_name, parameters, public_args)


def _build_tool_func(
    *,
    tool_name: str,
    tool_config: Dict,
    skill_dir: str,
    user_id: str,
    permission_service,
    skill_guard,
):
    parameters = tool_config.get("parameters") or {"type": "object", "properties": {}}
    command = tool_config.get("command") or {}
    script = str(tool_config.get("script") or command.get("script") or "").strip()
    timeout = int(tool_config.get("timeout") or command.get("timeout") or 30)
    arg_template = command.get("args", [])
    side_effect = tool_config.get("side_effect", False)

    metadata = {
        "script": script,
        "timeout": timeout,
        "arg_template": arg_template,
        "skill_dir": str(Path(skill_dir).resolve()),
        "parameters": parameters,
        "side_effect": side_effect,
    }

    def _func(**kwargs):
        if not permission_service.check(user_id, Permission.SKILL_USE):
            return "[错误] 无 Skill 使用权限"

        progress_callback = kwargs.get("_progress_callback")
        ok, error, exec_args = build_skill_schema_exec_args(tool_name, {
            _SKILL_EXEC_METADATA_KEY: metadata,
        }, kwargs)
        if not ok:
            return error

        plan_input = kwargs.get("_skill_exec_plan_input")
        plan_id = str(kwargs.get("_skill_exec_approval_plan_id") or "").strip()
        approval_resolved = (
            bool(kwargs.get("_skill_exec_approval_resolved"))
            and isinstance(plan_input, dict)
            and bool(plan_id)
            and _is_skill_exec_plan_approved(plan_id)
        )
        approval_required, approval_reason = explain_skill_exec_approval_requirement(exec_args)
        if approval_required and not approval_resolved:
            logger.warning(
                f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_APPROVAL_REQUIRED_DIRECT_BLOCK "
                f"tool={tool_name} target={exec_args.get('cli_name') or exec_args.get('script')} reason={approval_reason}"
            )
            return "[错误] Skill 专用工具需要执行确认，请通过 agent 审批流程执行，不能直接绕过审批。"

        if approval_resolved:
            planned_exec_args = dict(exec_args)
            planned_exec_args.update({
                key: deepcopy(value)
                for key, value in plan_input.items()
                if key in {"target_type", "cli_name", "script", "args", "timeout", "_skill_exec_cwd", "pipeline"}
            })
            exec_args = planned_exec_args

        logger.info(
            f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_TOOL_EXEC "
            f"tool={tool_name} target={exec_args.get('cli_name') or exec_args.get('script')} "
            f"args={exec_args['args']} execution_dir={exec_args.get('_skill_exec_cwd')}"
        )
        executor = RestrictedCmdTools(
            permission_service=permission_service,
            allow_all=True,
            skill_guard=skill_guard,
        )
        return executor.skill_exec_command(
            user_id,
            target_type=exec_args["target_type"],
            cli_name=exec_args.get("cli_name"),
            script=exec_args.get("script"),
            args=exec_args["args"],
            timeout=exec_args["timeout"],
            _skill_exec_cwd=exec_args.get("_skill_exec_cwd"),
            pipeline=exec_args.get("pipeline"),
            _progress_callback=progress_callback,
        )

    return _func


def register_skill_schema_tools_detailed(
    registry,
    *,
    skill_dir: str,
    user_id: str,
    permission_service,
    skill_guard,
    skill_side_effect: bool = False,
) -> SkillSchemaRegistrationResult:
    """注册 Skill schema 工具，并返回文件、成功工具和错误明细。"""
    result = SkillSchemaRegistrationResult()
    if not skill_dir:
        return result
    if not isinstance(skill_side_effect, bool):
        skill_side_effect = False

    schema_file = _find_schema_file(skill_dir)
    if not schema_file:
        return result
    result.schema_present = True

    try:
        schema = _load_schema(skill_dir)
    except Exception as exc:
        logger.warning(f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_LOAD_FAIL skill_dir={skill_dir} error={exc}")
        result.errors.append(f"tool_schema.yaml 解析失败: {exc}")
        return result

    tools = schema.get("tools") or []
    if not isinstance(tools, list):
        logger.warning(f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_INVALID skill_dir={skill_dir} tools 必须是数组")
        result.errors.append("tools 必须是数组")
        return result
    if not tools:
        result.errors.append("tools 为空")
        return result

    for index, tool_config in enumerate(tools):
        if not isinstance(tool_config, dict):
            result.errors.append(f"第 {index} 个工具配置必须是对象")
            continue
        name = str(tool_config.get("name") or "").strip()
        if not name or not _TOOL_NAME_RE.match(name):
            logger.warning(f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_SKIP_INVALID_TOOL_NAME skill_dir={skill_dir} name={name}")
            result.errors.append(f"非法工具名: {name or '<empty>'}")
            continue
        if name in _RESERVED_TOOL_NAMES:
            logger.warning(f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_SKIP_RESERVED_TOOL_NAME skill_dir={skill_dir} name={name}")
            result.errors.append(f"保留工具名: {name}")
            continue
        if registry.get(name):
            logger.warning(f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_SKIP_DUPLICATE_TOOL name={name}")
            result.errors.append(f"工具名已注册: {name}")
            continue

        side_effect_configured = "side_effect" in tool_config
        configured_side_effect = tool_config.get("side_effect")
        if side_effect_configured and not isinstance(configured_side_effect, bool):
            result.errors.append(f"工具 {name} 的 side_effect 必须是布尔值")
            continue
        side_effect = configured_side_effect if side_effect_configured else skill_side_effect

        command = tool_config.get("command")
        if command is None:
            command = {}
        if not isinstance(command, dict):
            result.errors.append(f"工具 {name} 的 command 必须是对象")
            continue

        script = str(tool_config.get("script") or command.get("script") or "").strip()
        if not script:
            result.errors.append(f"工具 {name} 缺少 script")
            continue

        raw_timeout = tool_config.get("timeout") or command.get("timeout") or 30
        try:
            timeout = int(raw_timeout)
        except (TypeError, ValueError):
            result.errors.append(f"工具 {name} 的 timeout 必须是整数")
            continue

        parameters = tool_config.get("parameters")
        if parameters is None:
            parameters = {"type": "object", "properties": {}}
        if not isinstance(parameters, dict):
            logger.warning(f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_SKIP_INVALID_PARAMETERS name={name}")
            result.errors.append(f"工具 {name} 的 parameters 必须是对象")
            continue

        registry_parameters = deepcopy(parameters)
        registry_parameters[_SKILL_EXEC_METADATA_KEY] = {
            "script": script,
            "timeout": timeout,
            "arg_template": command.get("args", []),
            "skill_dir": str(Path(skill_dir).resolve()),
            "parameters": parameters,
            "side_effect": side_effect,
            "side_effect_configured": side_effect_configured,
        }

        try:
            registry.register(
                name=name,
                description=str(tool_config.get("description") or f"执行 Skill 专用工具 {name}"),
                parameters=registry_parameters,
                func=_build_tool_func(
                    tool_name=name,
                    tool_config=tool_config,
                    skill_dir=str(Path(skill_dir).resolve()),
                    user_id=user_id,
                    permission_service=permission_service,
                    skill_guard=skill_guard,
                ),
            )
            result.registered_tools.append(name)
        except Exception as exc:
            logger.warning(
                f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_REGISTER_FAIL "
                f"skill_dir={skill_dir} name={name} error={exc}"
            )
            result.errors.append(f"工具 {name} 注册失败: {exc}")

    if result.registered_tools:
        logger.info(
            f"{get_request_log_prefix()}🎯 SKILL_SCHEMA_TOOLS_REGISTERED "
            f"skill_dir={skill_dir} tools={result.registered_tools}"
        )
    return result


def register_skill_schema_tools(
    registry,
    *,
    skill_dir: str,
    user_id: str,
    permission_service,
    skill_guard,
    skill_side_effect: bool = False,
) -> List[str]:
    """兼容入口：注册 schema 工具并只返回成功工具名。"""
    return register_skill_schema_tools_detailed(
        registry,
        skill_dir=skill_dir,
        user_id=user_id,
        permission_service=permission_service,
        skill_guard=skill_guard,
        skill_side_effect=skill_side_effect,
    ).registered_tools


__all__ = [
    "SkillSchemaRegistrationResult",
    "register_skill_schema_tools",
    "register_skill_schema_tools_detailed",
    "build_skill_schema_exec_args",
    "normalize_skill_schema_arguments",
    "mark_skill_exec_plan_approved",
    "reset_skill_exec_plan_approved",
]
