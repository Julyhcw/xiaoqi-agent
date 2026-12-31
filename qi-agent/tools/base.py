"""
工具基类和注册表
"""
from typing import Dict, List, Callable, Any, Optional, Tuple
from dataclasses import dataclass, field
import inspect
import json

try:
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - jsonschema is a project dependency
    Draft202012Validator = None

_INVALID_SCHEMA_SENTINEL = object()
_MAX_SCHEMA_ERRORS = 12


def sanitize_tool_parameters_schema(parameters: Optional[Dict]) -> Dict:
    """移除内部控制键（以 `_` 开头），返回可发给 LLM 和 JSON Schema 校验器的干净 Schema。"""
    if not isinstance(parameters, dict):
        return {}
    return {
        key: value
        for key, value in parameters.items()
        if not str(key).startswith("_")
    }


def _format_jsonschema_path(error) -> str:
    parts: List[str] = []
    for segment in getattr(error, "absolute_path", ()):
        if isinstance(segment, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{segment}]"
            else:
                parts.append(f"[{segment}]")
        else:
            parts.append(str(segment))
    return ".".join(parts) if parts else "<root>"


def _apply_strict_nested_object_rules(node: Any) -> Any:
    """对显式声明了非空 properties 且未指定 additionalProperties 的对象节点，默认禁止未知键。"""
    if isinstance(node, list):
        return [_apply_strict_nested_object_rules(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: _apply_strict_nested_object_rules(v) for k, v in node.items()}
    props = out.get("properties")
    if (
        isinstance(props, dict)
        and len(props) > 0
        and "additionalProperties" not in out
        and "patternProperties" not in out
    ):
        out["additionalProperties"] = False
    return out


def _compile_strict_validator(parameters: Optional[Dict]):
    if Draft202012Validator is None:
        return _INVALID_SCHEMA_SENTINEL
    clean_schema = sanitize_tool_parameters_schema(parameters)
    if not clean_schema:
        return _INVALID_SCHEMA_SENTINEL
    strict_schema = _apply_strict_nested_object_rules(clean_schema)
    try:
        Draft202012Validator.check_schema(strict_schema)
        return Draft202012Validator(strict_schema)
    except Exception:
        return _INVALID_SCHEMA_SENTINEL


def validate_strict_schema_errors(
    parameters: Optional[Dict],
    arguments: Dict[str, Any],
    *,
    validator: Any = None,
) -> Tuple[List[Dict[str, str]], Any]:
    """使用 Draft202012Validator 递归校验工具参数，返回 (errors, compiled_validator)。

    Schema 本身非法时安全降级返回空错误列表，绝不抛异常阻断调用。
    """
    compiled = validator
    if compiled is None:
        compiled = _compile_strict_validator(parameters)
    if compiled is _INVALID_SCHEMA_SENTINEL or compiled is None:
        return [], compiled

    try:
        raw_errors = list(compiled.iter_errors(arguments))
    except Exception:
        return [], _INVALID_SCHEMA_SENTINEL

    if not raw_errors:
        return [], compiled

    formatted: List[Dict[str, str]] = []
    for err in raw_errors:
        formatted.append({
            "path": _format_jsonschema_path(err),
            "message": str(getattr(err, "message", err)),
        })
    formatted.sort(key=lambda item: (item["path"], item["message"]))
    return formatted[:_MAX_SCHEMA_ERRORS], compiled


@dataclass
class Tool:
    """工具定义"""
    name: str
    description: str
    parameters: Dict
    func: Callable
    _strict_validator: Any = field(default=None, init=False, repr=False, compare=False)
    
    def to_openai_format(self) -> Dict:
        """转换为 OpenAI Function Calling 格式"""
        parameters = sanitize_tool_parameters_schema(self.parameters)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters
            }
        }


class ToolRegistry:
    """工具注册表"""
    
    def __init__(self):
        self.tools: Dict[str, Tool] = {}
    
    def register(
        self,
        name: str,
        description: str,
        parameters: Dict,
        func: Callable
    ):
        """注册一个工具"""
        self.tools[name] = Tool(name, description, parameters, func)
    
    def get(self, name: str) -> Optional[Tool]:
        """获取工具"""
        return self.tools.get(name)

    def unregister(self, name: str) -> bool:
        """注销工具，返回是否存在并被删除"""
        return self.tools.pop(name, None) is not None
    
    def list_all(self) -> List[Tool]:
        """列出所有工具"""
        return list(self.tools.values())
    
    def to_openai_tools(self) -> List[Dict]:
        """转换为 OpenAI 工具格式"""
        return [tool.to_openai_format() for tool in self.tools.values()]

    def get_tool_descriptions(self) -> str:
        """返回已注册工具的自然语言概览，追加到 system prompt 末尾。"""
        if not self.tools:
            return ""
        lines = ["## 可用工具概览"]
        for tool in self.tools.values():
            # 取 description 的第一句话，避免过长
            desc = (tool.description or "").split("\n")[0].strip()
            lines.append(f"- **{tool.name}**: {desc}")
        return "\n".join(lines)
    
    def _prepare_execution(self, name: str, arguments: Dict):
        """校验工具存在性与参数，返回 (tool, filtered_args, error_str)。"""
        tool = self.get(name)
        if not tool:
            return None, None, f"[错误] 未找到工具：{name}"

        internal_args = {k: v for k, v in arguments.items() if k.startswith("_")}
        public_args = {k: v for k, v in arguments.items() if not k.startswith("_")}
        allowed_keys = set(tool.parameters.get("properties", {}).keys())
        allowed_keys.update(tool.parameters.get("_internal_properties", {}).keys())
        if allowed_keys:
            extra_keys = set(public_args.keys()) - allowed_keys
            if extra_keys:
                return (
                    None,
                    None,
                    f"[错误] 工具 '{name}' 不接受以下参数: {', '.join(sorted(extra_keys))}。有效参数: {', '.join(sorted(allowed_keys))}",
                )

        if (tool.parameters or {}).get("_enforce_required") is True:
            required_keys = {
                str(key).strip()
                for key in (tool.parameters or {}).get("required", [])
                if str(key).strip()
            }
            missing_keys = sorted(key for key in required_keys if key not in public_args)
            if missing_keys:
                valid_keys = ", ".join(sorted(allowed_keys)) or "无"
                return (
                    None,
                    None,
                    json.dumps(
                        {
                            "success": False,
                            "status": "error",
                            "error_type": "missing_required_parameter",
                            "retryable": True,
                            "tool": name,
                            "missing_fields": missing_keys,
                            "message": (
                                f"工具 '{name}' 缺少必填参数: {', '.join(missing_keys)}。"
                                f"有效参数: {valid_keys}"
                            ),
                        },
                        ensure_ascii=False,
                    ),
                )

        if (tool.parameters or {}).get("_strict_schema") is True:
            schema_errors, compiled = validate_strict_schema_errors(
                tool.parameters,
                public_args,
                validator=tool._strict_validator,
            )
            tool._strict_validator = compiled
            if schema_errors:
                return (
                    None,
                    None,
                    json.dumps(
                        {
                            "success": False,
                            "status": "error",
                            "error_type": "schema_validation_failed",
                            "retryable": True,
                            "tool": name,
                            "errors": schema_errors,
                            "message": (
                                f"工具 '{name}' 参数校验失败，请按 Schema 修正后重试或向用户追问缺失必填参数。"
                            ),
                        },
                        ensure_ascii=False,
                    ),
                )

        return tool, {**public_args, **internal_args}, None

    @staticmethod
    def _format_result(result: Any) -> str:
        if isinstance(result, (dict, list)):
            return json.dumps(result, ensure_ascii=False, default=str)
        return str(result)

    def execute(self, name: str, arguments: Dict) -> str:
        """执行同步工具"""
        tool, filtered, error = self._prepare_execution(name, arguments)
        if error is not None:
            return error
        try:
            return self._format_result(tool.func(**filtered))
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"

    async def execute_async(self, name: str, arguments: Dict) -> str:
        """执行异步或同步工具（兼容 async def 工具函数）。"""
        tool, filtered, error = self._prepare_execution(name, arguments)
        if error is not None:
            return error
        try:
            result = tool.func(**filtered)
            if inspect.isawaitable(result):
                result = await result
            return self._format_result(result)
        except Exception as e:
            return f"[错误] {type(e).__name__}: {str(e)}"


# 全局注册表
_global_registry = None


def get_registry() -> ToolRegistry:
    """获取全局工具注册表"""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry
