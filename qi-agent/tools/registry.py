"""
工具注册总入口
"""
import config
from tools.base import ToolRegistry, get_registry
from tools.system_tools import register_system_tools
from tools.user_tools import register_user_tools
from tools.web_search_tools import register_web_search_tools


DISABLED_BASE_TOOLS = {"http_request", "plan_scheduled_task"}


def _unregister_disabled_base_tools(registry: ToolRegistry):
    for tool_name in DISABLED_BASE_TOOLS:
        registry.unregister(tool_name)


def _register_common_tools(registry: ToolRegistry) -> ToolRegistry:
    _unregister_disabled_base_tools(registry)
    register_system_tools(registry)
    _unregister_disabled_base_tools(registry)

    register_user_tools(registry)
    register_web_search_tools(registry)

    if getattr(config, "VOICE_ASSISTANT_MODE", False):
        # 语音桌面模式下裁剪终端/内部上下文工具，减小 Tool Schema 体积以降低首字延迟
        registry.unregister("exec_command")
        registry.unregister("get_request_context")

    return registry


def register_all_tools():
    """注册所有基础工具到全局注册表（服务启动时调用一次）

    注意：不注册文件工具（file_tools），文件工具由 per-agent registry
    通过 register_restricted_file_tools() 按用户权限注册。
    """
    return _register_common_tools(get_registry())


def create_agent_registry() -> ToolRegistry:
    """创建独立的 per-agent ToolRegistry，避免多用户并发时共享全局注册表产生竞争。

    注册 system、web_search、user_tools 等非受限基础工具。
    受限工具（file、cmd）由调用方按用户权限单独注册到此返回的实例。
    """
    return _register_common_tools(ToolRegistry())


def get_all_tools():
    """获取所有已注册的工具"""
    return get_registry().to_openai_tools()
