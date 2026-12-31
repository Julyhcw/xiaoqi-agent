"""
文件型记忆工具。
"""
from __future__ import annotations

import config
from storage.file_memory_manager import get_file_memory_manager


def register_memory_tools(registry, user_id: str):
    """注册当前用户的记忆检索工具。"""
    if not getattr(config, "MEMORY_TOOLS_ENABLED", True):
        registry.unregister("memory_search")
        return False

    def memory_search(query: str, max_results: int = None, min_score: float = None) -> str:
        manager = get_file_memory_manager()
        return manager.search_text(
            user_id,
            query=query,
            max_results=max_results or config.MEMORY_SEARCH_MAX_RESULTS,
            min_score=config.MEMORY_AUTO_SEARCH_MIN_SCORE if min_score is None else min_score,
        )

    registry.register(
        name="memory_search",
        description=(
            "搜索用户长期记忆 Markdown（MEMORY.md 和每日记忆日志）。"
            "回答关于过往工作、决策、偏好、人物、待办或历史上下文的问题前使用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "要检索的记忆查询文本",
                },
                "max_results": {
                    "type": "integer",
                    "description": "最多返回的结果条数",
                    "default": config.MEMORY_SEARCH_MAX_RESULTS,
                    "minimum": 1,
                    "maximum": 10,
                },
                "min_score": {
                    "type": "number",
                    "description": "最低相关性分数，0-1",
                    "default": config.MEMORY_AUTO_SEARCH_MIN_SCORE,
                    "minimum": 0,
                    "maximum": 1,
                },
            },
            "required": ["query"],
        },
        func=memory_search,
    )
    return True
