"""
Skill 渐进式召回工具。

skills_list 提供轻量技能菜单，skill_view 按需查看某个 Skill 的说明或文件。
"""
import re

from permission import Permission


def register_skill_view_tools(registry, skill_manager, permission_service, user_id: str):
    """注册 skills_list / skill_view 到当前 agent 的独立工具表。"""
    if skill_manager is None:
        return

    def _has_skill_permission() -> bool:
        return permission_service.check(user_id, Permission.SKILL_USE)

    def skills_list(category=None):
        if not _has_skill_permission():
            return {"success": False, "error": "无 Skill 使用权限"}
        return {
            "success": True,
            "skills": skill_manager.list_skills(),
            "category": category,
        }

    def skill_view(skill_name: str = None, file_path: str = None):
        if not _has_skill_permission():
            return {"success": False, "error": "无 Skill 使用权限"}
        if not skill_name:
            return {
                "success": False,
                "error_type": "missing_skill_name",
                "error": "缺少 skill_name 参数",
                "retryable": False,
            }
        raw_path = str(file_path or "").strip()
        if raw_path and (
            raw_path in {"skill_view", "tools/skill_view", "tools.skill_view"}
            or re.match(r"^(?:tools[/.])?skill_view(?:\.py)?$", raw_path)
        ):
            return {
                "success": False,
                "error_type": "invalid_file_path",
                "error": (
                    "file_path 必须是 Skill 目录内的相对文件路径，"
                    "例如 SKILL.md、tool_schema.yaml 或 references/<文件名>；"
                    "不能填写工具名 tools/skill_view"
                ),
                "retryable": False,
            }
        return skill_manager.view_skill(skill_name, file_path)

    registry.register(
        name="skills_list",
        description=(
            "查看当前用户可用 Skills 的轻量菜单（name、description、triggers 等）。"
            "注意：系统提示中的 Available Skills 已包含当前全部可用技能菜单，"
            "用户普通询问“有哪些技能”时可直接参考菜单作答，仅需查询分类或确认最新元数据时再调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "可选分类过滤；当前未配置分类时会忽略该参数",
                },
            },
            "required": [],
        },
        func=skills_list,
    )

    registry.register(
        name="skill_view",
        description=(
            "查看指定 Skill 的详细说明或 Skill 目录内文件。必须传 skill_name；"
            "即使要查看当前已选中的 Skill，也必须显式传当前 Skill 名称，不允许传空对象 {}。"
            "不传 file_path 时返回 SKILL.md 正文和资源清单；"
            "传 file_path 时读取相对 Skill 根目录的文件，如 references/<文件名> 或 tool_schema.yaml。"
            "禁止猜测路径，也不要填写 skill_view、tools/skill_view、Python 模块路径或工具名。"
            "读取 Skill 的 references/、scripts/、assets/、SKILL.md、tool_schema.yaml 时必须使用本工具，"
            "不要使用 read_file。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "必填。要查看的 Skill 名称，必须来自 Available Skills 或 skills_list 返回结果；即使查看当前 Skill 也必须填写。",
                },
                "file_path": {
                    "type": "string",
                    "description": (
                        "可选，只能填写相对 Skill 目录的文件路径，例如 SKILL.md、"
                        "tool_schema.yaml、references/<文件名>；禁止填写 tools/skill_view 或工具名"
                    ),
                },
            },
            "required": ["skill_name"],
        },
        func=skill_view,
    )
