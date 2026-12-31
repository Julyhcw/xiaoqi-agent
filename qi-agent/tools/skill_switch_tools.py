"""Model-facing control tool for request-scoped Skill switching."""

from typing import Iterable


SWITCH_SKILL_TOOL_NAME = "switch_skill"


def _switch_targets(available_skill_names: Iterable[str], current_skill_name: str):
    current = str(current_skill_name or "").strip().lower()
    targets = []
    seen = set()
    for raw_name in available_skill_names or []:
        name = str(raw_name or "").strip()
        key = name.lower()
        if not name or key == current or key in seen:
            continue
        seen.add(key)
        targets.append(name)
    return targets


def register_switch_skill_tool(
    registry,
    *,
    available_skill_names,
    current_skill_name: str,
) -> bool:
    """Register switch_skill when the request has a valid Skill target."""
    targets = _switch_targets(available_skill_names, current_skill_name)
    if not targets:
        registry.unregister(SWITCH_SKILL_TOOL_NAME)
        return False

    registry.register(
        name=SWITCH_SKILL_TOOL_NAME,
        description=(
            "加载或切换到某个可用 Skill。"
            "适用场景：(1) 尚未选择 Skill 且用户任务需要某个可用 Skill 时，加载该 Skill；"
            "(2) 当前 Skill 不适合当前任务，或已完成当前 Skill 的步骤并需要借助另一个 Skill 继续链式处理时，切换到目标 Skill。"
            "普通问答无需 Skill 或目标 Skill 不明确时不要调用；目标必须来自当前可用候选。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "enum": targets,
                    "description": "目标 Skill 的准确名称，必须来自当前可用候选。",
                },
                "reason": {
                    "type": "string",
                    "description": "当前 Skill 不适合处理该任务的简短原因。",
                },
            },
            "required": ["skill_name"],
            "additionalProperties": False,
        },
        func=lambda **_: "[错误] switch_skill 必须由 Agent 控制层执行",
    )
    return True


__all__ = ["SWITCH_SKILL_TOOL_NAME", "register_switch_skill_tool"]
