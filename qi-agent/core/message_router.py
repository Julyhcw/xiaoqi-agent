"""
极简消息路由层（薄编排主干）。

仅保留两项确定性职责：
- 显式 `/skill_name 任务` 或 `/[skill name] 任务` 直接预选对应 Skill（无任务时返回 Skill 说明）
- 其余全部消息直通主 Agent（ROUTE_PASS_THROUGH），零前置分类 LLM、零 active_task 强锁，
  由主模型查看可用 Skill 目录并通过 `switch_skill` 自主选/切/串联 Skill。
"""
import time
from typing import Dict, List, Optional

from core.logging_config import get_logger


ROUTE_PASS_THROUGH = "pass_through"
ROUTE_SKILL_SUPPORTED = "skill_supported"
ROUTE_SKILL_INFO = "skill_info"
ROUTE_CONTINUE_ACTIVE_TASK = "continue_active_task"
ROUTE_WORK_UNSUPPORTED = "work_unsupported"
ROUTE_NON_WORK = "non_work"


def _elapsed_ms(started_at: float) -> int:
    return int((time.monotonic() - started_at) * 1000)


def _route(
    route_type: str,
    matched_skill: Optional[str] = None,
    response_text: str = "",
    reason: str = "",
    task_text: str = "",
) -> Dict:
    return {
        "route_type": route_type,
        "matched_skill": matched_skill,
        "response_text": response_text,
        "reason": reason,
        "task_text": task_text,
        "should_intercept": route_type in {
            ROUTE_WORK_UNSUPPORTED,
            ROUTE_NON_WORK,
            ROUTE_SKILL_INFO,
        },
    }


async def route_message(
    user_id: str,
    user_message: str,
    skills_path: str,
    session_metadata: Dict = None,
    context_messages: List[Dict] = None,
    *,
    use_legacy_global: bool = True,
    requested_role: str = "",
    requested_path: str = "",
) -> Dict:
    """极简直通路由：仅解析显式 `/skill_name` 命令，其余消息一律直通主模型。"""
    started_at = time.monotonic()
    logger = get_logger("message_router")

    text = (user_message or "").strip()
    if text.startswith("/"):
        phase_started_at = time.monotonic()
        try:
            skills = await _load_available_skills(
                user_id,
                skills_path,
                use_legacy_global=use_legacy_global,
            )
        except TypeError:
            skills = await _load_available_skills(user_id, skills_path)
        logger.info(
            f"ROUTE_PHASE name=load_available_skills elapsed_ms={_elapsed_ms(phase_started_at)} "
            f"user={user_id} skills={len(skills)}"
        )
        slash_route = _match_slash_skill(user_message, skills)
        if slash_route:
            logger.info(
                f"ROUTE_DONE route_type={slash_route['route_type']} reason={slash_route.get('reason', '')} "
                f"elapsed_ms={_elapsed_ms(started_at)} user={user_id}"
            )
            return slash_route

    result = _route(ROUTE_PASS_THROUGH, reason="direct_pass_through")
    logger.info(
        f"ROUTE_DONE route_type={result['route_type']} reason={result['reason']} "
        f"elapsed_ms={_elapsed_ms(started_at)} user={user_id}"
    )
    return result


def build_forced_skill_instruction(route_result: Dict, active_skill_name: str = "") -> str:
    """仅为显式 `/skill_name` 路由生成约束指令；模型自选 `switch_skill` 不强绑。"""
    matched_skill = route_result.get("matched_skill")
    if route_result.get("route_type") not in {ROUTE_SKILL_SUPPORTED, ROUTE_CONTINUE_ACTIVE_TASK}:
        return ""
    if str(route_result.get("reason") or "").strip() == "model_requested_switch":
        return ""
    if not matched_skill:
        return ""

    return (
        "\n\n## Routed Skill Request\n"
        f"本轮请求已明确指定使用 Skill `{matched_skill}`。"
        "如果 system prompt 中包含 `Selected Skill`，直接按该 Skill 的说明继续；"
        "优先调用已注册的 Skill 专用业务工具，其次才使用 `skill_exec_command`。"
        "若后续步骤需要配合其他可用 Skill，可调用 `switch_skill` 切换。"
        "不要编造未注册的工具、脚本或业务结果。"
    )


def _match_slash_skill(user_message: str, skills: List[Dict]) -> Optional[Dict]:
    """解析 `/skill task` 和 `/[skill name] task`。无 task 时返回 skill 信息。"""
    text = (user_message or "").strip()
    if not text.startswith("/") or not skills:
        return None

    body = text[1:].strip()
    if not body:
        return None

    if body.startswith("["):
        end = body.find("]")
        if end <= 1:
            return None
        skill_name = body[1:end].strip()
        task_text = body[end + 1:].strip()
    else:
        parts = body.split(maxsplit=1)
        skill_name = parts[0].strip()
        task_text = parts[1].strip() if len(parts) > 1 else ""

    if not skill_name:
        return None

    by_name = {
        str(skill.get("name") or "").strip().lower(): skill
        for skill in skills
        if str(skill.get("name") or "").strip()
    }
    skill = by_name.get(skill_name.lower())
    if not skill:
        return None

    matched_name = str(skill.get("name") or "").strip()
    if task_text:
        return _route(
            ROUTE_SKILL_SUPPORTED,
            matched_skill=matched_name,
            reason="slash skill match",
            task_text=task_text,
        )

    triggers = skill.get("triggers") or []
    trigger_text = f"\n触发词: {', '.join(str(item) for item in triggers)}" if triggers else ""
    return _route(
        ROUTE_SKILL_INFO,
        matched_skill=matched_name,
        response_text=(
            f"Skill `{matched_name}`\n"
            f"描述: {skill.get('description') or '无描述'}"
            f"{trigger_text}\n\n"
            f"使用方式: `/{matched_name} 你的任务` 或 `/[{matched_name}] 你的任务`"
        ),
        reason="slash skill info",
    )


async def _load_available_skills(
    user_id: str,
    skills_path: str,
    *,
    use_legacy_global: bool = True,
) -> List[Dict]:
    try:
        from skill_engine.skill_manager import get_skill_manager

        try:
            skill_manager = get_skill_manager(
                user_id,
                skills_path,
                use_legacy_global=use_legacy_global,
            )
        except TypeError:
            skill_manager = get_skill_manager(user_id, skills_path)
        await skill_manager.discover_skills(
            skills_path,
            force=False,
            global_skills_path="" if not use_legacy_global else None,
        )
        return [
            {
                "name": skill.name,
                "description": skill.description or "",
                "triggers": skill.triggers or [],
            }
            for skill in skill_manager.get_all_skills()
        ]
    except Exception as exc:
        get_logger("message_router").warning(f"读取 Skills 失败，跳过 slash 匹配: {exc}")
        return []
