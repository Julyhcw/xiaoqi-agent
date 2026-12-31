"""
系统工具 - 时间、日期、终端命令
"""
import shlex
import subprocess
import datetime
import calendar
import os
import json
import re
from pathlib import Path
from typing import Dict, List
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import config
from core.request_context import current_request_context


WEEKDAY_ZH = {
    0: "周一",
    1: "周二",
    2: "周三",
    3: "周四",
    4: "周五",
    5: "周六",
    6: "周日",
}


def get_current_datetime() -> Dict[str, str]:
    """获取当前日期和时间。"""
    timezone = "Asia/Shanghai"
    try:
        tz = ZoneInfo(timezone)
        now = datetime.datetime.now(tz)
    except ZoneInfoNotFoundError:
        now = datetime.datetime.now().astimezone()
        timezone = now.tzname() or ""

    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": calendar.day_name[now.weekday()],
        "weekday_zh": WEEKDAY_ZH[now.weekday()],
        "timezone": timezone,
        "timestamp": now.isoformat(),
    }


def _today_in_timezone(timezone: str = "Asia/Shanghai") -> tuple[datetime.date, str]:
    try:
        tz = ZoneInfo(timezone)
        return datetime.datetime.now(tz).date(), timezone
    except ZoneInfoNotFoundError:
        now = datetime.datetime.now().astimezone()
        return now.date(), now.tzname() or ""


def _parse_base_date(base_date: str, timezone: str = "Asia/Shanghai") -> tuple[datetime.date, str]:
    value = str(base_date or "").strip()
    if not value:
        return _today_in_timezone(timezone)
    try:
        return datetime.date.fromisoformat(value[:10]), timezone
    except ValueError:
        raise ValueError("base_date 必须是 YYYY-MM-DD 格式")


def _month_range(year: int, month: int) -> tuple[datetime.date, datetime.date]:
    last_day = calendar.monthrange(year, month)[1]
    return datetime.date(year, month, 1), datetime.date(year, month, last_day)


def _shift_month(year: int, month: int, offset: int) -> tuple[int, int]:
    month_index = year * 12 + (month - 1) + offset
    return month_index // 12, month_index % 12 + 1


def _shift_date_by_months(value: datetime.date, offset: int) -> datetime.date:
    year, month = _shift_month(value.year, value.month, offset)
    day = min(value.day, calendar.monthrange(year, month)[1])
    return datetime.date(year, month, day)


_CHINESE_COUNT_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CHINESE_COUNT_UNITS = {"十": 10, "百": 100, "千": 1000}
_RELATIVE_COUNT_PATTERN = r"[0-9零〇一二两三四五六七八九十百千]+"
_MAX_RELATIVE_DAYS = 36525
_MAX_RELATIVE_MONTHS = 1200


def _parse_relative_count(value: str) -> int | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if not re.fullmatch(r"[零〇一二两三四五六七八九十百千]+", text):
        return None
    if not any(char in _CHINESE_COUNT_UNITS for char in text):
        return int("".join(str(_CHINESE_COUNT_DIGITS[char]) for char in text))

    total = 0
    current_digit = 0
    previous_unit = 10000
    for char in text:
        if char in _CHINESE_COUNT_DIGITS:
            current_digit = _CHINESE_COUNT_DIGITS[char]
            continue
        unit = _CHINESE_COUNT_UNITS[char]
        if unit >= previous_unit:
            return None
        total += (current_digit or 1) * unit
        current_digit = 0
        previous_unit = unit
    return total + current_digit


def _date_range_payload(
    *,
    expression: str,
    base: datetime.date,
    start: datetime.date,
    end: datetime.date,
    timezone: str,
    granularity: str,
) -> Dict[str, object]:
    return {
        "success": True,
        "expression": expression,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "base_date": base.isoformat(),
        "timezone": timezone,
        "semantics": "natural_period",
        "granularity": granularity,
    }


def resolve_relative_date_range(expression: str, base_date: str = "") -> Dict[str, object]:
    """将常见中文相对日期表达式解析为确定的日期范围。"""
    raw_expression = str(expression or "").strip()
    normalized = re.sub(r"\s+", "", raw_expression)
    try:
        base, timezone = _parse_base_date(base_date)
    except ValueError as exc:
        return {
            "success": False,
            "expression": raw_expression,
            "base_date": str(base_date or ""),
            "timezone": "Asia/Shanghai",
            "semantics": "natural_period",
            "error_type": "invalid_base_date",
            "error": str(exc),
        }

    def payload(start: datetime.date, end: datetime.date, granularity: str) -> Dict[str, object]:
        return _date_range_payload(
            expression=raw_expression,
            base=base,
            start=start,
            end=end,
            timezone=timezone,
            granularity=granularity,
        )

    def invalid_range(error: str, user_message: str) -> Dict[str, object]:
        return {
            "success": False,
            "expression": raw_expression,
            "base_date": base.isoformat(),
            "timezone": timezone,
            "semantics": "natural_period",
            "error_type": "invalid_range",
            "error": error,
            "user_message": user_message,
        }

    single_day_offsets = {
        "前天": -2,
        "昨天": -1,
        "昨日": -1,
        "今天": 0,
        "今日": 0,
        "当天": 0,
        "明天": 1,
        "后天": 2,
    }
    if normalized in single_day_offsets:
        day = base + datetime.timedelta(days=single_day_offsets[normalized])
        return payload(day, day, "day")

    week_start = base - datetime.timedelta(days=base.weekday())
    if normalized in {"本周", "这周", "这一周"}:
        return payload(week_start, base, "week")
    if normalized in {"上周", "上一周"}:
        start = week_start - datetime.timedelta(days=7)
        return payload(start, start + datetime.timedelta(days=6), "week")
    if normalized in {"下周", "下一周"}:
        start = week_start + datetime.timedelta(days=7)
        return payload(start, start + datetime.timedelta(days=6), "week")

    if normalized in {"本月", "这个月", "当月"}:
        start = datetime.date(base.year, base.month, 1)
        return payload(start, base, "month")
    if normalized in {"上月", "上个月", "上一月"}:
        year, month = _shift_month(base.year, base.month, -1)
        start, end = _month_range(year, month)
        return payload(start, end, "month")
    if normalized in {"下月", "下个月", "下一月"}:
        year, month = _shift_month(base.year, base.month, 1)
        start, end = _month_range(year, month)
        return payload(start, end, "month")

    if normalized in {"今年", "本年"}:
        return payload(datetime.date(base.year, 1, 1), base, "year")
    if normalized in {"去年", "上一年"}:
        return payload(datetime.date(base.year - 1, 1, 1), datetime.date(base.year - 1, 12, 31), "year")
    if normalized in {"明年", "下一年"}:
        return payload(datetime.date(base.year + 1, 1, 1), datetime.date(base.year + 1, 12, 31), "year")

    if re.fullmatch(r"(?:近|最近|过去)几(?:天|日)", normalized):
        return {
            "success": False,
            "expression": raw_expression,
            "base_date": base.isoformat(),
            "timezone": timezone,
            "semantics": "natural_period",
            "error_type": "missing_range_count",
            "error": "相对日期范围缺少具体天数",
            "user_message": "请说明具体天数，例如“近2天”或“近两天”。",
        }
    if re.fullmatch(r"未来几(?:天|日)", normalized):
        return {
            "success": False,
            "expression": raw_expression,
            "base_date": base.isoformat(),
            "timezone": timezone,
            "semantics": "natural_period",
            "error_type": "missing_range_count",
            "error": "未来日期范围缺少具体天数",
            "user_message": "请说明具体天数，例如“未来2天”或“未来两天”。",
        }

    rolling_match = re.fullmatch(
        rf"(?:近|最近|过去)({_RELATIVE_COUNT_PATTERN})(?:天|日)",
        normalized,
    )
    if rolling_match:
        days = _parse_relative_count(rolling_match.group(1))
        if days is None:
            return invalid_range(
                "无法识别天数",
                "无法识别时间数量，请改用规范数字，例如“近12天”或“近十二天”。",
            )
        if days <= 0:
            return invalid_range("天数必须大于 0", "时间数量必须大于0。")
        if days > _MAX_RELATIVE_DAYS:
            return invalid_range(
                "时间范围超过支持上限",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        try:
            start = base - datetime.timedelta(days=days - 1)
        except (OverflowError, ValueError):
            return invalid_range(
                "日期超出支持范围",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        return payload(start, base, "rolling_day")

    future_day_match = re.fullmatch(
        rf"未来({_RELATIVE_COUNT_PATTERN})(?:天|日)",
        normalized,
    )
    if future_day_match:
        days = _parse_relative_count(future_day_match.group(1))
        if days is None:
            return invalid_range(
                "无法识别天数",
                "无法识别时间数量，请改用规范数字，例如“未来12天”或“未来十二天”。",
            )
        if days <= 0:
            return invalid_range("天数必须大于 0", "时间数量必须大于0。")
        if days > _MAX_RELATIVE_DAYS:
            return invalid_range(
                "时间范围超过支持上限",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        try:
            start = base + datetime.timedelta(days=1)
            end = base + datetime.timedelta(days=days)
        except (OverflowError, ValueError):
            return invalid_range(
                "日期超出支持范围",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        return payload(start, end, "future_day")

    rolling_month_aliases = {
        "近半年": 6,
        "最近半年": 6,
        "过去半年": 6,
        "近一年": 12,
        "最近一年": 12,
        "过去一年": 12,
    }
    months = rolling_month_aliases.get(normalized)
    rolling_month_match = re.fullmatch(
        rf"(?:近|最近|过去)({_RELATIVE_COUNT_PATTERN})(?:个月|月)",
        normalized,
    )
    rolling_year_match = re.fullmatch(
        rf"(?:近|最近|过去)({_RELATIVE_COUNT_PATTERN})年",
        normalized,
    )
    if months is None and rolling_month_match:
        months = _parse_relative_count(rolling_month_match.group(1))
        if months is None:
            return invalid_range(
                "无法识别月份数",
                "无法识别时间数量，请改用规范数字，例如“近12个月”或“近十二个月”。",
            )
    if months is None and rolling_year_match:
        years = _parse_relative_count(rolling_year_match.group(1))
        if years is None:
            return invalid_range(
                "无法识别年份数",
                "无法识别时间数量，请改用规范数字，例如“近2年”或“近两年”。",
            )
        months = years * 12
    if months is not None:
        if months <= 0:
            return invalid_range("月份数必须大于 0", "时间数量必须大于0。")
        if months > _MAX_RELATIVE_MONTHS:
            return invalid_range(
                "时间范围超过支持上限",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        try:
            start = _shift_date_by_months(base, -months) + datetime.timedelta(days=1)
        except (OverflowError, ValueError):
            return invalid_range(
                "日期超出支持范围",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        return payload(start, base, "rolling_month")

    future_month_aliases = {
        "未来半年": 6,
        "未来一年": 12,
    }
    future_months = future_month_aliases.get(normalized)
    future_month_match = re.fullmatch(
        rf"未来({_RELATIVE_COUNT_PATTERN})(?:个月|月)",
        normalized,
    )
    future_year_match = re.fullmatch(
        rf"未来({_RELATIVE_COUNT_PATTERN})年",
        normalized,
    )
    if future_months is None and future_month_match:
        future_months = _parse_relative_count(future_month_match.group(1))
        if future_months is None:
            return invalid_range(
                "无法识别月份数",
                "无法识别时间数量，请改用规范数字，例如“未来12个月”或“未来十二个月”。",
            )
    if future_months is None and future_year_match:
        years = _parse_relative_count(future_year_match.group(1))
        if years is None:
            return invalid_range(
                "无法识别年份数",
                "无法识别时间数量，请改用规范数字，例如“未来2年”或“未来两年”。",
            )
        future_months = years * 12
    if future_months is not None:
        if future_months <= 0:
            return invalid_range("月份数必须大于 0", "时间数量必须大于0。")
        if future_months > _MAX_RELATIVE_MONTHS:
            return invalid_range(
                "时间范围超过支持上限",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        try:
            start = base + datetime.timedelta(days=1)
            end = _shift_date_by_months(base, future_months)
        except (OverflowError, ValueError):
            return invalid_range(
                "日期超出支持范围",
                "时间范围过大，请将范围缩小到100年以内。",
            )
        return payload(start, end, "future_month")

    return {
        "success": False,
        "expression": raw_expression,
        "base_date": base.isoformat(),
        "timezone": timezone,
        "semantics": "natural_period",
        "error_type": "unsupported_expression",
        "error": "暂不支持该相对日期表达式，请提供明确日期或常见表达式，如 今天、昨天、本周、上周、本月、上个月、近7天、近半年、近一年。",
    }


def exec_command(command: str, timeout: int = 30, cwd: str = None) -> str:
    """
    执行终端命令

    Args:
        command: 要执行的命令
        timeout: 超时时间（秒）
        cwd: 工作目录（默认为项目根目录）

    Returns:
        命令输出或错误信息
    """
    try:
        timeout = int(timeout)
    except (TypeError, ValueError):
        timeout = 30
    timeout = min(max(timeout, 1), config.MAX_COMMAND_TIMEOUT_SECONDS)

    # 如果没有指定 cwd，使用项目根目录（向上找 config.py 所在目录）
    if cwd is None:
        cwd = str(Path(__file__).parent.parent)

    try:
        cmd_list = shlex.split(command)
        result = subprocess.run(
            cmd_list,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd
        )

        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += "\n[stderr]\n" + result.stderr

        if result.returncode != 0:
            output += f"\n[退出码：{result.returncode}]"

        return output.strip() or "[无输出]"

    except subprocess.TimeoutExpired:
        return f"[错误] 命令执行超时（{timeout}秒）"
    except Exception as e:
        return f"[错误] {type(e).__name__}: {str(e)}"


def get_request_context() -> str:
    """获取当前请求标识、运行参数和文件引用。"""
    ctx = current_request_context.get()
    data = {
        "trace_id": ctx.trace_id if ctx else "",
        "session_id": ctx.session_id if ctx else "",
        "user_id": ctx.user_id if ctx else "",
        "mode": ctx.mode if ctx else "",
        "skills_path": ctx.skills_path if ctx else "",
        "workspace_path": ctx.workspace_path if ctx else "",
        "is_init_answer": ctx.is_init_answer if ctx else False,
        "enable_thinking": ctx.enable_thinking if ctx else None,
        "files": [
            {
                "file_id": str(item.get("file_id") or "").strip(),
                "file_type": str(item.get("file_type") or "").strip(),
            }
            for item in (getattr(ctx, "files", None) or [])
            if isinstance(item, dict)
            and str(item.get("file_id") or "").strip()
            and str(item.get("file_type") or "").strip()
        ],
    }
    if ctx is not None and any(
        getattr(ctx, key, "")
        for key in (
            "requested_role",
            "effective_role",
            "effective_skill_scope",
            "effective_skills_path",
        )
    ):
        data.update({
            "requested_role": getattr(ctx, "requested_role", ""),
            "effective_role": getattr(ctx, "effective_role", ""),
            "effective_skill_scope": getattr(ctx, "effective_skill_scope", ""),
            "effective_skills_path": getattr(ctx, "effective_skills_path", ""),
        })
    return json.dumps(data, ensure_ascii=False)


def register_system_tools(registry):
    """注册系统工具"""
    registry.register(
        name="get_current_datetime",
        description=(
            "获取当前真实日期和时间，一次性返回 date、time、datetime、weekday、"
            "weekday_zh、timezone 和 timestamp。当用户询问今天几号、现在几点、"
            "当前日期时间时使用。处理上周、上个月、近7天、近两天、未来两天、近半年、近一年等相对日期范围时，"
            "应使用 resolve_relative_date_range。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": []
        },
        func=get_current_datetime
    )

    registry.register(
        name="resolve_relative_date_range",
        description=(
            "把常见中文相对日期解析为确定的 start_date/end_date。"
            "处理业务查询、统计、报表或 Skill 参数中的 今天、昨天、明天、"
            "本周、上周、本月、上个月、今年、去年、近N天（如近2天、近两天）、未来N天（如未来两天）、近半年、近一年 等表达式时使用；"
            "默认 Asia/Shanghai，自然周期口径：上周=上一自然周周一到周日，"
            "上个月=上一自然月 1 号到月末，本周/本月截止到今天，"
            "近半年/近一年=按日历月/年向前滚动且截止到今天。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "用户原始相对日期表达式，如 上周、上个月、近7天、近两天、未来两天、近半年、近一年"
                },
                "base_date": {
                    "type": "string",
                    "description": "可选基准日期，YYYY-MM-DD；默认当前 Asia/Shanghai 日期",
                    "default": ""
                }
            },
            "required": ["expression"]
        },
        func=resolve_relative_date_range
    )

    registry.register(
        name="get_request_context",
        description=(
            "获取当前请求标识、运行参数和当前请求文件引用 files。files 中只包含 file_id 和 file_type，"
            "不包含文件内容；当需要获取本轮上传图片或文件的 file_id 时使用。"
            "也可在用户询问当前会话ID、当前用户ID、trace_id、运行模式或工作区路径时使用；"
            "不要用于获取聊天历史、session metadata、历史文件或业务结果。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": []
        },
        func=get_request_context
    )
    
    registry.register(
        name="exec_command",
        description="执行普通终端命令。不要用本工具运行 Skill 脚本或 Skill CLI；Skill 执行应使用 skill_exec_command。",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "要执行的 shell 命令（使用相对路径）"
                },
                "timeout": {
                    "type": "integer",
                    "description": "超时时间（秒），默认 30",
                    "default": 30
                },
                "cwd": {
                    "type": "string",
                    "description": "普通命令的工作目录路径"
                }
            },
            "required": ["command"]
        },
        func=lambda command, timeout=30, cwd=None: exec_command(command, timeout, cwd)
    )
