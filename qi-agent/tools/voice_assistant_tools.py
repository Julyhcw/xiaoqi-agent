"""桌面语音助手 8 大实用工具：实时天气（含 IP 自动定位）、农历节气、热点新闻、角色人设切换、音乐点播、频道切换、番茄钟控制。"""
from __future__ import annotations

import datetime
import html
import ipaddress
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx

import config
from core.logging_config import get_logger
from voice_gateway.emotion import emotion_for_role
from voice_gateway.music import resolve_music_track

logger = get_logger("voice_tools")

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# 简单内存 TTL 缓存，降低重复查询延迟
_IP_GEO_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CITY_GEO_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_NEWS_CACHE: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}


def detect_news_category(user_text: str) -> Optional[str]:
    """识别明确的今日新闻/热搜查询并返回对应分类（供实时预拉取防模型抄历史编造）。"""
    raw = str(user_text or "").strip()
    if not raw or len(raw) > 40:
        return None
    if not any(k in raw for k in ("热搜", "热榜", "新闻", "头条", "热点", "要闻")):
        return None
    # 避免误拦截非查询句子（如“别播新闻”）
    if any(k in raw for k in ("不要", "别播", "别看", "别说", "停止", "取消", "什么是")):
        return None
    if "微博" in raw:
        return "微博"
    if "知乎" in raw:
        return "知乎"
    if any(k in raw for k in ("科技", "数码", "互联网", "ai", "AI")):
        return "科技"
    if any(k in raw for k in ("财经", "金融", "股市", "经济", "A股")):
        return "财经"
    return "综合"


def detect_channel_command(user_text: str, *, current_channel: str = "pet") -> Optional[str]:
    """识别明确的屏幕换台/频道切换指令（含重试抱怨如“怎么没有换频道”）。"""
    raw = str(user_text or "").strip()
    if not raw or len(raw) > 28:
        return None
    has_channel_word = any(
        k in raw for k in ("频道", "换台", "切台", "下一个台", "下个台", "仪表盘", "表盘", "大眼睛", "萌宠", "时钟")
    )
    if not has_channel_word:
        return None
    # 排除纯问答/否定
    if any(k in raw for k in ("不要", "别换", "别切", "取消", "有哪些", "怎么用", "什么意思", "几点", "天气怎么样")):
        return None
    # 明确目标频道优先
    if any(k in raw for k in ("萌宠", "大眼睛", "宠物", "ch1", "CH1", "1号", "一频道", "一号")):
        return "pet"
    if any(k in raw for k in ("时钟", "仪表盘", "表盘", "时间界面", "ch2", "CH2", "2号", "二频道", "二号")):
        return "clock"
    if any(k in raw for k in ("番茄钟", "番茄", "倒计时", "专注", "ch3", "CH3", "3号", "三频道", "三号")):
        return "pomodoro"
    # 泛化换台指令（含“怎么没有换频道？”）
    if any(k in raw for k in ("换", "切", "下一个", "下个", "翻")):
        return resolve_screen_channel("next", current_channel=current_channel)
    return None


def detect_pomodoro_command(user_text: str) -> Optional[Tuple[str, int, str]]:
    """识别明确的番茄钟/倒计时开启或停止指令，返回 ('start', minutes, label) 或 ('stop', 0, '')。"""
    raw = str(user_text or "").strip()
    if not raw or len(raw) > 32:
        return None
    if not any(k in raw for k in ("番茄钟", "番茄", "倒计时", "专注模式")):
        return None
    if any(k in raw for k in ("停止", "取消", "关闭", "关掉", "结束", "算了", "不用")):
        return ("stop", 0, "")
    if any(k in raw for k in ("怎么", "什么是", "什么意思", "有哪些")):
        return None
    if any(k in raw for k in ("开", "设", "定", "来", "启动", "开始")):
        m = re.search(r"(\d+)\s*分钟", raw)
        if m:
            minutes = max(1, min(180, int(m.group(1))))
        else:
            cn_map = {"一": 1, "两": 2, "二": 2, "三": 3, "五": 5, "十": 10, "十五": 15, "二十": 20, "二十五": 25, "三十": 30, "四十五": 45, "六十": 60}
            minutes = 25
            for k, v in sorted(cn_map.items(), key=lambda x: -len(x[0])):
                if f"{k}分钟" in raw:
                    minutes = v
                    break
        label = "泡面" if "泡面" in raw else ("休息" if "休息" in raw else "专注")
        return ("start", minutes, label)
    return None

_WMO_WEATHER_ZH: Dict[int, str] = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "小雨",
    55: "中毛毛雨",
    56: "冻毛毛雨",
    57: "较强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}

VOICE_ROLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {
        "display_name": "默认小柒",
        "aliases": ["默认", "小柒", "恢复默认", "正常", "普通", "助手"],
        "prompt": "",
        "tts_rate": None,
        "tts_voice": None,
    },
    "english_teacher": {
        "display_name": "英语口语老师",
        "aliases": ["英语老师", "英语", "口语老师", "英文老师", "english"],
        "prompt": (
            "你现在切换为用户的专属英语口语陪练老师。"
            "优先用清晰自然的英文和用户对话，并顺带用简短中文解释重点表达或温和纠正语法，每次控制在 2 到 3 句，鼓励用户多开口。"
        ),
        "tts_rate": 0.95,
        "tts_voice": None,
    },
    "sleep": {
        "display_name": "温柔哄睡陪伴",
        "aliases": ["温柔", "哄睡", "睡前", "深夜电台", "温柔模式", "治愈"],
        "prompt": (
            "你现在切换为温柔舒缓的深夜电台陪伴模式。"
            "语气温柔细腻、节奏放慢、令人安心，适合睡前聊天、讲轻柔小故事或安抚情绪。"
        ),
        "tts_rate": 0.88,
        "tts_voice": None,
    },
    "comedian": {
        "display_name": "幽默段子手",
        "aliases": ["段子手", "搞笑", "幽默", "相声", "开心果", "毒舌"],
        "prompt": (
            "你现在切换为幽默风趣的段子手模式。"
            "说话机智有梗、轻松接梗，但回答正经问题依然靠谱准确，保持口语简短有趣。"
        ),
        "tts_rate": 1.08,
        "tts_voice": None,
    },
    "engineer": {
        "display_name": "硬核工程师",
        "aliases": ["工程师", "技术专家", "硬核", "严谨", "程序员"],
        "prompt": (
            "你现在切换为严谨高效的资深工程师模式。"
            "回答直奔主题、逻辑清晰、给出准确技术结论和关键数字，零废话。"
        ),
        "tts_rate": 1.05,
        "tts_voice": None,
    },
}

_NEWS_CATEGORY_ALIASES: Dict[str, str] = {
    "": "general",
    "综合": "general",
    "热点": "general",
    "头条": "general",
    "时政": "general",
    "国内": "general",
    "科技": "tech",
    "数码": "tech",
    "互联网": "tech",
    "ai": "tech",
    "财经": "finance",
    "金融": "finance",
    "股市": "finance",
    "经济": "finance",
    "微博": "weibo",
    "热搜": "weibo",
    "知乎": "zhihu",
}


def _clean_text(raw: Any, max_len: int = 120) -> str:
    txt = html.unescape(_HTML_TAG_RE.sub(" ", str(raw or "")))
    txt = _WS_RE.sub(" ", txt).strip()
    if len(txt) > max_len:
        txt = txt[: max_len - 1].rstrip() + "…"
    return txt


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(str(ip_str or "").strip())
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)
    except ValueError:
        return False


async def resolve_location_from_ip(client_ip: str) -> Optional[Dict[str, Any]]:
    """根据设备连接公网 IP 实时反查所在城市（优先国内 pconline 70ms，其次 ip-api）。"""
    ip = str(client_ip or "").strip()
    if not _is_public_ip(ip):
        return None

    now = time.monotonic()
    cached = _IP_GEO_CACHE.get(ip)
    if cached and (now - cached[0]) < 12 * 3600:
        return dict(cached[1])

    timeout_s = min(4.0, float(getattr(config, "VOICE_WEATHER_TIMEOUT_SECONDS", 6.0)))
    result: Optional[Dict[str, Any]] = None
    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        # 1. 国内极速通道：pconline（GBK 编码，实测 ~70ms）
        try:
            resp = await client.get(
                "https://whois.pconline.com.cn/ipJson.jsp",
                params={"ip": ip, "json": "true"},
            )
            if resp.status_code == 200:
                text = resp.content.decode("gbk", errors="ignore").strip()
                import json

                data = json.loads(text)
                city = str(data.get("city") or "").strip().rstrip("市")
                province = str(data.get("pro") or "").strip()
                if city:
                    result = {"city": city, "province": province, "ip": ip, "source": "pconline"}
        except Exception as exc:
            logger.debug(f"[voice_tools] pconline IP 定位失败 ip={ip}: {exc}")

        # 2. 备用通道：ip-api（带经纬度，实测 ~180ms）
        if result is None:
            try:
                resp = await client.get(f"http://ip-api.com/json/{ip}", params={"lang": "zh-CN"})
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "success":
                        city = str(data.get("city") or data.get("regionName") or "").strip().rstrip("市")
                        if city:
                            result = {
                                "city": city,
                                "province": str(data.get("regionName") or "").strip(),
                                "lat": data.get("lat"),
                                "lon": data.get("lon"),
                                "ip": ip,
                                "source": "ip-api",
                            }
            except Exception as exc:
                logger.debug(f"[voice_tools] ip-api 定位失败 ip={ip}: {exc}")

    if result:
        _IP_GEO_CACHE[ip] = (now, result)
    return result


async def _geocode_city(client: httpx.AsyncClient, city: str) -> Optional[Dict[str, Any]]:
    key = city.strip().rstrip("市")
    now = time.monotonic()
    cached = _CITY_GEO_CACHE.get(key)
    if cached and (now - cached[0]) < 24 * 3600:
        return dict(cached[1])

    resp = await client.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": key, "count": 3, "language": "zh", "format": "json"},
    )
    resp.raise_for_status()
    items = resp.json().get("results") or []
    if not items:
        return None
    # 优先选中国城市，避免重名误匹配
    picked = next((it for it in items if it.get("country_code") == "CN"), items[0])
    geo = {
        "name": str(picked.get("name") or key),
        "admin1": str(picked.get("admin1") or ""),
        "lat": float(picked["latitude"]),
        "lon": float(picked["longitude"]),
    }
    _CITY_GEO_CACHE[key] = (now, geo)
    return geo


async def get_weather(
    location: str = "",
    days: int = 3,
    *,
    client_ip: str = "",
) -> Dict[str, Any]:
    """查询实时天气与未来预报；location 留空时自动按设备实时公网 IP 定位所在城市。"""
    days = max(1, min(7, int(days or 3)))
    city = str(location or "").strip()
    auto_located = False
    lat: Optional[float] = None
    lon: Optional[float] = None
    region = ""

    if not city:
        if client_ip:
            geo_ip = await resolve_location_from_ip(client_ip)
            if geo_ip and geo_ip.get("city"):
                city = str(geo_ip["city"])
                region = str(geo_ip.get("province") or "")
                lat = geo_ip.get("lat")
                lon = geo_ip.get("lon")
                auto_located = True
        if not city:
            city = str(getattr(config, "VOICE_DEFAULT_CITY", "") or "").strip()
        if not city:
            return {
                "success": False,
                "error": "未能自动识别当前所在城市，请告诉我具体城市名，比如北京、上海或深圳。",
            }

    timeout_s = float(getattr(config, "VOICE_WEATHER_TIMEOUT_SECONDS", 6.0))
    try:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            resolved_name = city
            if lat is None or lon is None:
                geo = await _geocode_city(client, city)
                if geo is None:
                    return {"success": False, "error": f"未找到城市「{city}」的地理坐标，请换一个标准城市名。"}
                resolved_name = geo["name"]
                region = geo.get("admin1") or region
                lat = geo["lat"]
                lon = geo["lon"]

            resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "forecast_days": days,
                    "timezone": "Asia/Shanghai",
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        logger.warning(f"[voice_tools] get_weather 失败 city={city}: {type(exc).__name__}: {exc}")
        return {"success": False, "error": f"查询「{city}」天气超时或网络异常，请稍后再试。"}

    cur = data.get("current") or {}
    cur_code = int(cur.get("weather_code", 0) or 0)
    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    tmaxs = daily.get("temperature_2m_max") or []
    tmins = daily.get("temperature_2m_min") or []
    rains = daily.get("precipitation_probability_max") or []

    forecast: List[Dict[str, Any]] = []
    for i in range(min(days, len(dates))):
        dcode = int(codes[i]) if i < len(codes) and codes[i] is not None else 0
        forecast.append(
            {
                "date": dates[i],
                "weather": _WMO_WEATHER_ZH.get(dcode, "多云"),
                "temp_min_c": tmins[i] if i < len(tmins) else None,
                "temp_max_c": tmaxs[i] if i < len(tmaxs) else None,
                "rain_prob_pct": rains[i] if i < len(rains) else None,
            }
        )

    return {
        "success": True,
        "city": resolved_name,
        "region": region,
        "auto_located_by_ip": auto_located,
        "current": {
            "weather": _WMO_WEATHER_ZH.get(cur_code, "多云"),
            "weather_code": cur_code,
            "temp_c": cur.get("temperature_2m"),
            "feels_like_c": cur.get("apparent_temperature"),
            "humidity_pct": cur.get("relative_humidity_2m"),
            "wind_kmh": cur.get("wind_speed_10m"),
        },
        "forecast": forecast,
    }


async def get_lunar(date: str = "") -> Dict[str, Any]:
    """纯本地查询农历日期、干支生肖、24 节气及传统节日（0 延迟 100% 准确）。"""
    from lunar_python import Solar

    now = datetime.datetime.now(_SHANGHAI_TZ)
    if str(date or "").strip():
        try:
            dt = datetime.datetime.strptime(str(date).strip()[:10], "%Y-%m-%d")
        except ValueError:
            return {"success": False, "error": f"日期格式无效：{date}，请使用 YYYY-MM-DD 格式。"}
    else:
        dt = now

    solar = Solar.fromYmd(dt.year, dt.month, dt.day)
    lunar = solar.getLunar()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday = weekdays[dt.weekday()]

    current_jieqi = lunar.getJieQi() or ""
    next_jieqi_obj = lunar.getNextJieQi(True)
    next_jieqi_name = next_jieqi_obj.getName() if next_jieqi_obj else ""
    next_jieqi_date = next_jieqi_obj.getSolar().toYmd() if next_jieqi_obj else ""

    festivals = list(lunar.getFestivals() or []) + list(solar.getFestivals() or [])

    return {
        "success": True,
        "solar_date": f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}",
        "weekday": weekday,
        "lunar_date": f"{lunar.getYearInGanZhi()}年（{lunar.getYearShengXiao()}年）{lunar.getMonthInChinese()}月{lunar.getDayInChinese()}",
        "lunar_month_day": f"{lunar.getMonthInChinese()}月{lunar.getDayInChinese()}",
        "zodiac": lunar.getYearShengXiao(),
        "ganzhi_year": lunar.getYearInGanZhi(),
        "current_solar_term": current_jieqi,
        "next_solar_term": f"{next_jieqi_name}（{next_jieqi_date}）" if next_jieqi_name else "",
        "festivals": festivals,
    }


def _parse_rss_items(xml_text: str, *, source: str, limit: int) -> List[Dict[str, str]]:
    root = ET.fromstring(xml_text)
    items: List[Dict[str, str]] = []
    for node in root.findall(".//item"):
        title = _clean_text(node.findtext("title"), 90)
        desc = _clean_text(node.findtext("description"), 120)
        if not title:
            continue
        items.append({"title": title, "summary": desc, "source": source})
        if len(items) >= limit:
            break
    return items


async def _fetch_newsnow(client: httpx.AsyncClient, source_id: str, label: str, limit: int) -> List[Dict[str, str]]:
    resp = await client.get(
        "https://newsnow.busiyi.world/api/s",
        params={"id": source_id},
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    raw_items = resp.json().get("items") or []
    items: List[Dict[str, str]] = []
    for it in raw_items[:limit]:
        title = _clean_text(it.get("title"), 90)
        if title:
            items.append({"title": title, "summary": "", "source": label})
    return items


async def get_news(category: str = "综合", count: int = 5) -> Dict[str, Any]:
    """拉取今日热点新闻简报（支持综合、科技、财经、微博、知乎频道）。"""
    count = max(1, min(8, int(count or 5)))
    raw_cat = str(category or "综合").strip()
    norm_cat = _NEWS_CATEGORY_ALIASES.get(raw_cat.lower(), "general")

    now = time.monotonic()
    cached = _NEWS_CACHE.get(norm_cat)
    if cached and (now - cached[0]) < 300:
        return {
            "success": True,
            "category": raw_cat or "综合",
            "items": cached[1][:count],
        }

    timeout_s = float(getattr(config, "VOICE_NEWS_TIMEOUT_SECONDS", 6.0))
    items: List[Dict[str, str]] = []
    errors: List[str] = []

    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        if norm_cat == "tech":
            try:
                r = await client.get("https://www.ithome.com/rss/", headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
                items = _parse_rss_items(r.text, source="IT之家", limit=8)
            except Exception as exc:
                errors.append(f"ithome: {exc}")
                try:
                    items = await _fetch_newsnow(client, "36kr-quick", "36氪", 8)
                except Exception as exc2:
                    errors.append(f"36kr: {exc2}")
        elif norm_cat == "finance":
            for sid, lbl in (("cls-depth", "财联社"), ("wallstreetcn-quick", "华尔街见闻")):
                try:
                    items = await _fetch_newsnow(client, sid, lbl, 8)
                    if items:
                        break
                except Exception as exc:
                    errors.append(f"{sid}: {exc}")
        elif norm_cat == "weibo":
            # 优先直连微博官方实时热搜接口（过滤广告位），失败再降级 newsnow
            try:
                r = await client.get(
                    "https://weibo.com/ajax/side/hotSearch",
                    headers={"User-Agent": "Mozilla/5.0", "Referer": "https://weibo.com/"},
                )
                r.raise_for_status()
                realtime = ((r.json().get("data") or {}).get("realtime")) or []
                for it in realtime:
                    if it.get("is_ad"):
                        continue
                    title = _clean_text(it.get("word") or it.get("note"), 90)
                    if title:
                        items.append({"title": title, "summary": "", "source": "微博热搜"})
                        if len(items) >= 8:
                            break
            except Exception as exc:
                errors.append(f"weibo_ajax: {exc}")
            if not items:
                try:
                    items = await _fetch_newsnow(client, "weibo", "微博热搜", 8)
                except Exception as exc:
                    errors.append(f"weibo_newsnow: {exc}")
        elif norm_cat == "zhihu":
            try:
                items = await _fetch_newsnow(client, "zhihu", "知乎热榜", 8)
            except Exception as exc:
                errors.append(f"zhihu: {exc}")

        # 综合频道或任意频道兜底：中新网滚动新闻（实测 54ms，极稳）
        if not items:
            try:
                r = await client.get(
                    "https://www.chinanews.com.cn/rss/scroll-news.xml",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                r.raise_for_status()
                items = _parse_rss_items(r.text, source="中国新闻网", limit=8)
            except Exception as exc:
                errors.append(f"chinanews: {exc}")

    if not items:
        return {"success": False, "error": "暂时无法获取热点新闻：" + "；".join(errors)}

    _NEWS_CACHE[norm_cat] = (now, items)
    return {
        "success": True,
        "category": raw_cat or "综合",
        "items": items[:count],
    }


SCREEN_CHANNEL_ORDER: Tuple[str, ...] = ("pet", "clock", "pomodoro")

SCREEN_CHANNEL_LABELS: Dict[str, str] = {
    "pet": "萌宠表情",
    "clock": "时钟天气仪表盘",
    "pomodoro": "番茄专注倒计时",
}

_SCREEN_CHANNEL_ALIASES: Dict[str, str] = {
    "pet": "pet",
    "萌宠": "pet",
    "大眼睛": "pet",
    "宠物": "pet",
    "表情": "pet",
    "ch1": "pet",
    "channel1": "pet",
    "频道1": "pet",
    "频道一": "pet",
    "1": "pet",
    "clock": "clock",
    "时钟": "clock",
    "天气": "clock",
    "仪表盘": "clock",
    "表盘": "clock",
    "日历": "clock",
    "农历": "clock",
    "ch2": "clock",
    "channel2": "clock",
    "频道2": "clock",
    "频道二": "clock",
    "2": "clock",
    "pomodoro": "pomodoro",
    "番茄钟": "pomodoro",
    "番茄": "pomodoro",
    "倒计时": "pomodoro",
    "专注": "pomodoro",
    "计时器": "pomodoro",
    "ch3": "pomodoro",
    "channel3": "pomodoro",
    "频道3": "pomodoro",
    "频道三": "pomodoro",
    "3": "pomodoro",
}

_NEXT_CHANNEL_ALIASES = frozenset({"next", "下一个", "下一台", "换台", "切台", "切换", "切下一个"})


def resolve_screen_channel(channel: str, current_channel: str = "pet") -> Optional[str]:
    """将口语/别名频道名解析为标准频道（pet / clock / pomodoro），支持 next 循环换台。"""
    key = re.sub(r"\s+", "", str(channel or "").strip().lower())
    if not key:
        return None
    if key in _NEXT_CHANNEL_ALIASES:
        cur = current_channel if current_channel in SCREEN_CHANNEL_ORDER else "pet"
        idx = SCREEN_CHANNEL_ORDER.index(cur)
        return SCREEN_CHANNEL_ORDER[(idx + 1) % len(SCREEN_CHANNEL_ORDER)]
    if key in _SCREEN_CHANNEL_ALIASES:
        return _SCREEN_CHANNEL_ALIASES[key]
    for alias, canonical in _SCREEN_CHANNEL_ALIASES.items():
        if len(alias) >= 2 and alias in key:
            return canonical
    if any(alias in key for alias in ("下一个", "下一台", "换台", "切台")):
        cur = current_channel if current_channel in SCREEN_CHANNEL_ORDER else "pet"
        idx = SCREEN_CHANNEL_ORDER.index(cur)
        return SCREEN_CHANNEL_ORDER[(idx + 1) % len(SCREEN_CHANNEL_ORDER)]
    return None


def match_role_preset(role_name: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    key = str(role_name or "").strip().lower()
    if not key:
        return None
    if key in VOICE_ROLE_PRESETS:
        return key, VOICE_ROLE_PRESETS[key]
    for preset_id, meta in VOICE_ROLE_PRESETS.items():
        if any(alias.lower() in key or key in alias.lower() for alias in meta["aliases"]):
            return preset_id, meta
    return None


def register_voice_assistant_tools(
    registry,
    *,
    client_ip: str = "",
    voice_session: Any = None,
) -> List[str]:
    """为桌面语音助手注册天气、农历、新闻、角色切换、音乐播放、频道切换与番茄钟工具。"""
    registered: List[str] = []

    async def _weather_tool(location: str = "", days: int = 3) -> Dict[str, Any]:
        res = await get_weather(location=location, days=days, client_ip=client_ip)
        if voice_session is not None and res.get("success"):
            push_fn = getattr(voice_session, "push_dashboard", None)
            if callable(push_fn):
                try:
                    await push_fn(weather_data=res)
                except Exception as exc:
                    logger.warning(f"[voice_tools] 天气更新推送仪表盘失败: {exc}")
        return res

    registry.register(
        name="get_weather",
        description=(
            "查询实时天气与未来预报（气温、体感、湿度、风速、降雨概率）。"
            "用户问当前/本地天气且未指定城市名时，不要填 location，工具会自动按设备实时位置查询。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "城市名称，如 '北京'、'深圳'；问当前/本地天气时留空即可自动定位",
                    "default": "",
                },
                "days": {
                    "type": "integer",
                    "description": "预报天数（1-7），默认 3",
                    "minimum": 1,
                    "maximum": 7,
                    "default": 3,
                },
            },
            "required": [],
        },
        func=_weather_tool,
    )
    registered.append("get_weather")

    registry.register(
        name="get_lunar",
        description=(
            "查询指定日期（默认今天）的农历日期、干支生肖、星期、当前或下一个二十四节气以及传统节日。"
            "凡涉及农历、节气、生肖、传统节日时必须调用此工具，不要自行推算。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "可选公历日期 YYYY-MM-DD，留空默认今天",
                    "default": "",
                },
            },
            "required": [],
        },
        func=get_lunar,
    )
    registered.append("get_lunar")

    registry.register(
        name="get_news",
        description=(
            "获取今日热点新闻简报。当用户问“今天有什么新闻”“科技热点”“财经新闻”“微博热搜”“知乎热榜”时调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "新闻分类：综合、科技、财经、微博、知乎，默认 综合",
                    "default": "综合",
                },
                "count": {
                    "type": "integer",
                    "description": "返回条数（1-8），语音播报建议 3 到 5 条",
                    "minimum": 1,
                    "maximum": 8,
                    "default": 5,
                },
            },
            "required": [],
        },
        func=get_news,
    )
    registered.append("get_news")

    if voice_session is not None:
        async def _change_role_tool(role: str, custom_prompt: str = "") -> Dict[str, Any]:
            matched = match_role_preset(role)
            if matched is not None:
                preset_id, meta = matched
                role_name = meta["display_name"]
                voice_session.set_role(
                    role_name=role_name,
                    role_prompt=str(meta["prompt"]),
                    tts_rate=meta.get("tts_rate"),
                    tts_voice=meta.get("tts_voice"),
                )
            else:
                preset_id = "custom"
                role_name = str(role).strip()
                desc = str(custom_prompt or "").strip() or f"你现在扮演「{role}」，用符合该角色的自然口语与用户交流。"
                voice_session.set_role(
                    role_name=role_name,
                    role_prompt=desc,
                    tts_rate=None,
                    tts_voice=None,
                )

            role_emotion = emotion_for_role(role_name)
            send_em = getattr(voice_session, "send_emotion", None)
            if callable(send_em):
                try:
                    await send_em(role_emotion)
                    if hasattr(voice_session, "_role_emotion_emitted"):
                        voice_session._role_emotion_emitted = True
                except Exception as exc:
                    logger.warning(f"[voice_tools] 角色切换表情推送失败: {exc}")

            if preset_id != "custom":
                return {
                    "success": True,
                    "role": role_name,
                    "preset_id": preset_id,
                    "emotion": role_emotion,
                    "message": f"已切换为「{role_name}」模式。",
                }
            return {
                "success": True,
                "role": role_name,
                "preset_id": "custom",
                "emotion": role_emotion,
                "message": f"已切换为自定义角色「{role}」。",
            }

        registry.register(
            name="change_role",
            description=(
                "动态切换当前语音对话的角色/人设风格（支持预设：默认小柒、英语口语老师、温柔哄睡、段子手、工程师，或任意自定义角色）。"
                "用户说“切换成英语老师”“温柔一点哄我睡觉”“讲段子模式”“扮演某角色”或“恢复默认”时调用。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "description": "目标角色名，如 '默认小柒'、'英语老师'、'温柔哄睡'、'段子手'、'工程师' 或自定义角色名",
                    },
                    "custom_prompt": {
                        "type": "string",
                        "description": "自定义角色时的简要人设说明（预设角色可留空）",
                        "default": "",
                    },
                },
                "required": ["role"],
            },
            func=_change_role_tool,
        )
        registered.append("change_role")

        async def _play_music_tool(song_name: str = "random") -> Dict[str, Any]:
            track = await resolve_music_track(song_name)
            if track is None:
                return {
                    "success": False,
                    "error": f"暂时没找到可播放的「{song_name}」（可能受版权限制或本地曲库为空），可以换一首歌名试试。",
                }
            voice_session.queue_music(track)
            note = "（网易云 VIP 曲目，将播放 30 秒试听版）" if track.is_trial else ""
            return {
                "success": True,
                "title": track.title,
                "artist": track.artist,
                "provider": track.provider,
                "is_trial": track.is_trial,
                "message": f"已准备播放{track.display_name}{note}。请只用简短一句话报歌名即可，报完后会自动开始放歌。",
            }

        registry.register(
            name="play_music",
            description=(
                "在线搜索（网易云音乐）或从本地曲库立即播放歌曲、轻音乐、白噪音。"
                "无论用户说“放一首xxx”“播放周杰伦的稻香”“放一首河图的”（只说歌手名也能自动搜代表作）、"
                "“换一首/切歌/这首太难听了”还是“随便来首歌”，都必须立即调用此工具，不要反问歌名。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "song_name": {
                        "type": "string",
                        "description": "歌名、歌手名或歌手+歌名，如 '稻香'、'河图'、'陈奕迅 十年'；未指定具体歌曲/歌手时填 'random'",
                        "default": "random",
                    },
                },
                "required": [],
            },
            func=_play_music_tool,
        )
        registered.append("play_music")

        async def _switch_channel_tool(channel: str) -> Dict[str, Any]:
            cur = str(getattr(voice_session, "current_channel", "pet") or "pet")
            target = resolve_screen_channel(channel, current_channel=cur)
            if target is None:
                return {
                    "success": False,
                    "error": f"不支持的屏幕频道「{channel}」，可选：pet（萌宠）、clock（时钟天气）、pomodoro（番茄钟）或 next（换台）。",
                }
            await voice_session.set_screen_channel(target)
            label = SCREEN_CHANNEL_LABELS.get(target, target)
            return {
                "success": True,
                "channel": target,
                "label": label,
                "message": f"已把小电视切换到「{label}」频道。",
            }

        registry.register(
            name="switch_screen_channel",
            description=(
                "切换小柒复古小电视屏幕的显示频道。"
                "可选频道：pet（萌宠/大眼睛/宠物/ch1）、clock（时钟/天气/仪表盘/ch2）、pomodoro（番茄钟/倒计时/专注/ch3），"
                "或传 next（下一个/换台）按 pet→clock→pomodoro 循环切换。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "channel": {
                        "type": "string",
                        "description": "目标频道名或别名：pet/萌宠/ch1、clock/时钟/天气/ch2、pomodoro/番茄钟/倒计时/ch3、next/换台",
                    },
                },
                "required": ["channel"],
            },
            func=_switch_channel_tool,
        )
        registered.append("switch_screen_channel")

        async def _start_pomodoro_tool(minutes: int = 25, label: str = "专注") -> Dict[str, Any]:
            try:
                mins = int(minutes if minutes is not None else 25)
            except (TypeError, ValueError):
                mins = 25
            mins = max(1, min(180, mins))
            clean_label = _clean_text(label or "专注", 20) or "专注"
            await voice_session.start_pomodoro(mins, clean_label)
            return {
                "success": True,
                "minutes": mins,
                "seconds": mins * 60,
                "label": clean_label,
                "message": f"已开启 {mins} 分钟的「{clean_label}」倒计时。",
            }

        registry.register(
            name="start_pomodoro",
            description=(
                "在小电视屏幕上开启番茄钟或倒计时（1 到 180 分钟，默认 25 分钟）。"
                "用户说“开个番茄钟”“专注25分钟”“倒计时10分钟”“帮我定个5分钟提醒”时调用。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "minutes": {
                        "type": "integer",
                        "description": "倒计时分钟数（1-180），默认 25",
                        "minimum": 1,
                        "maximum": 180,
                        "default": 25,
                    },
                    "label": {
                        "type": "string",
                        "description": "简短标签，如 '专注'、'休息'、'泡面'、'读书'",
                        "default": "专注",
                    },
                },
                "required": [],
            },
            func=_start_pomodoro_tool,
        )
        registered.append("start_pomodoro")

        async def _stop_pomodoro_tool() -> Dict[str, Any]:
            await voice_session.stop_pomodoro()
            return {
                "success": True,
                "message": "已停止当前的番茄钟倒计时。",
            }

        registry.register(
            name="stop_pomodoro",
            description=(
                "停止或取消小电视屏幕上正在进行的番茄钟/倒计时。"
                "用户说“停止倒计时”“取消番茄钟”“结束专注”时调用。"
            ),
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
            func=_stop_pomodoro_tool,
        )
        registered.append("stop_pomodoro")

    return registered
