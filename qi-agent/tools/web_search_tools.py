"""
联网搜索工具 - 支持博查（Bocha）与 Tavily 双引擎及自动降级
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional

import httpx

import config
from core.logging_config import get_logger

logger = get_logger("web_search")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_BOCHA_FRESHNESS_MAP = {
    "day": "oneDay",
    "week": "oneWeek",
    "month": "oneMonth",
    "year": "oneYear",
}
_VALID_TIME_RANGES = {"", "day", "week", "month", "year"}


def _clean_snippet(text: Any, max_chars: int) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = html.unescape(_HTML_TAG_RE.sub(" ", raw))
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _is_configured_key(value: Any) -> bool:
    key = str(value or "").strip()
    if not key:
        return False
    lower = key.lower()
    if lower.startswith("your_") and lower.endswith("_here"):
        return False
    if lower in {"changeme", "placeholder", "none", "null"}:
        return False
    return True


def _resolve_provider_order(requested_provider: str = "") -> List[str]:
    """解析搜索服务优先级：返回配置了有效 Key 的引擎顺序。"""
    pref = (requested_provider or getattr(config, "WEB_SEARCH_PROVIDER", "auto") or "auto").strip().lower()
    has_bocha = _is_configured_key(getattr(config, "BOCHA_API_KEY", ""))
    has_tavily = _is_configured_key(getattr(config, "TAVILY_API_KEY", ""))

    order: List[str] = []
    if pref == "bocha":
        if has_bocha:
            order.append("bocha")
        if has_tavily:
            order.append("tavily")
    elif pref == "tavily":
        if has_tavily:
            order.append("tavily")
        if has_bocha:
            order.append("bocha")
    else:
        # auto: 中文桌面场景优先博查，其次 Tavily
        if has_bocha:
            order.append("bocha")
        if has_tavily:
            order.append("tavily")
    return order


async def _search_bocha(
    client: httpx.AsyncClient,
    *,
    query: str,
    max_results: int,
    time_range: str,
    snippet_max_chars: int,
) -> Dict[str, Any]:
    api_key = getattr(config, "BOCHA_API_KEY", "").strip()
    api_url = getattr(config, "BOCHA_API_URL", "https://api.bochaai.com/v1/web-search").strip()
    payload: Dict[str, Any] = {
        "query": query,
        "summary": True,
        "count": max_results,
        "freshness": _BOCHA_FRESHNESS_MAP.get(time_range, "noLimit"),
    }
    resp = await client.post(
        api_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
    )
    resp.raise_for_status()
    body = resp.json()

    # 博查响应结构：{"code": 200, "data": {"webPages": {"value": [...]}}}
    if isinstance(body, dict) and body.get("code") not in (None, 200, "200"):
        raise RuntimeError(f"bocha api error: code={body.get('code')} msg={body.get('msg') or body.get('message')}")

    data = body.get("data") if isinstance(body, dict) else {}
    web_pages = (data or {}).get("webPages") or {}
    raw_items = web_pages.get("value") or []

    results: List[Dict[str, str]] = []
    for item in raw_items[:max_results]:
        if not isinstance(item, dict):
            continue
        title = _clean_snippet(item.get("name") or item.get("title"), 100)
        snippet = _clean_snippet(item.get("summary") or item.get("snippet"), snippet_max_chars)
        published = str(item.get("datePublished") or item.get("dateLastCrawled") or "").strip()[:19]
        site = _clean_snippet(item.get("siteName"), 40)
        if not (title or snippet):
            continue
        entry: Dict[str, str] = {"title": title, "snippet": snippet}
        if site:
            entry["source"] = site
        if published:
            entry["published_at"] = published
        results.append(entry)

    return {
        "success": True,
        "provider": "bocha",
        "query": query,
        "count": len(results),
        "results": results,
    }


async def _search_tavily(
    client: httpx.AsyncClient,
    *,
    query: str,
    max_results: int,
    time_range: str,
    snippet_max_chars: int,
) -> Dict[str, Any]:
    api_key = getattr(config, "TAVILY_API_KEY", "").strip()
    api_url = getattr(config, "TAVILY_API_URL", "https://api.tavily.com/search").strip()
    payload: Dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "include_answer": True,
    }
    if time_range in {"day", "week", "month", "year"}:
        payload["time_range"] = time_range

    resp = await client.post(
        api_url,
        headers={"Content-Type": "application/json"},
        json=payload,
    )
    resp.raise_for_status()
    body = resp.json()

    results: List[Dict[str, str]] = []
    for item in (body.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        title = _clean_snippet(item.get("title"), 100)
        snippet = _clean_snippet(item.get("content"), snippet_max_chars)
        published = str(item.get("published_date") or "").strip()[:19]
        if not (title or snippet):
            continue
        entry: Dict[str, str] = {"title": title, "snippet": snippet}
        if published:
            entry["published_at"] = published
        results.append(entry)

    result_payload: Dict[str, Any] = {
        "success": True,
        "provider": "tavily",
        "query": query,
        "count": len(results),
        "results": results,
    }
    answer = _clean_snippet(body.get("answer"), snippet_max_chars)
    if answer:
        result_payload["answer"] = answer
    return result_payload


async def web_search(
    query: str,
    max_results: Optional[int] = None,
    time_range: str = "",
) -> Dict[str, Any]:
    """执行联网搜索（博查 / Tavily 双引擎，自动超时保护与降级）。"""
    clean_query = str(query or "").strip()
    if not clean_query:
        return {"success": False, "error": "搜索关键词不能为空"}

    norm_range = str(time_range or "").strip().lower()
    if norm_range not in _VALID_TIME_RANGES:
        norm_range = ""

    default_max = int(getattr(config, "WEB_SEARCH_MAX_RESULTS", 5))
    try:
        limit = int(max_results) if max_results is not None else default_max
    except (TypeError, ValueError):
        limit = default_max
    limit = max(1, min(8, limit))

    providers = _resolve_provider_order()
    if not providers:
        return {
            "success": False,
            "error": "未配置联网搜索 API Key，请在环境变量中设置 BOCHA_API_KEY 或 TAVILY_API_KEY",
        }

    timeout_s = max(1.0, float(getattr(config, "WEB_SEARCH_TIMEOUT_SECONDS", 6.0)))
    snippet_max = max(80, int(getattr(config, "WEB_SEARCH_SNIPPET_MAX_CHARS", 260)))
    timeout = httpx.Timeout(connect=min(3.0, timeout_s), read=timeout_s, write=3.0, pool=3.0)

    errors: List[str] = []
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        for provider in providers:
            try:
                if provider == "bocha":
                    return await _search_bocha(
                        client,
                        query=clean_query,
                        max_results=limit,
                        time_range=norm_range,
                        snippet_max_chars=snippet_max,
                    )
                if provider == "tavily":
                    return await _search_tavily(
                        client,
                        query=clean_query,
                        max_results=limit,
                        time_range=norm_range,
                        snippet_max_chars=snippet_max,
                    )
            except httpx.TimeoutException:
                logger.warning(f"[web_search] provider={provider} timeout ({timeout_s}s) query={clean_query!r}")
                errors.append(f"{provider}: 请求超时({timeout_s}s)")
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else "unknown"
                logger.warning(f"[web_search] provider={provider} http_status={status_code} query={clean_query!r}")
                errors.append(f"{provider}: HTTP {status_code}")
            except Exception as exc:
                logger.warning(f"[web_search] provider={provider} error={type(exc).__name__}: {exc}")
                errors.append(f"{provider}: {type(exc).__name__}: {exc}")

    return {
        "success": False,
        "query": clean_query,
        "error": "联网搜索失败：" + "；".join(errors),
    }


def register_web_search_tools(registry) -> None:
    """注册联网搜索工具。"""
    if not getattr(config, "WEB_SEARCH_ENABLED", True):
        registry.unregister("web_search")
        return

    registry.register(
        name="web_search",
        description=(
            "联网实时搜索互联网最新信息。当用户询问实时天气、新闻热点、最新价格/汇率、"
            "近期事件、百科查证或你不确定的外部事实时调用。"
            "搜索词应简洁明确；不需要搜索的常识或闲聊不要调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "简洁明确的搜索关键词，例如 '上海今天天气' 或 '2026 诺贝尔物理学奖'",
                },
                "max_results": {
                    "type": "integer",
                    "description": "返回结果条数（1-8），默认 5",
                    "minimum": 1,
                    "maximum": 8,
                    "default": 5,
                },
                "time_range": {
                    "type": "string",
                    "description": "可选时间范围过滤：day(近一天)/week(近一周)/month(近一月)/year(近一年)，不限留空",
                    "enum": ["", "day", "week", "month", "year"],
                    "default": "",
                },
            },
            "required": ["query"],
        },
        func=web_search,
    )
