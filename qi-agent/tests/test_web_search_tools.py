"""联网搜索工具（博查 Bocha + Tavily）与语音模式工具集裁剪单元测试。"""
from __future__ import annotations

import httpx
import pytest

import config
from tools.base import ToolRegistry
from tools.registry import create_agent_registry
from tools.web_search_tools import (
    _clean_snippet,
    register_web_search_tools,
    web_search,
)


class _DummyResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self._request = httpx.Request("POST", "https://example.test/search")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self._request,
                response=httpx.Response(self.status_code, request=self._request),
            )

    def json(self):
        return self._payload


class _FakeAsyncClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": headers or {}, "json": json or {}})
        return self._handler(url, headers or {}, json or {})


def test_clean_snippet_strips_html_and_truncates():
    raw = "<b>上海</b>   今日多云 &amp; 微风\n\t" + ("测试" * 80)
    cleaned = _clean_snippet(raw, max_chars=30)
    assert "<b>" not in cleaned
    assert "&amp;" not in cleaned
    assert "&" in cleaned
    assert len(cleaned) <= 30
    assert cleaned.endswith("…")


@pytest.mark.asyncio
async def test_web_search_empty_query():
    res = await web_search("   ")
    assert res["success"] is False
    assert "不能为空" in res["error"]


@pytest.mark.asyncio
async def test_web_search_missing_api_keys(monkeypatch):
    monkeypatch.setattr(config, "BOCHA_API_KEY", "")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    res = await web_search("今天上海天气")
    assert res["success"] is False
    assert "BOCHA_API_KEY" in res["error"]


@pytest.mark.asyncio
async def test_web_search_bocha_success(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "bocha")
    monkeypatch.setattr(config, "BOCHA_API_KEY", "bocha-test-key")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")

    def _handler(url, headers, payload):
        assert "bochaai.com" in url
        assert headers["Authorization"] == "Bearer bocha-test-key"
        assert payload["freshness"] == "oneDay"
        assert payload["count"] == 2
        return _DummyResponse(
            200,
            {
                "code": 200,
                "data": {
                    "webPages": {
                        "value": [
                            {
                                "name": "<b>上海天气预报</b>",
                                "summary": "今日晴转多云，气温 8 到 15 度。",
                                "siteName": "中国天气网",
                                "datePublished": "2026-12-29T08:00:00Z",
                            },
                            {
                                "name": "空气质量",
                                "snippet": "空气质量优，适宜出行。",
                                "siteName": "气象台",
                            },
                        ]
                    }
                },
            },
        )

    fake_client = _FakeAsyncClient(_handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: fake_client)

    res = await web_search("上海天气", max_results=2, time_range="day")
    assert res["success"] is True
    assert res["provider"] == "bocha"
    assert res["count"] == 2
    assert res["results"][0]["title"] == "上海天气预报"
    assert res["results"][0]["source"] == "中国天气网"


@pytest.mark.asyncio
async def test_web_search_tavily_success(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "tavily")
    monkeypatch.setattr(config, "BOCHA_API_KEY", "")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-test-key")

    def _handler(url, headers, payload):
        assert "tavily.com" in url
        assert payload["api_key"] == "tvly-test-key"
        assert payload["time_range"] == "week"
        return _DummyResponse(
            200,
            {
                "answer": "本周科技热点集中在边缘 AI 硬件。",
                "results": [
                    {
                        "title": "ESP32-S3 Edge AI",
                        "content": "Espressif releases new IDF 6.1 updates.",
                        "published_date": "2026-12-27",
                    }
                ],
            },
        )

    fake_client = _FakeAsyncClient(_handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: fake_client)

    res = await web_search("ESP32 news", max_results=3, time_range="week")
    assert res["success"] is True
    assert res["provider"] == "tavily"
    assert "边缘 AI" in res["answer"]
    assert res["count"] == 1


@pytest.mark.asyncio
async def test_web_search_bocha_timeout_falls_back_to_tavily(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(config, "BOCHA_API_KEY", "bocha-key")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tavily-key")

    def _handler(url, headers, payload):
        if "bochaai.com" in url:
            raise httpx.ReadTimeout("timed out")
        return _DummyResponse(
            200,
            {
                "answer": "Tavily 兜底结果",
                "results": [{"title": "Fallback", "content": "Backup hit"}],
            },
        )

    fake_client = _FakeAsyncClient(_handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: fake_client)

    res = await web_search("最新汇率")
    assert res["success"] is True
    assert res["provider"] == "tavily"
    assert len(fake_client.calls) == 2


@pytest.mark.asyncio
async def test_web_search_all_providers_fail(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(config, "BOCHA_API_KEY", "bocha-key")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tavily-key")

    def _handler(url, headers, payload):
        return _DummyResponse(503, {"error": "unavailable"})

    fake_client = _FakeAsyncClient(_handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: fake_client)

    res = await web_search("测试失败")
    assert res["success"] is False
    assert "bocha" in res["error"] and "tavily" in res["error"]


def test_registry_voice_mode_trims_business_tools_and_keeps_web_search(monkeypatch):
    monkeypatch.setattr(config, "VOICE_ASSISTANT_MODE", True)
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", True)
    reg = create_agent_registry()
    names = set(reg.tools.keys())
    assert "web_search" in names
    assert "get_current_datetime" in names
    assert "save_user_config" in names
    assert "exec_command" not in names
    assert "parse_phone_numbers" not in names

    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", False)
    reg2 = ToolRegistry()
    register_web_search_tools(reg2)
    assert "web_search" not in reg2.tools
