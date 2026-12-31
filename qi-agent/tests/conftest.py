import os

import pytest

os.environ.setdefault("LOG_DIR", "/private/tmp/react-agent-test-logs")
os.environ.setdefault("LLM_MODELS_ENV", "dev")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def _test_llm_models(monkeypatch):
    """测试不读部署机上的 llm_models.py，统一用一个只有地址和密钥的模型。"""
    monkeypatch.setattr("config.MODEL", "test-model")
    monkeypatch.setattr("config.LLM_MODELS", {
        "test-model": {"base_url": "http://test-llm/v1", "api_key": "test-key"},
    })
