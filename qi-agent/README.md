# Qi-Agent

面向 ESP32-S3 桌面语音硬件的一体化单容器 Python 智能体服务（**内置 OTA + WebSocket 实时语音网关 + SileroVAD + 阿里云百炼 ASR/TTS + AgentLoop + 联网搜索 + 设备 MCP 直连**，无需额外运行 `xiaozhi-esp32-server`）。

## 暴露接口（详见 [API.md](API.md)）

- `GET  /health`：容器健康检查
- `GET/POST /xiaozhi/ota/`：ESP32 OTA 握手与 WebSocket 地址下发
- `WS   /xiaozhi/v1/`：ESP32 实时语音流（Opus 60ms 双向流 + SileroVAD + 百炼 `qwen3-asr-flash` + 百炼 `cosyvoice-v2` 流式合成 + 设备端 MCP 工具直连）
- `GET  /v1/models`：OpenAI 兼容模型列表（需 Bearer 鉴权）
- `POST /v1/chat/completions`：OpenAI 兼容流式/非流式对话

## 核心目录

- `voice_gateway/`：内置语音网关（`audio.py` Opus 编解码与流控、`vad.py` SileroVAD ONNX、`speech.py` 百炼 ASR/CosyVoice TTS、`mcp_bridge.py` 设备 MCP 直连、`session.py` 会话状态机、`routes.py` OTA/WS 路由）
- `assets/silero_vad.onnx`：轻量 CPU 语音端点检测模型（2.3 MB）
- `core/`、`tools/`、`storage/`：Agent 核心循环、双引擎联网搜索（Bocha / Tavily）、文件持久化记忆
- `llm_models.py`：多模型与思考/非思考双参数自动联动配置

## 本地测试

```bash
LLM_MODELS_ENV=dev .venv/bin/pytest -q
```
