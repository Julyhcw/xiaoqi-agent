# Qi-Agent（小柒云端语音智能体）

面向 ESP32-S3 桌面语音硬件的一体化单容器 Python 智能体服务（**内置 OTA + WebSocket 实时语音网关 + SileroVAD + 阿里云百炼流式 ASR/TTS + AgentLoop + 6 大实用语音工具 + 设备 MCP 直连**）。

## 暴露接口（详见 [API.md](API.md)）

- `GET  /health`：容器健康检查
- `GET/POST /xiaoqi/ota/`：ESP32 OTA 握手与 WebSocket 地址下发
- `WS   /xiaoqi/v1/`：ESP32 实时语音流（Opus 60ms 双向流 + SileroVAD + 百炼 `paraformer-realtime-v2` 流式 ASR + `cosyvoice-v2` 并行预建连 TTS + 设备端 MCP 工具直连）
- `GET  /v1/models`：OpenAI 兼容模型列表（需 Bearer 鉴权）
- `POST /v1/chat/completions`：OpenAI 兼容流式/非流式对话

## 核心目录

- `voice_gateway/`：内置语音网关（`audio.py` Opus 编解码与流控、`vad.py` SileroVAD ONNX、`speech.py` 百炼流式 ASR/CosyVoice TTS、`music.py` 网易云/本地曲库与 `ffmpeg` 实时转码推流、`mcp_bridge.py` 设备 MCP 直连、`session.py` 会话状态机、`routes.py` `/xiaoqi/*` 路由）
- `assets/silero_vad.onnx`：轻量 CPU 语音端点检测模型（2.2 MB）
- `core/`、`tools/`、`storage/`：Agent 核心循环、双引擎联网搜索（Bocha / Tavily）、天气（IP 自动定位）/农历/新闻/角色切换/音乐播放工具、文件持久化记忆
- `llm_models.py`：多模型（默认阿里云百炼 `qwen4-35b-a3b`）与思考/非思考双参数自动联动配置

## 本地测试

```bash
LLM_MODELS_ENV=dev .venv/bin/pytest -q
```
