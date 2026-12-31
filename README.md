# 小柒 (`xiaoqi-agent`) — DIY ESP32-S3 全栈 AI 桌面语音助手

一套从**云端语音 Agent 后端 + 音乐容器 + ESP32-S3 定制固件 + 嘉立创 2 层载板 PCB + 多色 3D 打印复古电视机外壳**完整打通的开源 DIY 桌面 AI 语音助手方案。

<p align="center">
  <img src="enclosure/xiaozhi_enclosure_shaded_preview.png" alt="复古电视机外壳与顶饰预览" width="46%" />
  <img src="pcb/xiaozhi_carrier_top.png" alt="54x60mm 紧凑型载板 PCB 正面" width="46%" />
</p>

---

## 目录结构

```text
xiaoqi-agent/
├── qi-agent/        # 自建 FastAPI 语音网关 + ReAct Agent（原生兼容小智 ESP32 OTA/WS/MCP 协议）
├── deploy/          # 2C2G 低内存 Docker Compose 部署（qi-agent + 内网 netease-api 音乐服务）
├── firmware/        # ESP32-S3 固件差异补丁 + 自定义唤醒词「你好小柒」配置与编译指南
├── pcb/             # 54×60mm 嘉立创 2 层载板 KiCad 工程、脚本、Gerber 下单包与 BOM
└── enclosure/       # Build123d 参数化 124×74×88mm 复古小电视外壳源码、STEP 与 14 件 3D 打印包
```

---

## 核心特性

### 1. 云端自建语音网关与 Agent（`qi-agent/` + `deploy/`）
- **单进程直连 ESP32**：原生实现 `/xiaozhi/ota/`、`/xiaozhi/v1/` WebSocket、SileroVAD ONNX 控尾、设备端 MCP 桥接与 60ms Opus 节拍流控，无需额外部署中转层。
- **低延迟语音链路**：阿里云百炼 `paraformer-realtime-v2` 流式 ASR（`qwen3-asr-flash` 自动兜底）→ `qwen4-35b-a3b`（非思考模式，首字 ~325ms）→ `cosyvoice-v2` 并行预建连流式 TTS。
- **内置 6 大实用语音工具**：
  - `web_search`：博查 Bocha + Tavily 双引擎实时联网搜索
  - `get_weather`：Open-Meteo 实时天气 + 未来 1–7 天预报，未指定城市时**自动读取 ESP32 实时公网 IP 反查所在城市**
  - `get_lunar`：纯本地 `lunar-python` 零延迟精准计算农历、干支生肖、二十四节气与节日
  - `get_news`：综合 / 科技 / 财经 / 微博 / 知乎热点新闻简报
  - `change_role`：会话内动态切换人设（默认小柒、英语口语老师、温柔哄睡、幽默段子手、硬核工程师或自定义角色），自动联动 TTS 语速
  - `play_music`：内网 `netease-api` 容器搜索网易云曲库（自动避开 VIP 30s 试听，优先完整版）+ 本地 `/app/music` 兜底，`ffmpeg` 实时转码推流，支持 BOOT / 唤醒词 4ms 瞬时打断
- **轻量资源占用**：2C2G 云服务器双容器常驻内存仅约 **160–200 MiB**（`qi-agent` ~105 MiB + `netease-api` ~56 MiB）。

### 2. 硬件与固件（`firmware/` + `pcb/` + `enclosure/`）
- **主控与外设**：ESP32-S3-N16R8 + 2.4 寸 ST7789 SPI TFT 屏 + 全双工 I2S 麦克风/功放（ICS43434 + MAX98357A，兼容单板集成音频模块）+ SHT4X 温湿度传感器 + 独立 20×30mm 腔体喇叭。
- **定制唤醒词**：ESP-SR MultiNet7 自定义中文唤醒词 **「你好小柒」**（`ni hao xiao qi`），完整补丁与烧录说明见 [`firmware/README.md`](firmware/README.md)。
- **紧凑型 2 层载板 PCB**：`54.0 × 60.0 mm`（KiCad 10.0.9 官方 DRC 0 错误 / 0 未连接），直接上传 [`pcb/xiaozhi_carrier_jlcpcb_gerbers.zip`](pcb/xiaozhi_carrier_jlcpcb_gerbers.zip) 即可嘉立创免费打样，详见 [`pcb/JLCPCB_ORDER_AND_BOM.md`](pcb/JLCPCB_ORDER_AND_BOM.md)。
- **多色 3D 打印外壳**：`124 × 74 × 88 mm` 复古迷你电视机 + 顶饰模型，含完整参数化脚本与可直接发给打印店的 14 件分色包 [`enclosure/xiaozhi_retro_tv_3dprint_pack.zip`](enclosure/xiaozhi_retro_tv_3dprint_pack.zip)，详见 [`enclosure/3D_PRINT_GUIDE.txt`](enclosure/3D_PRINT_GUIDE.txt)。

---

## 快速开始（云端部署）

完整部署步骤请查看 [`deploy/DEPLOY_2C2G.md`](deploy/DEPLOY_2C2G.md)：

```bash
# 1. 复制环境变量模板并填写真实密钥（DASHSCOPE_API_KEY、TAVILY_API_KEY、VOICE_PUBLIC_WS_URL 等）
cp qi-agent/.env.voice.example qi-agent/.env

# 2. 启动 qi-agent 与内网 netease-api 容器
cd deploy
docker compose -f docker-compose.2c2g.yml up -d --build

# 3. 验证服务健康
curl -s http://127.0.0.1:8003/health
curl -s http://127.0.0.1:8003/xiaozhi/ota/
```

本地开发与单元测试：

```bash
cd qi-agent
uv venv && uv pip install -r requirements.txt
LLM_MODELS_ENV=dev .venv/bin/pytest -q
```

---

## 安全说明

- `.env` 与所有真实 API Key / Cookie / 私有对话数据均已加入 `.gitignore`，**切勿将任何真实密钥提交到 Git**。
- `netease-api` 容器仅在 Docker 内网 `3000/tcp` 对 `qi-agent` 暴露，不对公网开放端口。
