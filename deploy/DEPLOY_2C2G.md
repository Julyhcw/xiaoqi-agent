# 2C2G 云服务器部署指南（`qi-agent` + 内网 `netease-api`）

本方案已将小智 ESP32 的 OTA、WebSocket、SileroVAD、流式 ASR/TTS 与设备 MCP 桥接全部内聚到单进程 `qi-agent` 中，配合轻量内网音乐容器 `netease-api`，在 **2C2G 云服务器**上双容器合计内存仅占 **~160–200 MiB**。

## 0. 2C2G 资源规划

| 服务 | 容器内存限制 | 实测常驻内存 | 说明 |
| :--- | :---: | :---: | :--- |
| `qi-agent`（单 worker） | `512m` | ~105 MiB | OTA + WebSocket + SileroVAD + 百炼 ASR/TTS + Agent + 6 工具 + `ffmpeg` |
| `netease-api`（仅内网） | `160m` | ~56 MiB | 网易云音乐检索容器，仅 Docker 内网 `3000/tcp` 可访问，不暴露公网 |
| **合计** | **`672m`** | **~161 MiB** | 2C2G 机器可长期稳定运行 |

> 建议为 2C2G 服务器配置 **2GB Swap** 作为构建与峰值兜底：
> ```bash
> sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
> echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
> ```

---

## 1. 准备配置

```bash
git clone https://github.com/Julyhcw/xiaoqi-agent.git /opt/qi-agent
cd /opt/qi-agent/qi-agent
cp .env.voice.example .env
```

编辑 `/opt/qi-agent/qi-agent/.env`，按需填入真实密钥（切勿提交 `.env`）：
- `DASHSCOPE_API_KEY`：阿里云百炼 API Key（同时驱动 `qwen4-35b-a3b` LLM、`paraformer-realtime-v2` ASR 与 `cosyvoice-v2` TTS）
- `VOICE_PUBLIC_WS_URL`：`ws://你的云服务器公网IP:8000/xiaozhi/v1/`
- `TAVILY_API_KEY` / `BOCHA_API_KEY`：联网搜索密钥（至少填一个）
- `OPENAI_COMPAT_API_KEY`：自定义强随机密码（用于 `/v1/chat/completions` 接口）
- `NETEASE_MUSIC_COOKIE`（可选）：留空即可播放大量非 VIP 歌曲；填入网易云黑胶 VIP 的 `MUSIC_U=...` 可解锁完整 VIP 曲库

> 可选：将本地 `.mp3`/`.wav`/`.flac` 放进 `/opt/qi-agent/deploy/music/` 目录，作为离线曲库/白噪音兜底。

---

## 2. 放行安全组并启动

1. 在云厂商安全组放行 `8000/TCP`（ESP32 WebSocket 语音通道）和 `8003/TCP`（ESP32 OTA 检查与健康检查）；若前端挂了 Nginx/Caddy HTTPS 反代，只需放行 `443/TCP`。
2. 构建并启动服务：
   ```bash
   cd /opt/qi-agent/deploy
   docker compose -f docker-compose.2c2g.yml up -d --build
   docker compose -f docker-compose.2c2g.yml ps
   ```

---

## 3. 验证服务健康

```bash
# 1. 健康检查
curl -s http://127.0.0.1:8003/health

# 2. OTA 地址检查
curl -s http://127.0.0.1:8003/xiaozhi/ota/

# 3. 查看双容器内存与健康状态
docker stats --no-stream
```

---

## 4. 配置 ESP32-S3 指向你的云服务器

* **方式 A（免重刷配网修改）**：重启开机时按一下 `BOOT` 键进入配网热点 → 手机连上热点后打开 `http://192.168.4.1` → 在自定义 OTA 地址填入 `http://你的云服务器公网IP:8003/xiaozhi/ota/`。
* **方式 B（写入固件默认地址）**：按 [`../firmware/README.md`](../firmware/README.md) 编译烧录时在 `sdkconfig.defaults.local` 中设置 `CONFIG_OTA_URL`。
