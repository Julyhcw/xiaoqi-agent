# Qi-Agent 接口文档

Qi-Agent 是面向 ESP32-S3 语音硬件的一体化单容器 Python 智能体服务，同时提供 **ESP32 直连语音网关（OTA + WebSocket）** 与 **OpenAI 兼容 HTTP 接口**（基于 FastAPI，内置 `/openapi.json` 与 `/docs`）。

- **默认监听端口**：`8003`（Docker 同时映射 `8000:8003` 与 `8003:8003`）
- **公网地址**：OTA `http://<公网IP>:8003/xiaoqi/ota/`，WebSocket `ws://<公网IP>:8000/xiaoqi/v1/`
- **字符编码**：`UTF-8`

---

## 一、通用规范

### 1. 鉴权规则
- 当环境变量 `OPENAI_COMPAT_API_KEY` 非空时，`/v1/*` 接口必须携带 Bearer Token：
  ```http
  Authorization: Bearer <OPENAI_COMPAT_API_KEY>
  ```
- `/health` 接口无需鉴权（用于 Docker 健康检查）。
- 鉴权失败返回 `HTTP 401`。

### 2. 用户与会话隔离（记忆持久化）
每次调用 `POST /v1/chat/completions` 时，服务按以下优先级解析用户 ID 与会话 ID（并自动清洗非 `[A-Za-z0-9._-]` 字符、限制最长 64 字符，防止路径遍历）：

- **`user_id` 优先级**：`X-User-Id` 请求头 > `X-Device-Id` 请求头 > 请求体 `user` 字段 > 环境变量 `OPENAI_COMPAT_DEFAULT_USER_ID`（默认 `xiaoqi_default`）
- **`session_id` 优先级**：`X-Session-Id` 请求头 > `voice_{user_id}`

服务端会在 `USER_SPACE_BASE/{user_id}` 下独立维护该设备的会话记录与长期记忆（`FileMemoryManager`）。

---

## 二、接口清单

| 方法 | 路径 | 鉴权 | 说明 |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | 否 | 服务存活探针 |
| `GET/POST` | `/xiaoqi/ota/` | 否 | ESP32-S3 OTA 握手，下发服务器时间与 WebSocket 地址 |
| `WS` | `/xiaoqi/v1/` | 否 | ESP32-S3 实时语音通道（60ms Opus 音频流 + `hello`/`listen`/`abort`/`stt`/`tts`/`mcp`） |
| `GET` | `/v1/models` | 是 | 查询当前环境可用模型列表（OpenAI 兼容） |
| `POST` | `/v1/chat/completions` | 是 | 流式 / 非流式对话、联网搜索与外部工具透传（OpenAI 兼容） |

---

## 三、接口详情

### 1. 健康检查：`GET /health`

用于容器健康检查与探活。

**请求示例**
```bash
curl -s http://127.0.0.1:8003/health
```

**成功响应（`200 OK`）**
```json
{
  "timestamp": "2026-12-29 17:30:00"
}
```

---

### 2. 模型列表：`GET /v1/models`

返回当前 `LLM_MODELS_ENV` 环境下 [llm_models.py](llm_models.py) 中已配置的模型 ID 列表（不含任何密钥）。

**请求头**
- `Authorization: Bearer <OPENAI_COMPAT_API_KEY>`（若启用鉴权）

**请求示例**
```bash
curl -s http://127.0.0.1:8003/v1/models \
  -H "Authorization: Bearer <OPENAI_COMPAT_API_KEY>"
```

**成功响应（`200 OK`）**
```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen4-35B-A3B",
      "object": "model",
      "created": 1798536600,
      "owned_by": "qi-agent"
    }
  ]
}
```

---

### 3. 对话补全：`POST /v1/chat/completions`

OpenAI Chat Completions 兼容接口，直接对接任意标准 OpenAI SDK 或外部语音网关。

#### 请求头
| 名称 | 必填 | 说明 |
| :--- | :---: | :--- |
| `Content-Type` | 是 | `application/json` |
| `Authorization` | 条件必填 | `Bearer <OPENAI_COMPAT_API_KEY>`（环境变量非空时必填） |
| `X-User-Id` | 否 | 指定用户 ID（优先级最高） |
| `X-Device-Id` | 否 | 指定硬件设备 ID（如 MAC 地址，次优先） |
| `X-Session-Id` | 否 | 指定会话 ID（缺省为 `voice_{user_id}`） |

#### 请求体字段
| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| `model` | `string` | 否 | `llm_models.py` 默认模型 | 指定模型键名；若传入未配置的模型名，将自动回退到当前环境默认模型 |
| `messages` | `array<Message>` | 是 | — | OpenAI 格式消息列表（至少 1 条）；`content` 支持字符串或 `[{"type": "text", "text": "..."}]` |
| `stream` | `boolean` | 否 | `false` | `true` 返回 SSE 流式输出（推荐语音场景）；`false` 返回完整 JSON |
| `user` | `string` | 否 | `xiaoqi_default` | 用户标识（当未传 `X-User-Id` / `X-Device-Id` 时生效） |
| `tools` | `array<object>` | 否 | `null` | 调用方挂载的外部工具定义（OpenAI Function Schema），如 ESP32 设备端 MCP 工具 |
| `tool_choice` | `any` | 否 | `null` | OpenAI 兼容字段（透传保留） |
| `temperature` | `number` | 否 | `null` | OpenAI 兼容字段；不传时按 `llm_models.py` 的思考/非思考模式参数生效 |
| `max_tokens` | `integer` | 否 | `null` | OpenAI 兼容字段 |

> **说明**：
> - `VOICE_ASSISTANT_MODE=true` 时，系统使用 [prompts.yaml](prompts.yaml) 中的精简语音口语 Prompt，会忽略网关附带的通用 `system` 提示，避免人设与口语规则冲突。
> - `OPENAI_COMPAT_STRIP_MARKDOWN=true`（默认开启）时，返回文本会自动经由 `VoiceStreamTextCleaner` 跨分片过滤 Markdown 符号（`**`、`#`、代码块、链接、裸 URL），确保可直接送入 TTS 朗读。
> - 内部工具（如 `web_search` 联网搜索、当前时间、记忆读写）由 Qi-Agent 内部静默执行并汇总，**不会**向网关暴露中间工具调用细节。

#### 3.1 流式响应（`stream: true`）

- 响应头：`Content-Type: text/event-stream`、`Cache-Control: no-cache`、`Connection: keep-alive`、`X-Accel-Buffering: no`。
- **语音打断（Barge-in）**：网关主动断开 HTTP 连接时，服务端自动检测断连并中止当前轮次生成，释放并发槽位。

**请求示例**
```bash
curl -N -X POST http://127.0.0.1:8003/v1/chat/completions \
  -H "Authorization: Bearer <OPENAI_COMPAT_API_KEY>" \
  -H "Content-Type: application/json" \
  -H "X-Device-Id: esp32_desk_01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "stream": true,
    "messages": [
      {"role": "user", "content": "帮我查一下上海今天天气"}
    ]
  }'
```

**SSE 返回帧序列**
```text
data: {"id":"chatcmpl-xxxx","object":"chat.completion.chunk","created":1798536600,"model":"Qwen4-35B-A3B","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-xxxx","object":"chat.completion.chunk","created":1798536600,"model":"Qwen4-35B-A3B","choices":[{"index":0,"delta":{"content":"上海今天多云，气温三到十一度，"},"finish_reason":null}]}

data: {"id":"chatcmpl-xxxx","object":"chat.completion.chunk","created":1798536600,"model":"Qwen4-35B-A3B","choices":[{"index":0,"delta":{"content":"出门记得穿外套。"},"finish_reason":null}]}

data: {"id":"chatcmpl-xxxx","object":"chat.completion.chunk","created":1798536600,"model":"Qwen4-35B-A3B","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

#### 3.2 非流式响应（`stream: false`）

**成功响应（`200 OK`）**
```json
{
  "id": "chatcmpl-xxxx",
  "object": "chat.completion",
  "created": 1798536600,
  "model": "Qwen4-35B-A3B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "上海今天多云，气温三到十一度，出门记得穿外套。"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 312,
    "completion_tokens": 24,
    "total_tokens": 336
  }
}
```

#### 3.3 外部设备 MCP 工具两阶段透传（如 ESP32 SHT40 温湿度）

当网关在 `tools` 中传入外部设备工具（例如 `self_sensor_get_environment`）且模型决定调用时，遵循标准 OpenAI 两阶段回调：

1. **第一轮响应**：Qi-Agent 暂停并返回 `finish_reason: "tool_calls"`：
   ```json
   {
     "id": "chatcmpl-xxxx",
     "object": "chat.completion",
     "created": 1798536600,
     "model": "Qwen4-35B-A3B",
     "choices": [
       {
         "index": 0,
         "message": {
           "role": "assistant",
           "content": null,
           "tool_calls": [
             {
               "id": "call_a1b2c3d4e5f67890",
               "type": "function",
               "function": {
                 "name": "self_sensor_get_environment",
                 "arguments": "{}"
               }
             }
           ]
         },
         "finish_reason": "tool_calls"
       }
     ],
     "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
   }
   ```
   （`stream: true` 时通过 `delta.tool_calls` + `finish_reason: "tool_calls"` + `data: [DONE]` 返回。）
2. **第二轮回传**：网关向 ESP32 读取传感器后，把 `assistant(tool_calls)` 与 `tool(tool_call_id, content)` 追加在 `messages` 末尾再次 POST `/v1/chat/completions`，Qi-Agent 将结合传感器数据生成自然口语回复并持久化本轮对话。

---

## 四、错误码与异常说明

| HTTP 状态码 | 场景 | 响应说明 |
| :---: | :--- | :--- |
| `400` | `messages` 中缺少有效用户输入且非工具结果回传 | `{"detail": "messages 缺少有效的用户输入"}` |
| `401` | 缺少或错误的 `Authorization` Bearer Token | `{"detail": {"error": {"message": "Invalid API key", "type": "authentication_error"}}}` |
| `422` | 请求 JSON 格式或 Pydantic 校验失败（如 `messages` 为空） | FastAPI 标准参数校验错误 |
| `500` | 非流式请求中 Agent 执行异常 | `{"detail": "<错误描述>"}` |
| `503` | 服务未完成初始化（turn runner 未就绪） | `{"detail": "OpenAI compat runner not initialized"}` |

> **流式模式异常兜底**：`stream: true` 建立 SSE 后若后端发生异常，会输出一句简短口语提示（如“抱歉，刚刚出了点小问题，请再说一遍。”）并正常发送 `finish_reason: "stop"` 与 `data: [DONE]`，避免网关或硬件卡死等待。

---

## 五、核心配置与对接示例

### 关键环境变量（`.env`）
| 变量 | 示例值 | 说明 |
| :--- | :--- | :--- |
| `LLM_MODELS_ENV` | `prod` | 选择 [llm_models.py](llm_models.py) 中的环境配置 |
| `VOICE_ASSISTANT_MODE` | `true` | 开启语音桌面助手精简 Prompt 与工具裁剪 |
| `OPENAI_COMPAT_API_KEY` | `<随机强密钥>` | `/v1/*` 接口 Bearer 鉴权密钥（留空则关闭鉴权） |
| `OPENAI_COMPAT_STRIP_MARKDOWN` | `true` | 自动清洗输出中的 Markdown 与 URL |
| `WEB_SEARCH_PROVIDER` | `auto` | `auto` / `bocha` / `tavily`（`auto` 自动优先博查并支持失败降级） |
| `TAVILY_API_KEY` / `BOCHA_API_KEY` | `<密钥>` | 联网搜索服务密钥 |
| `DASHSCOPE_API_KEY` | `<密钥>` | 阿里云百炼密钥（驱动 `qwen4-35b-a3b` LLM、`paraformer-realtime-v2` ASR 与 `cosyvoice-v2` TTS） |
| `VOICE_PUBLIC_WS_URL` | `ws://<公网IP>:8000/xiaoqi/v1/` | OTA 返回给 ESP32 的 WebSocket 语音通道地址 |
| `NETEASE_MUSIC_API_URL` | `http://netease-api:3000` | 内网网易云音乐检索服务地址 |

### ESP32 直连测试示例
```bash
# 1. 验证 OTA 握手地址
curl -s http://127.0.0.1:8003/xiaoqi/ota/

# 2. 模拟 ESP32 POST OTA 下发 WebSocket 配置
curl -s -X POST http://127.0.0.1:8003/xiaoqi/ota/ \
  -H "Content-Type: application/json" \
  -H "Device-Id: 68:ee:8f:4c:31:04" \
  -d '{"application":{"version":"2.6.1"}}'
```
