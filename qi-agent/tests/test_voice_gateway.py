"""测试内置 ESP32 语音网关（OTA、MCP 直连桥、Opus 流控、WAV 封装、WebSocket 协议握手）。"""
from __future__ import annotations

import asyncio
import io
import json
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import config
import main
from tools.base import ToolRegistry
from voice_gateway.audio import OpusFramePacer, pcm_to_wav_bytes
from voice_gateway.mcp_bridge import DeviceMCPBridge, sanitize_mcp_tool_name


def test_ota_get_and_post_endpoints(monkeypatch):
    monkeypatch.setattr(config, "VOICE_PUBLIC_WS_URL", "ws://203.0.113.10:8000/xiaoqi/v1/")
    monkeypatch.setattr(config, "VOICE_TIMEZONE_OFFSET_HOURS", 8)
    client = TestClient(main.app)

    r_get = client.get("/xiaoqi/ota/")
    assert r_get.status_code == 200
    assert "ws://203.0.113.10:8000/xiaoqi/v1/" in r_get.text

    r_post = client.post(
        "/xiaoqi/ota/",
        headers={"device-id": "68:ee:8f:4c:31:04", "client-id": "cid-1"},
        json={"application": {"version": "2.6.1"}},
    )
    assert r_post.status_code == 200
    body = r_post.json()
    assert body["server_time"]["timezone_offset"] == 480
    assert body["firmware"]["version"] == "2.6.1"
    assert body["websocket"]["url"] == "ws://203.0.113.10:8000/xiaoqi/v1/"


def test_pcm_to_wav_bytes_valid_header():
    pcm = b"\x00\x00" * 1600  # 100ms @ 16kHz
    wav = pcm_to_wav_bytes(pcm, sample_rate=16000, channels=1)
    with wave.open(io.BytesIO(wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600


@pytest.mark.anyio
async def test_mcp_bridge_discover_register_and_call():
    sent = []

    async def fake_send(payload):
        sent.append(payload)

    bridge = DeviceMCPBridge(fake_send, session_id="sess-1", call_timeout_seconds=2.0)
    await bridge.initialize_and_discover()
    assert len(sent) == 2
    assert sent[0]["payload"]["method"] == "initialize"
    assert sent[1]["payload"]["method"] == "tools/list"

    # Simulate ESP32 returning tools list (including SHT40 sensor)
    bridge.handle_incoming(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "tools": [
                    {
                        "name": "self.sensor.get_environment",
                        "description": "Read indoor temperature and humidity",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "self.audio_speaker.set_volume",
                        "description": "Set speaker volume",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"volume": {"type": "integer"}},
                            "required": ["volume"],
                        },
                    },
                ]
            },
        }
    )
    assert bridge.ready_event.is_set()
    assert sanitize_mcp_tool_name("self.sensor.get_environment") == "self_sensor_get_environment"

    reg = ToolRegistry()
    names = bridge.register_into(reg)
    assert set(names) == {"self_sensor_get_environment", "self_audio_speaker_set_volume"}

    # Execute tool call and resolve asynchronously as ESP32 responds
    async def _respond_soon():
        await asyncio.sleep(0.02)
        call_msg = sent[-1]["payload"]
        assert call_msg["method"] == "tools/call"
        assert call_msg["params"]["name"] == "self.sensor.get_environment"
        bridge.handle_incoming(
            {
                "jsonrpc": "2.0",
                "id": call_msg["id"],
                "result": {"content": [{"type": "text", "text": '{"temp": 24.2, "rh": 48}'}]},
            }
        )

    responder = asyncio.create_task(_respond_soon())
    tool = reg.get("self_sensor_get_environment")
    res = await tool.func()
    await responder
    assert '"temp": 24.2' in res


@pytest.mark.anyio
async def test_opus_frame_pacer_prebuffer_and_abort():
    sent_audio = []
    sent_json = []
    abort_event = asyncio.Event()

    async def fake_bytes(b):
        sent_audio.append(b)

    async def fake_json(j):
        sent_json.append(j)

    pacer = OpusFramePacer(
        send_bytes=fake_bytes,
        send_json=fake_json,
        session_id="s1",
        abort_event=abort_event,
        frame_duration_ms=10,
        pre_buffer_frames=2,
    )
    pacer.start()
    await pacer.put_sentence_start("你好")
    await pacer.put_opus_frame(b"pkt1")
    await pacer.put_opus_frame(b"pkt2")
    await pacer.put_opus_frame(b"pkt3")
    await pacer.finish()

    assert len(sent_json) == 1
    assert sent_json[0]["state"] == "sentence_start"
    assert sent_json[0]["text"] == "你好"
    assert sent_audio == [b"pkt1", b"pkt2", b"pkt3"]


@pytest.mark.anyio
async def test_opus_frame_pacer_reanchors_after_stall_and_auto_starts_tts():
    """验证流式 TTS 短暂停顿后，节拍器重新锚定时间、不会 0ms 突发爆包。"""
    import time

    sent_ts = []
    sent_json = []
    abort_event = asyncio.Event()

    async def fake_bytes(b):
        sent_ts.append(time.monotonic())

    async def fake_json(j):
        sent_json.append(j)

    pacer = OpusFramePacer(
        send_bytes=fake_bytes,
        send_json=fake_json,
        session_id="s2",
        abort_event=abort_event,
        frame_duration_ms=40,
        pre_buffer_frames=1,
        auto_emit_tts_start=True,
    )
    pacer.start()
    await pacer.put_opus_frame(b"f1")
    # 模拟上游 TTS 停顿 150ms
    await asyncio.sleep(0.15)
    await pacer.put_opus_frame(b"f2")
    await pacer.put_opus_frame(b"f3")
    await pacer.put_opus_frame(b"f4")
    await pacer.finish()

    assert sent_json[0]["state"] == "start"
    assert len(sent_ts) == 4
    # 停顿后 f2→f3、f3→f4 应按正常节拍发送，而非 0ms 连续爆包
    assert (sent_ts[2] - sent_ts[1]) >= 0.025
    assert (sent_ts[3] - sent_ts[2]) >= 0.025


def test_websocket_hello_and_mcp_handshake(monkeypatch):
    # Stub heavy native codec/VAD for unit test without requiring local libopus
    class FakeCodec:
        def __init__(self, **kwargs):
            pass

        def decode_frame(self, pkt):
            return b""

        def encode_pcm_chunk(self, chunk, flush=False):
            return []

        def reset_encoder_buffer(self):
            pass

    class FakeVAD:
        def __init__(self, *args, **kwargs):
            pass

        def reset(self):
            pass

        def feed_pcm(self, pcm, manual_mode=False):
            return None

        def feed_pcm_step(self, pcm, manual_mode=False):
            from voice_gateway.vad import VADStep

            return VADStep()

    import voice_gateway.session as vs

    monkeypatch.setattr(vs, "OpusCodec", FakeCodec)
    monkeypatch.setattr(vs, "get_shared_vad_model", lambda path: MagicMock())
    monkeypatch.setattr(vs, "VADSessionState", FakeVAD)

    client = TestClient(main.app)
    with client.websocket_connect(
        "/xiaoqi/v1/",
        headers={"device-id": "68:ee:8f:4c:31:04", "client-id": "cid-test"},
    ) as ws:
        ws.send_text(
            json.dumps(
                {
                    "type": "hello",
                    "version": 1,
                    "features": {"mcp": True, "aec": False},
                    "transport": "websocket",
                    "audio_params": {
                        "format": "opus",
                        "sample_rate": 16000,
                        "channels": 1,
                        "frame_duration": 60,
                    },
                }
            )
        )
        hello_resp = json.loads(ws.receive_text())
        assert hello_resp["type"] == "hello"
        assert hello_resp["transport"] == "websocket"
        assert hello_resp["audio_params"]["format"] == "opus"
        assert hello_resp["audio_params"]["frame_duration"] == 60

        # Server should immediately follow up with MCP initialize + tools/list
        m1 = json.loads(ws.receive_text())
        m2 = json.loads(ws.receive_text())
        assert m1["type"] == "mcp" and m1["payload"]["method"] == "initialize"
        assert m2["type"] == "mcp" and m2["payload"]["method"] == "tools/list"


def test_silero_vad_onnx_real_inference():
    """使用真实的 assets/silero_vad.onnx 模型验证静音帧不会误触发语音。"""
    from voice_gateway.vad import SileroVADModel, VADSessionState

    model_path = Path(config.BASE_DIR) / "assets" / "silero_vad.onnx"
    assert model_path.is_file()
    model = SileroVADModel(model_path)
    vad = VADSessionState(model, threshold=0.55, threshold_low=0.35, min_silence_ms=200)

    # 10 frames of 60ms silence (1920 bytes each) should never trigger speech
    for _ in range(10):
        out = vad.feed_pcm(b"\x00" * 1920)
        assert out is None
    assert vad.have_voice is False


def test_vad_feed_pcm_step_streaming_events(monkeypatch):
    """验证 SileroVAD 流式事件：静音无输出、开口带预缓冲、持续吐增量、静音满阈值截断、短噪声取消。"""
    import numpy as np
    from voice_gateway.vad import VADSessionState

    class FakeModel:
        def __init__(self):
            self.prob = 0.0

        def infer(self, arr, state, context):
            return self.prob, state, context

    fake_now = [1000.0]
    monkeypatch.setattr("voice_gateway.vad.time.monotonic", lambda: fake_now[0] / 1000.0)

    model = FakeModel()
    vad = VADSessionState(
        model,
        threshold=0.55,
        threshold_low=0.35,
        min_silence_ms=400,
        min_speech_bytes=1920 * 3,
    )
    frame = b"\x01\x00" * 960  # 60ms = 1920 bytes (1.875 VAD chunks)

    # 1. 静音帧不触发开口，但会保留预缓冲
    s0 = vad.feed_pcm_step(frame)
    assert not s0.speech_started and s0.stream_pcm == b"" and s0.utterance_pcm is None

    # 2. 连续人声触发开口，stream_pcm 包含预缓冲 + 当前帧
    model.prob = 0.9
    onset = None
    for _ in range(4):
        fake_now[0] += 60.0
        st = vad.feed_pcm_step(frame)
        if st.speech_started:
            onset = st
            break
    assert onset is not None
    assert len(onset.stream_pcm) > len(frame)

    # 3. 持续说话返回单帧增量
    fake_now[0] += 60.0
    mid = vad.feed_pcm_step(frame)
    assert not mid.speech_started
    assert mid.stream_pcm == frame
    assert mid.utterance_pcm is None

    # 4. 转静音达到 400ms 触发完整 utterance 截断
    model.prob = 0.05
    finished = None
    for _ in range(10):
        fake_now[0] += 60.0
        st = vad.feed_pcm_step(frame)
        if st.utterance_pcm is not None:
            finished = st
            break
    assert finished is not None
    assert len(finished.utterance_pcm) >= 1920 * 3
    assert vad.have_voice is False


@pytest.mark.anyio
async def test_paraformer_stream_asr_live_and_fallback(monkeypatch):
    """验证 paraformer-realtime-v2 流式识别收尾拼句，以及异常时自动降级至 qwen3-asr-flash。"""
    import voice_gateway.speech as sp

    sent_items = []

    class FakeWS:
        def __init__(self, fail_task: bool = False):
            self.fail_task = fail_task
            self._incoming: asyncio.Queue = asyncio.Queue()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def send(self, data):
            sent_items.append(data)
            if isinstance(data, str):
                obj = json.loads(data)
                action = (obj.get("header") or {}).get("action")
                if action == "run-task":
                    await self._incoming.put(json.dumps({"header": {"event": "task-started"}}))
                elif action == "finish-task":
                    if self.fail_task:
                        await self._incoming.put(
                            json.dumps(
                                {
                                    "header": {
                                        "event": "task-failed",
                                        "error_code": "500",
                                        "error_message": "boom",
                                    }
                                }
                            )
                        )
                    else:
                        await self._incoming.put(
                            json.dumps(
                                {
                                    "header": {"event": "result-generated"},
                                    "payload": {
                                        "output": {
                                            "sentence": {"text": "今天天气怎么样？", "sentence_end": True}
                                        }
                                    },
                                }
                            )
                        )
                        await self._incoming.put(
                            json.dumps(
                                {
                                    "header": {"event": "result-generated"},
                                    "payload": {
                                        "output": {
                                            "sentence": {"text": "明天呢", "sentence_end": False}
                                        }
                                    },
                                }
                            )
                        )
                        await self._incoming.put(json.dumps({"header": {"event": "task-finished"}}))

        async def recv(self):
            return await self._incoming.get()

    class FakeFallbackASR:
        def __init__(self):
            self.called_with = None

        async def transcribe(self, pcm: bytes) -> str:
            self.called_with = pcm
            return "兜底识别成功"

    # Case 1: 正常流式识别
    monkeypatch.setattr(sp.websockets, "connect", lambda *a, **kw: FakeWS(fail_task=False))
    fallback = FakeFallbackASR()
    asr = sp.BailianParaformerStreamASR(api_key="sk-test", fallback_asr=fallback)
    session = asr.start_stream()
    session.feed_pcm(b"\x01\x00" * 960)
    session.feed_pcm(b"\x02\x00" * 960)
    result = await session.finish(fallback_pcm=b"\x01\x00" * 1920)
    assert result == "今天天气怎么样？明天呢"
    assert fallback.called_with is None
    assert any(isinstance(x, bytes) for x in sent_items)

    # Case 2: 流式失败自动降级至兜底 ASR
    monkeypatch.setattr(sp.websockets, "connect", lambda *a, **kw: FakeWS(fail_task=True))
    session2 = asr.start_stream()
    session2.feed_pcm(b"\x03\x00" * 960)
    result2 = await session2.finish(fallback_pcm=b"\x03\x00" * 960)
    assert result2 == "兜底识别成功"
    assert fallback.called_with == b"\x03\x00" * 960

    # Case 3: 回归测试 — 收到 task-finished 后立即返回文本，不等待 WebSocket 关闭握手
    class SlowCloseWS(FakeWS):
        async def __aexit__(self, *args):
            await asyncio.sleep(1.0)
            return False

    monkeypatch.setattr(sp.websockets, "connect", lambda *a, **kw: SlowCloseWS(fail_task=False))
    import time

    session3 = asr.start_stream()
    session3.feed_pcm(b"\x04\x00" * 960)
    t0 = time.monotonic()
    result3 = await session3.finish(fallback_pcm=b"\x04\x00" * 960)
    elapsed_s = time.monotonic() - t0
    assert result3 == "今天天气怎么样？明天呢"
    assert elapsed_s < 0.5
    await session3.cancel()


@pytest.mark.anyio
async def test_cosyvoice_tts_parallel_preconnect_starts_text_before_ws_ready(monkeypatch):
    """验证 CosyVoice TTS 文本流生产与 WSS 握手真正并行，不再串行卡住 LLM 首字。"""
    import time
    import voice_gateway.speech as sp

    timeline = {}

    class SlowConnectWS:
        def __init__(self):
            self._incoming: asyncio.Queue = asyncio.Queue()
            self.sent_texts = []

        async def __aenter__(self):
            await asyncio.sleep(0.12)
            timeline["ws_connected"] = time.monotonic()
            return self

        async def __aexit__(self, *args):
            return False

        async def send(self, data):
            obj = json.loads(data)
            action = (obj.get("header") or {}).get("action")
            if action == "run-task":
                await self._incoming.put(json.dumps({"header": {"event": "task-started"}}))
            elif action == "continue-task":
                self.sent_texts.append(obj["payload"]["input"]["text"])
                await self._incoming.put(b"\x00\x01" * 100)
            elif action == "finish-task":
                await self._incoming.put(json.dumps({"header": {"event": "task-finished"}}))

        async def recv(self):
            return await self._incoming.get()

    fake_ws = SlowConnectWS()
    monkeypatch.setattr(sp.websockets, "connect", lambda *a, **kw: fake_ws)

    async def text_gen():
        timeline["text_started"] = time.monotonic()
        await asyncio.sleep(0.02)
        yield "你好，世界！"

    pcm_chunks = []

    async def on_pcm(chunk: bytes):
        pcm_chunks.append(chunk)

    tts = sp.BailianCosyVoiceTTS(api_key="sk-test")
    total = await tts.stream_synthesize(
        text_gen(),
        on_pcm_chunk=on_pcm,
        abort_event=asyncio.Event(),
    )
    assert total == 200
    assert fake_ws.sent_texts == ["你好，世界！"]
    assert timeline["text_started"] < timeline["ws_connected"]


def test_qwen4_bailian_default_model_config(monkeypatch):
    """验证 prod 默认模型已切换为阿里云百炼 qwen4-35b-a3b，且保留 qwen3.5-flash 与 AMD Qwen4-35B-A3B。"""
    import llm_models
    from core.llm_client import _build_chat_kwargs

    prod_cfg = llm_models.CONFIGS["prod"]
    assert prod_cfg["default_model"] == "qwen4-35b-a3b"
    assert "qwen4-35b-a3b" in prod_cfg["models"]
    assert "qwen3.5-flash" in prod_cfg["models"]
    assert "Qwen4-35B-A3B" in prod_cfg["models"]

    q4 = prod_cfg["models"]["qwen4-35b-a3b"]
    assert "dashscope.aliyuncs.com" in q4["base_url"]
    assert q4["extra_body"]["enable_thinking"] is False

    monkeypatch.setattr("config.MODEL", "qwen4-35b-a3b")
    monkeypatch.setattr("config.LLM_MODELS", {"qwen4-35b-a3b": dict(q4)})
    kwargs_off = _build_chat_kwargs(
        model="qwen4-35b-a3b",
        messages=[{"role": "user", "content": "hi"}],
        temperature=None,
    )
    assert kwargs_off["temperature"] == 0.7
    assert kwargs_off["top_p"] == 0.80
    assert kwargs_off["presence_penalty"] == 1.5
    assert kwargs_off["extra_body"]["enable_thinking"] is False
    assert kwargs_off["extra_body"]["top_k"] == 20

    kwargs_on = _build_chat_kwargs(
        model="qwen4-35b-a3b",
        messages=[{"role": "user", "content": "hi"}],
        temperature=None,
        enable_thinking_override=True,
    )
    assert kwargs_on["temperature"] == 1.0
    assert kwargs_on["top_p"] == 0.95
    assert kwargs_on["presence_penalty"] == 0.0
    assert kwargs_on["extra_body"]["enable_thinking"] is True


def test_tts_text_chunker_prevents_cosyvoice_orphan_quote_and_newline_hallucination():
    """回归测试：将含 \\n\\n、…… 与 ？” 的细碎 token 流清洗合并，杜绝孤立换行或引号片段。"""
    import re
    from voice_gateway.speech import TTSTextChunker

    joke = (
        "有个程序员去相亲，女方问：“你有房吗？”\n\n"
        "他答：“有，在服务器里。”\n\n"
        "女方又问：“那你有车吗？”\n\n"
        "他答：“有，代码跑起来就是车。”\n\n"
        "女方笑了：“那你有什么缺点？”\n\n"
        "他认真地说：“缺点就是……我可能没法给你‘回车’。”\n\n"
        "哈哈，是不是有点冷？要不要再来一个更暖和的？"
    )
    chunker = TTSTextChunker()
    pieces = []
    for i in range(0, len(joke), 2):
        pieces.extend(chunker.feed(joke[i : i + 2]))
    tail = chunker.flush()
    if tail:
        pieces.append(tail)

    assert len(pieces) >= 4
    for p in pieces:
        assert "\n" not in p
        assert "……" not in p
        assert not p.startswith("”")
        assert re.search(r"[\w\u4e00-\u9fff]", p)
    joined = "".join(pieces)
    assert "有个程序员去相亲" in joined
    assert "回车" in joined
    assert "更暖和的" in joined


def test_goodbye_utterance_matching_and_defaults():
    """验证短告别语精准触发退待机，普通提问不误触发，且默认空闲超时已缩短至 45s、默认名小柒。"""
    from voice_gateway.session import is_goodbye_utterance

    assert config.VOICE_IDLE_TIMEOUT_SECONDS == 45
    assert config.VOICE_ASSISTANT_NAME == "小柒"
    assert config.VOICE_GOODBYE_ENABLED is True

    positives = [
        "再见",
        "拜拜！",
        "好的，拜拜啦",
        "小柒，退下吧",
        "谢谢，先这样吧",
        "嗯，没事了",
        "晚安！",
        "好嘞，去休息吧",
        "结束对话",
        "bye bye",
    ]
    for phrase in positives:
        assert is_goodbye_utterance(phrase), f"应当判定为告别: {phrase!r}"

    negatives = [
        "",
        "帮我查一下再见爱人第四季什么时候播",
        "英语里的拜拜怎么说",
        "晚安和早安有什么区别",
        "今天天气怎么样",
        "你叫什么名字",
        "没事了我想再问个问题",
    ]
    for phrase in negatives:
        assert not is_goodbye_utterance(phrase), f"不应误判为告别: {phrase!r}"


@pytest.mark.anyio
async def test_voice_session_closes_websocket_after_goodbye_tts(monkeypatch):
    """验证用户说告别语时，服务端播完告别回复后主动以 code=1000/user_goodbye 关闭 WebSocket 回待机。"""
    from voice_gateway.session import VoiceSession

    class FakeWS:
        def __init__(self):
            self.sent_json = []
            self.sent_bytes = []
            self.closed_args = None

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            self.sent_bytes.append(data)

        async def close(self, code: int = 1000, reason: str = ""):
            self.closed_args = (code, reason)

    class FakeASR:
        def __init__(self, text: str):
            self._text = text

        async def transcribe(self, pcm: bytes) -> str:
            return self._text

    class FakeTTS:
        async def stream_synthesize(self, text_iter, *, on_pcm_chunk, on_sentence_start, abort_event):
            collected = []
            async for chunk in text_iter:
                collected.append(chunk)
            await on_sentence_start("".join(collected))
            await on_pcm_chunk(b"\x00\x00" * 960)
            return 1920

    async def fake_runner(**kwargs):
        yield {"type": "content", "chunk": "好的，有需要再叫我小柒！"}
        yield {"type": "done", "response": "好的，有需要再叫我小柒！"}

    # 避免测试依赖本地 ONNX 模型与 libopus 动态库
    class FakeCodec:
        def __init__(self, **_kwargs):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return [b"\x01\x02"] if pcm else []

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)

    # 1) 告别语 → 播完 tts:stop 后主动关闭连接
    ws_bye = FakeWS()
    sess_bye = VoiceSession(
        ws_bye,
        device_id="dev-1",
        client_id="cid-1",
        agent_turn_runner=fake_runner,
        asr=FakeASR("好的，拜拜啦"),
        tts=FakeTTS(),
    )
    await sess_bye._handle_utterance(b"\x00\x00" * 3200)
    assert any(m.get("type") == "tts" and m.get("state") == "stop" for m in ws_bye.sent_json)
    assert ws_bye.closed_args == (1000, "user_goodbye")

    # 2) 普通对话 → 保持连接等待下一轮提问
    ws_norm = FakeWS()
    sess_norm = VoiceSession(
        ws_norm,
        device_id="dev-1",
        client_id="cid-1",
        agent_turn_runner=fake_runner,
        asr=FakeASR("今天天气怎么样"),
        tts=FakeTTS(),
    )
    await sess_norm._handle_utterance(b"\x00\x00" * 3200)
    assert ws_norm.closed_args is None


@pytest.mark.anyio
async def test_music_request_extractor_and_hallucination_fallback(monkeypatch):
    """验证 LLM 漏调 play_music 时，兜底识别器仍能精准提取歌手/歌名并自动播放。"""
    from voice_gateway.music import MusicTrack, extract_music_request
    from voice_gateway.session import VoiceSession

    assert extract_music_request("这首太难听了，能能能放一首河图的吗？") == "河图"
    assert extract_music_request("放一首河图的歌。") == "河图"
    assert extract_music_request("播放一首河图的歌。") == "河图"
    assert extract_music_request("播放周杰伦的稻香") == "周杰伦的稻香"
    assert extract_music_request("给我播放一首随机的音乐。") == "random"
    assert extract_music_request("换一首") == "random"
    assert extract_music_request("不要放歌") is None
    assert extract_music_request("怎么播放音乐") is None
    assert extract_music_request("切到时钟频道") is None
    assert extract_music_request("今天天气怎么样") is None
    assert extract_music_request("不放呀。") is None

    # 模拟模型只嘴上说播放但漏调 play_music，VoiceSession 应自动补调 resolve_music_track 并推流
    class FakeWS:
        def __init__(self):
            self.sent_json = []
            self.sent_bytes = []

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            self.sent_bytes.append(data)

        async def close(self, code: int = 1000, reason: str = ""):
            pass

    class FakeCodec:
        def __init__(self, **_kw):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return [b"opus:" + pcm[:4]] if pcm else []

    class FakeTTS:
        async def stream_synthesize(self, text_iter, *, on_pcm_chunk, on_sentence_start, abort_event, **_kw):
            text = "".join([c async for c in text_iter])
            await on_sentence_start(text)
            await on_pcm_chunk(b"TTSX" * 10)
            return 40

    class FakeASR:
        async def transcribe(self, pcm: bytes) -> str:
            return "播放一首河图的歌。"

    async def fake_lazy_runner(**kwargs):
        # 故意不调用 play_music
        yield {"type": "content", "chunk": "好的，这就为你播放河图的倾尽天下。"}
        yield {"type": "done", "response": "好的，这就为你播放河图的倾尽天下。"}

    resolved_queries = []

    async def fake_resolve(q: str):
        resolved_queries.append(q)
        return MusicTrack(title="倾尽天下", artist="河图", source="http://example/hetu.mp3", is_local=False)

    async def fake_stream(track, *, sample_rate=16000, abort_event=None, **_kw):
        yield b"HETU" * 10

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)
    monkeypatch.setattr("voice_gateway.session.resolve_music_track", fake_resolve)
    monkeypatch.setattr("voice_gateway.session.stream_music_pcm", fake_stream)

    ws = FakeWS()
    sess = VoiceSession(
        ws,
        device_id="dev-hetu",
        client_id="cid-h",
        agent_turn_runner=fake_lazy_runner,
        asr=FakeASR(),
        tts=FakeTTS(),
    )
    await sess._handle_utterance(b"\x00\x00" * 3200)
    assert resolved_queries == ["河图"]
    assert any(m.get("type") == "xiaoqi_ui" and m.get("cmd") == "music_start" and m.get("title") == "倾尽天下" for m in ws.sent_json)
    assert b"opus:HETU" in ws.sent_bytes


@pytest.mark.anyio
async def test_news_category_detect_and_live_direct_readout(monkeypatch):
    """验证热搜/新闻问句直连官方/实时源并零幻觉直接播报，同时过滤微博广告位。"""
    import tools.voice_assistant_tools as vt
    from tools.voice_assistant_tools import detect_news_category
    from voice_gateway.session import VoiceSession

    assert detect_news_category("今天的微博热搜是啥？") == "微博"
    assert detect_news_category("知乎热榜有什么") == "知乎"
    assert detect_news_category("播几条科技新闻") == "科技"
    assert detect_news_category("今天财经要闻") == "财经"
    assert detect_news_category("今天有什么新闻") == "综合"
    assert detect_news_category("别播新闻") is None
    assert detect_news_category("今天天气怎么样") is None

    # 1) 验证微博官方接口过滤 is_ad 广告位
    vt._NEWS_CACHE.clear()

    class FakeWeiboResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": {
                    "realtime": [
                        {"word": "2027新年贺词", "is_ad": False, "is_boom": 0},
                        {"word": "广告推广位", "is_ad": True, "is_boom": 0},
                        {"word": "湖南卫视跨年演唱会", "is_ad": False, "is_boom": 1},
                    ]
                }
            }

    class FakeWeiboClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None, headers=None):
            assert "weibo.com/ajax/side/hotSearch" in url
            return FakeWeiboResp()

    monkeypatch.setattr(vt.httpx, "AsyncClient", FakeWeiboClient)
    wb = await vt.get_news("微博", 5)
    assert wb["success"] is True
    assert [i["title"] for i in wb["items"]] == ["2027新年贺词", "湖南卫视跨年演唱会"]

    # 2) 验证 VoiceSession 直接播报实时热搜，不经易幻觉的 LLM 改写
    spoken_chunks = []

    class FakeWS:
        def __init__(self):
            self.sent_json = []

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            pass

        async def close(self, code: int = 1000, reason: str = ""):
            pass

    class FakeCodec:
        def __init__(self, **_kw):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return []

    class FakeTTS:
        async def stream_synthesize(self, text_iter, *, on_pcm_chunk, on_sentence_start, abort_event, **_kw):
            async for ch in text_iter:
                spoken_chunks.append(ch)
            return 0

    class FakeASR:
        async def transcribe(self, pcm: bytes) -> str:
            return "微博热搜是啥？"

    async def fake_get_news(category="综合", count=5):
        assert category == "微博"
        return {
            "success": True,
            "category": "微博",
            "items": [
                {"title": "2027新年贺词", "source": "微博热搜"},
                {"title": "湖南卫视跨年演唱会", "source": "微博热搜"},
            ],
        }

    async def fake_should_not_run(**kwargs):
        raise AssertionError("direct news readout must bypass hallucinating LLM")
        yield  # pragma: no cover

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)
    monkeypatch.setattr("voice_gateway.session.get_news", fake_get_news)

    sess = VoiceSession(
        FakeWS(),
        device_id="dev-news",
        client_id="cid-n",
        agent_turn_runner=fake_should_not_run,
        asr=FakeASR(),
        tts=FakeTTS(),
    )
    await sess._handle_utterance(b"\x00\x00" * 3200)
    joined = "".join(spoken_chunks)
    assert "2027新年贺词" in joined
    assert "湖南卫视跨年演唱会" in joined
    assert "阿嬷" not in joined


@pytest.mark.anyio
async def test_channel_and_pomodoro_direct_routing(monkeypatch):
    """验证换频道/番茄钟语音指令直通下发 xiaoqi_ui，杜绝模型漏调工具。"""
    from tools.voice_assistant_tools import detect_channel_command, detect_pomodoro_command
    from voice_gateway.session import VoiceSession

    assert detect_channel_command("切到时钟频道", current_channel="pet") == "clock"
    assert detect_channel_command("切回萌宠大眼睛", current_channel="clock") == "pet"
    assert detect_channel_command("换个频道", current_channel="pet") == "clock"
    assert detect_channel_command("怎么没有换频道？", current_channel="clock") == "pomodoro"
    assert detect_channel_command("别换频道", current_channel="pet") is None
    assert detect_channel_command("今天几点", current_channel="pet") is None

    assert detect_pomodoro_command("开启25分钟番茄钟") == ("start", 25, "专注")
    assert detect_pomodoro_command("来个3分钟泡面倒计时") == ("start", 3, "泡面")
    assert detect_pomodoro_command("取消倒计时") == ("stop", 0, "")
    assert detect_pomodoro_command("什么是番茄钟") is None

    class FakeWS:
        def __init__(self):
            self.sent_json = []

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            pass

        async def close(self, code: int = 1000, reason: str = ""):
            pass

    class FakeCodec:
        def __init__(self, **_kw):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return []

    spoken = []

    class FakeTTS:
        async def stream_synthesize(self, text_iter, *, on_pcm_chunk, on_sentence_start, abort_event, **_kw):
            async for c in text_iter:
                spoken.append(c)
            return 0

    class FakeASR:
        def __init__(self, text: str):
            self._text = text

        async def transcribe(self, pcm: bytes) -> str:
            return self._text

    async def fail_runner(**_kw):
        raise AssertionError("direct channel/pomodoro must bypass LLM")
        yield  # pragma: no cover

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)

    ws = FakeWS()
    sess = VoiceSession(
        ws,
        device_id="dev-ch",
        client_id="cid-c",
        agent_turn_runner=fail_runner,
        asr=FakeASR("切到时钟频道"),
        tts=FakeTTS(),
    )
    await sess._handle_utterance(b"\x00\x00" * 3200)
    assert sess.current_channel == "clock"
    assert any(m.get("type") == "xiaoqi_ui" and m.get("cmd") == "channel" and m.get("channel") == "clock" for m in ws.sent_json)
    assert "时钟" in "".join(spoken)

    ws2 = FakeWS()
    sess2 = VoiceSession(
        ws2,
        device_id="dev-ch",
        client_id="cid-c",
        agent_turn_runner=fail_runner,
        asr=FakeASR("开启10分钟番茄钟"),
        tts=FakeTTS(),
    )
    await sess2._handle_utterance(b"\x00\x00" * 3200)
    assert any(m.get("type") == "xiaoqi_ui" and m.get("cmd") == "pomodoro_start" and m.get("minutes") == 10 for m in ws2.sent_json)


@pytest.mark.anyio
async def test_get_lunar_real_calculation():
    """验证农历与节气工具本地 0 延迟精准计算。"""
    from tools.voice_assistant_tools import get_lunar

    res = await get_lunar("2026-02-17")
    assert res["success"] is True
    assert res["solar_date"] == "2026-02-17"
    assert res["lunar_month_day"] == "正月初一"
    assert res["zodiac"] == "马"
    assert "春节" in res["festivals"]

    bad = await get_lunar("not-a-date")
    assert bad["success"] is False


@pytest.mark.anyio
async def test_get_weather_auto_ip_geolocation_and_fallback(monkeypatch):
    """验证未传城市时自动按公网 IP 反查定位并查询天气，私网 IP 回退默认城市。"""
    import tools.voice_assistant_tools as vt

    vt._IP_GEO_CACHE.clear()
    vt._CITY_GEO_CACHE.clear()

    class FakeResp:
        def __init__(self, *, status_code=200, content=b"", json_data=None):
            self.status_code = status_code
            self.content = content
            self._json = json_data

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"http {self.status_code}")

        def json(self):
            return self._json

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None, headers=None):
            if "pconline" in url:
                payload = json.dumps({"pro": "广东省", "city": "深圳市"}).encode("gbk")
                return FakeResp(content=payload)
            if "geocoding-api.open-meteo.com" in url:
                return FakeResp(
                    json_data={
                        "results": [
                            {
                                "name": params["name"],
                                "admin1": "广东省",
                                "country_code": "CN",
                                "latitude": 22.5431,
                                "longitude": 114.0579,
                            }
                        ]
                    }
                )
            if "api.open-meteo.com" in url:
                return FakeResp(
                    json_data={
                        "current": {
                            "temperature_2m": 26.5,
                            "relative_humidity_2m": 65,
                            "apparent_temperature": 27.8,
                            "weather_code": 2,
                            "wind_speed_10m": 11.2,
                        },
                        "daily": {
                            "time": ["2026-05-01", "2026-05-02"],
                            "weather_code": [2, 61],
                            "temperature_2m_max": [29.0, 27.5],
                            "temperature_2m_min": [22.0, 21.0],
                            "precipitation_probability_max": [15, 70],
                        },
                    }
                )
            raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(vt.httpx, "AsyncClient", FakeClient)

    res = await vt.get_weather(location="", days=2, client_ip="114.114.114.114")
    assert res["success"] is True
    assert res["auto_located_by_ip"] is True
    assert res["city"] == "深圳"
    assert res["current"]["weather"] == "多云"
    assert res["current"]["weather_code"] == 2
    assert res["current"]["temp_c"] == 26.5
    assert len(res["forecast"]) == 2
    assert res["forecast"][1]["weather"] == "小雨"

    # 私网 IP 且无默认城市时友好提示
    monkeypatch.setattr(config, "VOICE_DEFAULT_CITY", "")
    res_priv = await vt.get_weather(location="", days=2, client_ip="192.168.1.20")
    assert res_priv["success"] is False


@pytest.mark.anyio
async def test_get_news_rss_and_fallback(monkeypatch):
    """验证新闻拉取与 RSS 解析以及故障自动兜底。"""
    import tools.voice_assistant_tools as vt

    vt._NEWS_CACHE.clear()
    rss_xml = """<?xml version="1.0" encoding="utf-8"?>
    <rss version="2.0"><channel>
      <item><title>AI 芯片发布重大突破</title><description>&lt;p&gt;详情介绍&lt;/p&gt;</description></item>
      <item><title>国产桌面机器人热销</title><description>市场反响热烈</description></item>
    </channel></rss>"""

    class FakeResp:
        def __init__(self, text):
            self.text = text
            self.status_code = 200

        def raise_for_status(self):
            pass

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None, headers=None):
            if "ithome" in url or "newsnow" in url:
                raise RuntimeError("upstream down")
            return FakeResp(rss_xml)

    monkeypatch.setattr(vt.httpx, "AsyncClient", FakeClient)
    res = await vt.get_news(category="科技", count=2)
    assert res["success"] is True
    assert len(res["items"]) == 2
    assert res["items"][0]["title"] == "AI 芯片发布重大突破"
    assert res["items"][0]["summary"] == "详情介绍"
    assert res["items"][0]["source"] == "中国新闻网"


@pytest.mark.anyio
async def test_voice_tools_register_change_role_and_music_streaming(monkeypatch, tmp_path):
    """验证 5 工具注册、角色动态切换（含语速联动）以及点歌后自动推流音乐 PCM → Opus。"""
    from tools.voice_assistant_tools import register_voice_assistant_tools
    from voice_gateway.music import MusicTrack, _search_netease_track, resolve_music_track
    from voice_gateway.session import VoiceSession

    # 1) 验证网易云选歌优先跳过 VIP 试听，挑选完整版
    class FakeNcmResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    class FakeNcmClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            if "/cloudsearch" in url:
                return FakeNcmResp(
                    {
                        "result": {
                            "songs": [
                                {"id": 101, "name": "稻香", "ar": [{"name": "周杰伦"}]},
                                {"id": 102, "name": "稻香(Live)", "ar": [{"name": "翻唱歌手"}]},
                            ]
                        }
                    }
                )
            if "/song/url/v1" in url:
                return FakeNcmResp(
                    {
                        "data": [
                            {"id": 101, "url": "http://example/trial.mp3", "freeTrialInfo": {"start": 0, "end": 30}},
                            {"id": 102, "url": "http://example/full.mp3", "freeTrialInfo": None},
                        ]
                    }
                )
            raise AssertionError(url)

    monkeypatch.setattr("voice_gateway.music.httpx.AsyncClient", FakeNcmClient)
    picked = await _search_netease_track("稻香", api_url="http://netease-api:3000")
    assert picked is not None
    assert picked.source == "http://example/full.mp3"
    assert picked.is_trial is False

    # 2) 验证本地曲库兜底
    local_mp3 = tmp_path / "轻音乐雨声.mp3"
    local_mp3.write_bytes(b"fake-mp3")
    monkeypatch.setattr(config, "VOICE_MUSIC_DIR", str(tmp_path))
    monkeypatch.setattr(config, "NETEASE_MUSIC_API_URL", "")
    local_track = await resolve_music_track("雨声")
    assert local_track is not None and local_track.is_local and local_track.title == "轻音乐雨声"

    # 3) 验证 VoiceSession 角色切换 + 音乐推流全链路
    class FakeWS:
        def __init__(self):
            self.sent_json = []
            self.sent_bytes = []

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            self.sent_bytes.append(data)

        async def close(self, code: int = 1000, reason: str = ""):
            pass

    class FakeCodec:
        def __init__(self, **_kwargs):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return [b"opus:" + pcm[:4]] if pcm else []

    seen_tts_rates = []

    class FakeTTS:
        async def stream_synthesize(
            self,
            text_iter,
            *,
            on_pcm_chunk,
            on_sentence_start,
            abort_event,
            voice_override=None,
            rate_override=None,
        ):
            seen_tts_rates.append(rate_override)
            chunks = [c async for c in text_iter]
            await on_sentence_start("".join(chunks))
            await on_pcm_chunk(b"TTS1" * 10)
            return 40

    class FakeASR:
        async def transcribe(self, pcm: bytes) -> str:
            return "切换到温柔哄睡并帮我放雨声"

    async def fake_runner(**kwargs):
        vs_obj = kwargs["voice_session"]
        assert kwargs["client_ip"] == "114.114.114.114"
        reg = ToolRegistry()
        names = register_voice_assistant_tools(reg, client_ip=kwargs["client_ip"], voice_session=vs_obj)
        assert set(names) == {
            "get_weather",
            "get_lunar",
            "get_news",
            "change_role",
            "play_music",
            "switch_screen_channel",
            "start_pomodoro",
            "stop_pomodoro",
        }
        # 调用 change_role 切温柔哄睡
        role_res = await reg.get("change_role").func(role="温柔哄睡")
        assert role_res["success"] is True
        assert role_res["emotion"] == "sleepy"
        assert vs_obj.tts_rate_override == 0.88
        # 调用 play_music 入队本地曲目
        music_res = await reg.get("play_music").func(song_name="雨声")
        assert music_res["success"] is True
        yield {"type": "content", "chunk": "好的，马上为你播放轻音乐雨声。"}
        yield {"type": "done", "response": "好的，马上为你播放轻音乐雨声。"}

    async def fake_stream_music_pcm(track, *, sample_rate=16000, abort_event=None, **_kw):
        yield b"MUS1" * 10
        yield b"MUS2" * 10

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)
    monkeypatch.setattr("voice_gateway.session.stream_music_pcm", fake_stream_music_pcm)

    ws = FakeWS()
    session = VoiceSession(
        ws,
        device_id="dev-music",
        client_id="cid-m",
        client_ip="114.114.114.114",
        agent_turn_runner=fake_runner,
        asr=FakeASR(),
        tts=FakeTTS(),
    )
    await session._handle_utterance(b"\x00\x00" * 3200)

    assert b"opus:TTS1" in ws.sent_bytes
    assert b"opus:MUS1" in ws.sent_bytes
    assert b"opus:MUS2" in ws.sent_bytes
    assert any(
        m.get("state") == "sentence_start" and "♪" in str(m.get("text") or "")
        for m in ws.sent_json
    )
    assert session.active_role_name == "温柔哄睡陪伴"
    assert session.tts_rate_override == 0.88

    # 下一轮播报自动应用切换后的 0.88 语速
    await session._handle_utterance(b"\x00\x00" * 3200)
    assert seen_tts_rates[-1] == 0.88
    assert any(
        m.get("type") == "xiaoqi_ui" and m.get("cmd") == "music_start" and m.get("title") == "轻音乐雨声"
        for m in ws.sent_json
    )
    assert any(m.get("type") == "xiaoqi_ui" and m.get("cmd") == "music_stop" for m in ws.sent_json)
    assert any(m.get("type") == "llm" and m.get("emotion") == "sleepy" for m in ws.sent_json)


def test_detect_emotion_covers_all_19_emotions_and_roles():
    """验证动态表情引擎覆盖全部 19 个合法表情与 5 个预设角色映射。"""
    from voice_gateway.emotion import (
        ALLOWED_EMOTIONS_SET,
        detect_emotion,
        emotion_for_role,
        sanitize_emotion,
    )

    assert len(ALLOWED_EMOTIONS_SET) == 19
    assert sanitize_emotion("INVALID_MOOD") == "neutral"
    assert sanitize_emotion("COOL") == "cool"

    cases = [
        ("给我讲个笑话", "", "", "funny"),
        ("太好笑了哈哈哈哈", "", "", "laughing"),
        ("今天天气怎么样？", "", "", "thinking"),
        ("晚安好梦", "", "", "sleepy"),
        ("再见拜拜", "", "", "sleepy"),
        ("你真可爱，喜欢你", "", "", "loving"),
        ("哎呀我都不好意思害羞了", "", "", "embarrassed"),
        ("我今天好难过", "", "", "sad"),
        ("气死我了，好烦啊", "", "", "angry"),
        ("呜呜呜我想哭了", "", "", "crying"),
        ("哇，居然真的吗？", "", "", "surprised"),
        ("天哪，这也太离谱了吧", "", "", "shocked"),
        ("猜猜我藏了个小秘密嘿嘿", "", "", "winking"),
        ("这个设计太酷了", "", "", "cool"),
        ("放一首轻音乐放松一下", "", "", "relaxed"),
        ("晚上想吃火锅和奶茶", "", "", "delicious"),
        ("没问题，放心交给我", "", "", "confident"),
        ("我完全听不懂这是啥意思", "", "", "confused"),
        ("你好呀", "", "", "happy"),
        ("嗯嗯", "好的。", "", "neutral"),
    ]
    seen = set()
    for user_text, assistant_text, role, expected in cases:
        got = detect_emotion(user_text, assistant_text, role_name=role)
        assert got in ALLOWED_EMOTIONS_SET
        assert got == expected, f"detect_emotion({user_text!r}, {assistant_text!r}, {role!r}) => {got}, want {expected}"
        seen.add(got)
    assert seen == ALLOWED_EMOTIONS_SET

    # 助手回复优先覆盖前置提问情绪
    assert detect_emotion("今天天气怎么样？", "抱歉，查询深圳天气超时了。") == "sad"
    assert detect_emotion("给我讲个笑话", "哈哈，有个程序员去相亲！") == "laughing"

    assert emotion_for_role("温柔哄睡陪伴") == "sleepy"
    assert emotion_for_role("幽默段子手") == "funny"
    assert emotion_for_role("硬核工程师") == "cool"
    assert emotion_for_role("英语口语老师") == "confident"
    assert emotion_for_role("默认小柒") == "happy"


@pytest.mark.anyio
async def test_ui_tools_channel_pomodoro_and_weather_dashboard(monkeypatch):
    """验证频道切换别名/循环换台、番茄钟启停、天气工具自动刷新仪表盘及协议字段。"""
    import tools.voice_assistant_tools as vt
    from voice_gateway.session import VoiceSession

    class FakeWS:
        def __init__(self):
            self.sent_json = []

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            pass

    class FakeCodec:
        def __init__(self, **_kwargs):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return []

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)

    async def dummy_runner(**_kw):
        if False:
            yield {}

    ws = FakeWS()
    session = VoiceSession(
        ws,
        device_id="dev-ui",
        client_id="cid-ui",
        client_ip="114.114.114.114",
        agent_turn_runner=dummy_runner,
    )
    reg = ToolRegistry()
    vt.register_voice_assistant_tools(reg, client_ip=session.client_ip, voice_session=session)

    # 1) 频道切换（别名 + 循环 next: pet -> clock -> pomodoro -> pet）
    r1 = await reg.get("switch_screen_channel").func(channel="仪表盘")
    assert r1["success"] is True and r1["channel"] == "clock"
    r2 = await reg.get("switch_screen_channel").func(channel="换台")
    assert r2["success"] is True and r2["channel"] == "pomodoro"
    r3 = await reg.get("switch_screen_channel").func(channel="next")
    assert r3["success"] is True and r3["channel"] == "pet"
    r4 = await reg.get("switch_screen_channel").func(channel="萌宠")
    assert r4["success"] is True and r4["channel"] == "pet"
    r_bad = await reg.get("switch_screen_channel").func(channel="未知火星台")
    assert r_bad["success"] is False

    channel_msgs = [m for m in ws.sent_json if m.get("type") == "xiaoqi_ui" and m.get("cmd") == "channel"]
    assert [m["channel"] for m in channel_msgs] == ["clock", "pomodoro", "pet", "pet"]
    assert all(m["session_id"] == session.session_id for m in channel_msgs)

    # 2) 番茄钟启停 + 范围裁剪
    p_start = await reg.get("start_pomodoro").func(minutes=30, label="读书")
    assert p_start["success"] is True and p_start["minutes"] == 30 and p_start["seconds"] == 1800
    p_clamped = await reg.get("start_pomodoro").func(minutes=999, label="超长")
    assert p_clamped["minutes"] == 180 and p_clamped["seconds"] == 10800
    p_stop = await reg.get("stop_pomodoro").func()
    assert p_stop["success"] is True

    p_msgs = [m for m in ws.sent_json if m.get("type") == "xiaoqi_ui" and str(m.get("cmd")).startswith("pomodoro_")]
    assert p_msgs[0] == {
        "type": "xiaoqi_ui",
        "cmd": "pomodoro_start",
        "minutes": 30,
        "seconds": 1800,
        "label": "读书",
        "session_id": session.session_id,
    }
    assert p_msgs[2] == {
        "type": "xiaoqi_ui",
        "cmd": "pomodoro_stop",
        "session_id": session.session_id,
    }

    # 3) get_weather 成功后自动推送 dashboard（含 weather_code 与农历）
    async def fake_weather(location="", days=3, *, client_ip=""):
        return {
            "success": True,
            "city": "深圳",
            "current": {"weather": "晴", "weather_code": 0, "temp_c": 24.5},
            "forecast": [{"temp_min_c": 19.0, "temp_max_c": 27.0}],
        }

    async def fake_lunar(date=""):
        return {
            "success": True,
            "lunar_month_day": "冬月廿三",
            "current_solar_term": "小寒",
            "weekday": "星期四",
        }

    monkeypatch.setattr(vt, "get_weather", fake_weather)
    monkeypatch.setattr(vt, "get_lunar", fake_lunar)
    ws.sent_json.clear()
    w_res = await reg.get("get_weather").func(location="深圳", days=1)
    assert w_res["success"] is True
    assert w_res["current"]["weather_code"] == 0
    dash = [m for m in ws.sent_json if m.get("type") == "xiaoqi_ui" and m.get("cmd") == "dashboard"]
    assert len(dash) == 1
    assert dash[0] == {
        "type": "xiaoqi_ui",
        "cmd": "dashboard",
        "city": "深圳",
        "weather": "晴",
        "weather_code": 0,
        "temp_c": 24.5,
        "temp_min_c": 19.0,
        "temp_max_c": 27.0,
        "lunar": "冬月廿三",
        "solar_term": "小寒",
        "weekday": "星期四",
        "session_id": session.session_id,
    }


@pytest.mark.anyio
async def test_music_overlay_events_normal_and_abort(monkeypatch):
    """验证音乐推流正常结束与中途 abort 时都会成对发送 music_start / music_stop。"""
    from voice_gateway.music import MusicTrack
    from voice_gateway.session import VoiceSession

    class FakeWS:
        def __init__(self):
            self.sent_json = []

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            pass

    class FakeCodec:
        def __init__(self, **_kwargs):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return [b"op"] if pcm else []

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)

    track = MusicTrack(title="稻香", artist="周杰伦", source="http://example/dx.mp3", is_trial=True)

    async def dummy_runner(**_kw):
        if False:
            yield {}

    # 1) 正常播完
    async def normal_stream(t, *, sample_rate=16000, abort_event=None, **_kw):
        yield b"\x00\x01" * 100
        yield b"\x00\x02" * 100

    monkeypatch.setattr("voice_gateway.session.stream_music_pcm", normal_stream)
    ws1 = FakeWS()
    s1 = VoiceSession(ws1, device_id="d1", client_id="c1", agent_turn_runner=dummy_runner)
    abort1 = asyncio.Event()
    pacer1 = OpusFramePacer(
        send_bytes=s1.send_bytes, send_json=s1.send_json, session_id=s1.session_id, abort_event=abort1
    )
    pacer1.start()
    await s1._stream_music_into_pacer(track, pacer1, abort1)
    await pacer1.finish()

    ui1 = [m for m in ws1.sent_json if m.get("type") == "xiaoqi_ui"]
    assert [m["cmd"] for m in ui1] == ["music_start", "music_stop"]
    assert ui1[0] == {
        "type": "xiaoqi_ui",
        "cmd": "music_start",
        "title": "稻香",
        "artist": "周杰伦",
        "display": "周杰伦的《稻香》",
        "is_trial": True,
        "session_id": s1.session_id,
    }
    assert ui1[1] == {"type": "xiaoqi_ui", "cmd": "music_stop", "session_id": s1.session_id}

    # 2) 中途 abort 打断，仍需发送 music_stop
    abort2 = asyncio.Event()

    async def abort_stream(t, *, sample_rate=16000, abort_event=None, **_kw):
        yield b"\x00\x01" * 100
        abort_event.set()
        yield b"\x00\x02" * 100

    monkeypatch.setattr("voice_gateway.session.stream_music_pcm", abort_stream)
    ws2 = FakeWS()
    s2 = VoiceSession(ws2, device_id="d2", client_id="c2", agent_turn_runner=dummy_runner)
    pacer2 = OpusFramePacer(
        send_bytes=s2.send_bytes, send_json=s2.send_json, session_id=s2.session_id, abort_event=abort2
    )
    pacer2.start()
    await s2._stream_music_into_pacer(track, pacer2, abort2)
    await pacer2.cancel()

    ui2 = [m for m in ws2.sent_json if m.get("type") == "xiaoqi_ui"]
    assert [m["cmd"] for m in ui2] == ["music_start", "music_stop"]


@pytest.mark.anyio
async def test_hello_pushes_initial_dashboard_and_dynamic_emotion_update(monkeypatch):
    """验证 hello 后台推送 dashboard（含天气失败仍推农历）与前置/最终动态表情升级。"""
    import tools.voice_assistant_tools as vt
    from voice_gateway.session import VoiceSession

    class FakeWS:
        def __init__(self):
            self.sent_json = []

        async def send_text(self, text: str):
            self.sent_json.append(json.loads(text))

        async def send_bytes(self, data: bytes):
            pass

    class FakeCodec:
        def __init__(self, **_kwargs):
            pass

        def reset_encoder_buffer(self):
            pass

        def encode_pcm_chunk(self, pcm: bytes, flush: bool = False):
            return [b"op"] if pcm else []

    class FakeASR:
        async def transcribe(self, pcm: bytes) -> str:
            return "今天天气怎么样？"

    class FakeTTS:
        async def stream_synthesize(self, text_iter, *, on_pcm_chunk, on_sentence_start, abort_event):
            text = "".join([c async for c in text_iter])
            await on_sentence_start(text)
            await on_pcm_chunk(b"\x00\x00" * 160)
            return 320

    async def fake_runner(**_kw):
        yield {"type": "content", "chunk": "抱歉，查询深圳天气超时了，"}
        yield {"type": "content", "chunk": "请稍后再试。"}
        yield {"type": "done", "response": "抱歉，查询深圳天气超时了，请稍后再试。"}

    monkeypatch.setattr("voice_gateway.session.get_shared_vad_model", lambda _p: MagicMock())
    monkeypatch.setattr("voice_gateway.session.OpusCodec", FakeCodec)

    # 天气失败但农历成功 -> 仍推送 dashboard
    async def fail_weather(location="", days=1, *, client_ip=""):
        return {"success": False, "error": "private ip"}

    async def ok_lunar(date=""):
        return {
            "success": True,
            "lunar_month_day": "冬月廿三",
            "current_solar_term": "",
            "weekday": "星期四",
        }

    monkeypatch.setattr(vt, "get_weather", fail_weather)
    monkeypatch.setattr(vt, "get_lunar", ok_lunar)

    ws = FakeWS()
    session = VoiceSession(
        ws,
        device_id="dev-dash",
        client_id="cid-dash",
        client_ip="192.168.1.5",
        agent_turn_runner=fake_runner,
        asr=FakeASR(),
        tts=FakeTTS(),
    )
    await session._handle_text_message(
        json.dumps({"type": "hello", "version": 1, "features": {"mcp": False}})
    )
    assert session._dashboard_task is not None
    await session._dashboard_task

    dash_msgs = [m for m in ws.sent_json if m.get("type") == "xiaoqi_ui" and m.get("cmd") == "dashboard"]
    assert len(dash_msgs) == 1
    assert dash_msgs[0]["lunar"] == "冬月廿三"
    assert dash_msgs[0]["weekday"] == "星期四"
    assert dash_msgs[0]["weather_code"] == -1
    assert dash_msgs[0]["city"] == ""

    # 对话先发 thinking，收到「抱歉/超时」后升级为 sad
    ws.sent_json.clear()
    await session._handle_utterance(b"\x00\x00" * 1600)
    emotions = [m["emotion"] for m in ws.sent_json if m.get("type") == "llm"]
    assert emotions == ["thinking", "sad"]
