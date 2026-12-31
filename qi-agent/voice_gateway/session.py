"""ESP32 WebSocket 实时语音会话编排（SileroVAD 控尾流式 ASR → Qi-Agent + MCP → 并行预建连 CosyVoice → Opus Pacer）。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
import uuid
from typing import Any, AsyncGenerator, AsyncIterator, Callable, Optional, Union

from fastapi import WebSocket, WebSocketDisconnect

import config
from api.openai_compat_routes import VoiceStreamTextCleaner
from core.logging_config import get_logger
from voice_gateway.audio import AUDIO_FRAME_DURATION_MS, PRE_BUFFER_FRAMES, OpusCodec, OpusFramePacer
from voice_gateway.emotion import detect_emotion, sanitize_emotion
from voice_gateway.mcp_bridge import DeviceMCPBridge
from voice_gateway.music import MusicTrack, extract_music_request, resolve_music_track, stream_music_pcm
from tools.voice_assistant_tools import (
    SCREEN_CHANNEL_LABELS,
    detect_channel_command,
    detect_news_category,
    detect_pomodoro_command,
    get_news,
)
from voice_gateway.speech import (
    BailianCosyVoiceTTS,
    BailianParaformerStreamASR,
    BailianParaformerStreamSession,
    BailianQwen3ASR,
    get_cached_wakeup_opus,
)
from voice_gateway.vad import VADSessionState, get_shared_vad_model

logger = get_logger("voice_session")

_SAFE_DEVICE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_GOODBYE_PUNCT_RE = re.compile(r"[\s,，。！!？?、~～\.…·]+")
_GOODBYE_PREFIX_RE = re.compile(
    r"^(?:好的|好吧|好嘞|好呀|好了|行|行吧|嗯|哦|谢谢|多谢|感谢|小柒|小智|助手)+"
)
_GOODBYE_CORE_RE = re.compile(
    r"^(?:"
    r"再见(?:啦|咯|了|吧)?"
    r"|拜拜(?:啦|咯|了|吧)?"
    r"|回见(?:啦|吧)?"
    r"|回头见(?:啦|吧)?"
    r"|下次见(?:啦|吧)?"
    r"|退下(?:吧|啦|了)?"
    r"|下去吧"
    r"|去休息(?:吧|啦)?"
    r"|休息(?:吧|去吧)"
    r"|休眠(?:吧)?"
    r"|闭嘴(?:吧)?"
    r"|先这样(?:吧|啦|了)?"
    r"|就这样(?:吧|啦|了)?"
    r"|没事了(?:谢谢|拜拜|再见)?"
    r"|没什么事了"
    r"|没有事了"
    r"|不用了(?:谢谢|拜拜|再见)?"
    r"|结束了|结束对话|关闭对话|退出对话"
    r"|晚安(?:啦|咯|好梦)?"
    r"|bye(?:bye)?"
    r"|goodbye"
    r")+$",
    re.IGNORECASE,
)


def is_goodbye_utterance(text: str) -> bool:
    """判断用户语音是否为明确的短告别/退待机指令（避免误杀包含“再见/拜拜”的普通提问）。"""
    cleaned = _GOODBYE_PUNCT_RE.sub("", str(text or "").strip())
    if not cleaned or len(cleaned) > 16:
        return False
    stripped = _GOODBYE_PREFIX_RE.sub("", cleaned)
    if not stripped:
        return False
    return bool(_GOODBYE_CORE_RE.match(stripped))


def _device_to_user_id(device_id: str) -> str:
    cleaned = _SAFE_DEVICE_RE.sub("_", str(device_id or "").strip()).strip("._-")
    if not cleaned:
        return getattr(config, "OPENAI_COMPAT_DEFAULT_USER_ID", "xiaoqi_default")
    return f"esp32_{cleaned[:48]}"


def _build_default_asr() -> Union[BailianParaformerStreamASR, BailianQwen3ASR]:
    asr_model = str(getattr(config, "VOICE_ASR_MODEL", "paraformer-realtime-v2") or "").strip()
    if asr_model.lower().startswith("paraformer"):
        return BailianParaformerStreamASR(model=asr_model)
    return BailianQwen3ASR(model=asr_model or "qwen3-asr-flash")


class VoiceSession:
    """管理单台 ESP32-S3 设备的完整 WebSocket 实时语音交互生命周期。"""

    def __init__(
        self,
        websocket: WebSocket,
        *,
        device_id: str,
        client_id: str,
        client_ip: str = "",
        agent_turn_runner: Callable[..., AsyncGenerator[dict, None]],
        asr: Optional[Union[BailianParaformerStreamASR, BailianQwen3ASR]] = None,
        tts: Optional[BailianCosyVoiceTTS] = None,
    ):
        self.ws = websocket
        self.device_id = device_id or "unknown"
        self.client_id = client_id or ""
        self.client_ip = str(client_ip or "").strip()
        self.user_id = _device_to_user_id(self.device_id)
        self.session_id = uuid.uuid4().hex
        self.agent_session_id = f"voice_{self.user_id}"
        self._agent_turn_runner = agent_turn_runner

        self.out_sample_rate = int(getattr(config, "VOICE_TTS_SAMPLE_RATE", 16000))
        self.pre_buffer_frames = max(
            1, int(getattr(config, "VOICE_TTS_PRE_BUFFER_FRAMES", PRE_BUFFER_FRAMES))
        )
        self.asr = asr or _build_default_asr()
        self._use_stream_asr = callable(getattr(self.asr, "start_stream", None))
        self.tts = tts or BailianCosyVoiceTTS(sample_rate=self.out_sample_rate)

        self.codec = OpusCodec(
            in_sample_rate=16000,
            out_sample_rate=self.out_sample_rate,
            frame_duration_ms=AUDIO_FRAME_DURATION_MS,
        )
        vad_model = get_shared_vad_model(getattr(config, "VOICE_VAD_MODEL_PATH", "assets/silero_vad.onnx"))
        self.vad = VADSessionState(
            vad_model,
            threshold=float(getattr(config, "VOICE_VAD_THRESHOLD", 0.55)),
            threshold_low=float(getattr(config, "VOICE_VAD_THRESHOLD_LOW", 0.35)),
            min_silence_ms=int(getattr(config, "VOICE_VAD_MIN_SILENCE_MS", 400)),
        )

        self._send_lock = asyncio.Lock()
        self.mcp_bridge = DeviceMCPBridge(
            self.send_json,
            session_id=self.session_id,
        )

        self.features: dict[str, Any] = {}
        self.listen_mode: str = "auto"
        self.is_listening: bool = False
        self.is_speaking: bool = False
        self.closed: bool = False
        self.last_activity_at: float = time.monotonic()
        self._ignore_audio_until: float = 0.0

        self._asr_stream: Optional[BailianParaformerStreamSession] = None
        self._active_abort: Optional[asyncio.Event] = None
        self._active_turn_task: Optional[asyncio.Task] = None

        # 动态角色人设、屏幕频道与音乐播放队列（单会话内生效）
        self.active_role_name: str = ""
        self.active_role_prompt: str = ""
        self.tts_rate_override: Optional[float] = None
        self.tts_voice_override: Optional[str] = None
        self.pending_music_track: Optional[MusicTrack] = None
        self.current_channel: str = "pet"
        self._current_emotion: str = ""
        self._role_emotion_emitted: bool = False
        self._dashboard_task: Optional[asyncio.Task] = None

    def set_role(
        self,
        *,
        role_name: str,
        role_prompt: str,
        tts_rate: Optional[float] = None,
        tts_voice: Optional[str] = None,
    ) -> None:
        self.active_role_name = str(role_name or "").strip()
        self.active_role_prompt = str(role_prompt or "").strip()
        self.tts_rate_override = float(tts_rate) if tts_rate is not None else None
        self.tts_voice_override = str(tts_voice).strip() if tts_voice else None
        logger.info(
            f"[voice_session] 角色切换 device={self.device_id} role={self.active_role_name or 'default'} "
            f"rate={self.tts_rate_override} voice={self.tts_voice_override}"
        )

    def queue_music(self, track: MusicTrack) -> None:
        self.pending_music_track = track
        logger.info(
            f"[voice_session] 音乐入队 device={self.device_id} track={track.display_name} "
            f"provider={track.provider} trial={track.is_trial}"
        )

    async def send_json(self, payload: dict) -> None:
        if self.closed:
            return
        async with self._send_lock:
            if self.closed:
                return
            await self.ws.send_text(json.dumps(payload, ensure_ascii=False))

    async def send_bytes(self, data: bytes) -> None:
        if self.closed:
            return
        async with self._send_lock:
            if self.closed:
                return
            await self.ws.send_bytes(data)

    async def send_emotion(self, emotion: str, *, force: bool = True) -> str:
        safe = sanitize_emotion(emotion)
        if not force and safe == self._current_emotion:
            return safe
        self._current_emotion = safe
        await self.send_json(
            {"type": "llm", "emotion": safe, "session_id": self.session_id}
        )
        return safe

    async def send_ui(self, payload: dict[str, Any]) -> None:
        if self.closed:
            return
        msg = dict(payload)
        msg["type"] = "xiaoqi_ui"
        msg["session_id"] = self.session_id
        await self.send_json(msg)

    async def set_screen_channel(self, channel: str) -> str:
        from tools.voice_assistant_tools import resolve_screen_channel

        resolved = resolve_screen_channel(channel, current_channel=self.current_channel)
        if resolved is None:
            resolved = "pet"
        self.current_channel = resolved
        await self.send_ui({"cmd": "channel", "channel": resolved})
        logger.info(
            f"[voice_session] 屏幕切换频道 device={self.device_id} channel={resolved}"
        )
        return resolved

    async def start_pomodoro(self, minutes: int = 25, label: str = "专注") -> dict[str, Any]:
        try:
            mins = int(minutes if minutes is not None else 25)
        except (TypeError, ValueError):
            mins = 25
        mins = max(1, min(180, mins))
        clean_label = str(label or "专注").strip() or "专注"
        self.current_channel = "pomodoro"
        payload = {
            "cmd": "pomodoro_start",
            "minutes": mins,
            "seconds": mins * 60,
            "label": clean_label,
        }
        await self.send_ui(payload)
        logger.info(
            f"[voice_session] 启动番茄钟 device={self.device_id} minutes={mins} label={clean_label}"
        )
        return payload

    async def stop_pomodoro(self) -> None:
        await self.send_ui({"cmd": "pomodoro_stop"})
        logger.info(f"[voice_session] 停止番茄钟 device={self.device_id}")

    async def push_dashboard(
        self,
        weather_data: Optional[dict[str, Any]] = None,
        lunar_data: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        if self.closed:
            return None
        from tools.voice_assistant_tools import get_lunar, get_weather

        if lunar_data is None:
            try:
                lunar_data = await get_lunar("")
            except Exception as exc:
                logger.warning(f"[voice_session] 获取农历失败: {exc}")
                lunar_data = {}

        if weather_data is None:
            try:
                weather_data = await get_weather("", days=1, client_ip=self.client_ip)
            except Exception as exc:
                logger.warning(f"[voice_session] 获取天气失败: {exc}")
                weather_data = {}

        w_ok = isinstance(weather_data, dict) and bool(weather_data.get("success"))
        cur = (weather_data.get("current") or {}) if w_ok else {}
        forecast = (weather_data.get("forecast") or []) if w_ok else []
        day0 = forecast[0] if forecast and isinstance(forecast[0], dict) else {}

        l_ok = isinstance(lunar_data, dict) and bool(lunar_data.get("success"))

        def _opt_float(val: Any) -> Optional[float]:
            if val is None:
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None

        def _opt_int(val: Any, default: int = -1) -> int:
            if val is None:
                return default
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        # 若天气不可用（如私网 IP/离线），仍推送农历信息并用 weather_code=-1 标识无天气数据
        payload: dict[str, Any] = {
            "cmd": "dashboard",
            "city": str(weather_data.get("city") or "") if w_ok else "",
            "weather": str(cur.get("weather") or "") if w_ok else "",
            "weather_code": _opt_int(cur.get("weather_code"), -1) if w_ok else -1,
            "temp_c": _opt_float(cur.get("temp_c")) if w_ok else None,
            "temp_min_c": _opt_float(day0.get("temp_min_c")) if w_ok else None,
            "temp_max_c": _opt_float(day0.get("temp_max_c")) if w_ok else None,
            "lunar": str(lunar_data.get("lunar_month_day") or "") if l_ok else "",
            "solar_term": str(lunar_data.get("current_solar_term") or "") if l_ok else "",
            "weekday": str(lunar_data.get("weekday") or "") if l_ok else "",
        }
        await self.send_ui(payload)
        logger.info(
            f"[voice_session] 推送仪表盘 device={self.device_id} city={payload['city'] or '-'} "
            f"code={payload['weather_code']} lunar={payload['lunar'] or '-'}"
        )
        return payload

    async def _push_initial_dashboard(self) -> None:
        # 稍微让出调度时间，确保 hello 与 MCP initialize/tools/list 握手包先到达设备
        try:
            await asyncio.sleep(0.05)
            if self.closed:
                return
            await self.push_dashboard()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[voice_session] 初始化仪表盘推送异常: {exc}")

    async def _cancel_asr_stream(self) -> None:
        stream = self._asr_stream
        self._asr_stream = None
        if stream is not None:
            with contextlib.suppress(Exception):
                await stream.cancel()

    async def abort_active_turn(self, reason: str = "abort") -> None:
        await self._cancel_asr_stream()
        if self._active_abort is not None:
            self._active_abort.set()
        task = self._active_turn_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._active_turn_task = None
        self._active_abort = None
        self.pending_music_track = None
        self.is_speaking = False
        self.codec.reset_encoder_buffer()
        logger.info(f"[voice_session] 已中止当前播报/生成 device={self.device_id} reason={reason}")

    async def _play_wakeup_greeting(self) -> None:
        greeting = getattr(config, "VOICE_WAKEUP_GREETING", "我在呢！")
        abort_event = asyncio.Event()
        self._active_abort = abort_event
        self.is_speaking = True
        pacer = OpusFramePacer(
            send_bytes=self.send_bytes,
            send_json=self.send_json,
            session_id=self.session_id,
            abort_event=abort_event,
            pre_buffer_frames=self.pre_buffer_frames,
        )
        try:
            frames = await get_cached_wakeup_opus(self.tts, greeting)
            if abort_event.is_set() or not frames:
                return
            await self.send_json(
                {"type": "tts", "state": "start", "session_id": self.session_id}
            )
            pacer.start()
            await pacer.put_sentence_start(greeting)
            for pkt in frames:
                await pacer.put_opus_frame(pkt)
            await pacer.finish()
        except asyncio.CancelledError:
            await pacer.cancel()
            raise
        except Exception as exc:
            await pacer.cancel()
            logger.warning(f"[voice_session] 唤醒回复播放异常: {exc}")
        finally:
            self.is_speaking = False
            self._ignore_audio_until = time.monotonic() + 0.25
            if not self.closed:
                with contextlib.suppress(Exception):
                    await self.send_json(
                        {"type": "tts", "state": "stop", "session_id": self.session_id}
                    )

    async def _handle_utterance(
        self,
        pcm_16k: bytes,
        *,
        asr_stream: Optional[BailianParaformerStreamSession] = None,
    ) -> None:
        abort_event = asyncio.Event()
        self._active_abort = abort_event
        self.pending_music_track = None
        self.last_activity_at = time.monotonic()
        self.codec.reset_encoder_buffer()

        try:
            if asr_stream is not None:
                user_text = await asr_stream.finish(fallback_pcm=pcm_16k)
            else:
                user_text = await self.asr.transcribe(pcm_16k)
        except asyncio.CancelledError:
            if asr_stream is not None:
                with contextlib.suppress(Exception):
                    await asr_stream.cancel()
            raise
        if abort_event.is_set() or not user_text:
            return

        self.last_activity_at = time.monotonic()
        self._role_emotion_emitted = False
        should_close_after_turn = bool(
            getattr(config, "VOICE_GOODBYE_ENABLED", True) and is_goodbye_utterance(user_text)
        )
        # 1. 将识别出的用户文本推送到 ESP32 屏幕显示，并发送前置动态表情
        await self.send_json(
            {"type": "stt", "text": user_text, "session_id": self.session_id}
        )
        pre_emotion = (
            "sleepy"
            if should_close_after_turn
            else detect_emotion(user_text, "", role_name=self.active_role_name)
        )
        await self.send_emotion(pre_emotion, force=True)

        # 2. 准备流式播报：仅在首段字幕/音频到达时才发送 tts: start，避免联网搜索期间屏幕误显「说话中」
        self.is_speaking = True
        pacer = OpusFramePacer(
            send_bytes=self.send_bytes,
            send_json=self.send_json,
            session_id=self.session_id,
            abort_event=abort_event,
            pre_buffer_frames=self.pre_buffer_frames,
            auto_emit_tts_start=True,
        )
        pacer.start()

        cleaner = VoiceStreamTextCleaner(
            enabled=getattr(config, "OPENAI_COMPAT_STRIP_MARKDOWN", True)
        )
        voice_model = str(getattr(config, "VOICE_LLM_MODEL", "") or "").strip() or config.MODEL

        direct_music_query = (
            extract_music_request(user_text) if not should_close_after_turn else None
        )
        direct_music_track: Optional[MusicTrack] = None
        direct_music_resolved = False
        if direct_music_query:
            direct_music_resolved = True
            direct_music_track = await resolve_music_track(direct_music_query)
            if direct_music_track is not None:
                self.pending_music_track = direct_music_track
                logger.info(
                    f"[voice_session] 命中直接点歌直通: user_text={user_text!r} -> "
                    f"query={direct_music_query!r} -> track={direct_music_track.display_name}"
                )

        # 实时新闻/热搜直通播报：直接用官方/实时源标题生成纯口语播报，彻底杜绝大模型脱离数据胡编旧热搜，并省去一次 LLM 往返
        direct_news_cat = (
            detect_news_category(user_text)
            if (not direct_music_resolved and not should_close_after_turn)
            else None
        )
        direct_news_res: Optional[dict] = None
        if direct_news_cat:
            try:
                direct_news_res = await get_news(category=direct_news_cat, count=5)
            except Exception as exc:
                direct_news_res = {"success": False, "error": str(exc)}
            titles_log = [it.get("title") for it in (direct_news_res.get("items") or [])[:5]]
            logger.info(
                f"[voice_session] 命中实时新闻直通 category={direct_news_cat} "
                f"ok={direct_news_res.get('success')} titles={titles_log}"
            )

        # 确定性频道切换与番茄钟直通（避免大模型漏调 switch_screen_channel / start_pomodoro）
        direct_channel = (
            detect_channel_command(user_text, current_channel=self.current_channel)
            if (not direct_music_resolved and not direct_news_cat and not should_close_after_turn)
            else None
        )
        direct_pomodoro = (
            detect_pomodoro_command(user_text)
            if (
                not direct_music_resolved
                and not direct_news_cat
                and not direct_channel
                and not should_close_after_turn
            )
            else None
        )

        async def _agent_text_stream() -> AsyncIterator[str]:
            if direct_channel is not None:
                await self.set_screen_channel(direct_channel)
                label = SCREEN_CHANNEL_LABELS.get(direct_channel, direct_channel)
                logger.info(
                    f"[voice_session] 命中频道切换直通: user_text={user_text!r} -> channel={direct_channel}"
                )
                if not abort_event.is_set():
                    await self.send_emotion("winking", force=True)
                    yield f"好的，已切到{label}频道。"
                return

            if direct_pomodoro is not None:
                action, mins, label = direct_pomodoro
                if action == "start":
                    await self.start_pomodoro(minutes=mins, label=label)
                    logger.info(
                        f"[voice_session] 命中番茄钟开启直通: minutes={mins} label={label}"
                    )
                    if not abort_event.is_set():
                        await self.send_emotion("confident", force=True)
                        yield f"好的，已开启{mins}分钟{label}倒计时，到点提醒你。"
                else:
                    await self.stop_pomodoro()
                    logger.info("[voice_session] 命中番茄钟停止直通")
                    if not abort_event.is_set():
                        await self.send_emotion("relaxed", force=True)
                        yield "好的，已取消倒计时。"
                return

            if direct_news_cat is not None:
                items = [
                    str(it.get("title") or "").strip()
                    for it in ((direct_news_res or {}).get("items") or [])
                    if str(it.get("title") or "").strip()
                ]
                if (direct_news_res or {}).get("success") and items:
                    label_map = {
                        "微博": "微博热搜",
                        "知乎": "知乎热榜",
                        "科技": "科技热点",
                        "财经": "财经新闻",
                        "综合": "热点新闻",
                    }
                    label = label_map.get(direct_news_cat, f"{direct_news_cat}新闻")
                    spoken_titles = items[:5] if direct_news_cat in {"微博", "知乎"} else items[:3]
                    if len(spoken_titles) >= 2:
                        body = "，".join(
                            f"第{i + 1}条是{t}" for i, t in enumerate(spoken_titles)
                        )
                    else:
                        body = spoken_titles[0]
                    speech = f"刚刚查到的{label}：{body}。想细聊哪一条随时告诉我。"
                    em = "surprised" if direct_news_cat in {"微博", "知乎"} else "neutral"
                else:
                    speech = f"抱歉，刚刚没拉到最新的{direct_news_cat}消息，稍后再试一次吧。"
                    em = "sad"
                if not abort_event.is_set():
                    await self.send_emotion(em, force=True)
                    yield speech
                return

            if direct_music_resolved:
                if direct_music_track is not None:
                    note = "（试听版）" if direct_music_track.is_trial else ""
                    intro = f"好，为你播放{direct_music_track.display_name}{note}。"
                else:
                    intro = f"抱歉，没找到可播放的「{direct_music_query}」，换首歌试试吧。"
                if not abort_event.is_set():
                    await self.send_emotion(
                        "relaxed" if direct_music_track else "sad", force=True
                    )
                    yield intro
                return

            emitted_any = False
            emotion_finalized = False
            emotion_buf = ""

            async def _maybe_update_emotion(*, force_final: bool = False) -> None:
                nonlocal emotion_finalized
                if emotion_finalized or self._role_emotion_emitted or not emotion_buf:
                    return
                if not force_final and len(emotion_buf) < 12 and not any(
                    p in emotion_buf for p in ("。", "！", "？", "!", "?", "，", ",")
                ):
                    return
                emotion_finalized = True
                if should_close_after_turn:
                    return
                final_em = detect_emotion(
                    user_text, emotion_buf, role_name=self.active_role_name
                )
                if final_em != self._current_emotion:
                    await self.send_emotion(final_em, force=True)

            async for event in self._agent_turn_runner(
                user_id=self.user_id,
                session_id=self.agent_session_id,
                user_text=user_text,
                model=voice_model,
                extra_system=self.active_role_prompt,
                mcp_bridge=self.mcp_bridge,
                client_ip=self.client_ip,
                voice_session=self,
                is_disconnected=lambda: self._is_aborted(abort_event),
            ):
                if abort_event.is_set():
                    return
                etype = event.get("type")
                if etype == "content":
                    cleaned = cleaner.feed(str(event.get("chunk") or ""))
                    if cleaned:
                        emitted_any = True
                        if not emotion_finalized and len(emotion_buf) < 120:
                            emotion_buf += cleaned
                        await _maybe_update_emotion(force_final=False)
                        yield cleaned
                elif etype == "done":
                    if not emitted_any and event.get("response"):
                        fallback = cleaner.feed(str(event.get("response")))
                        if fallback:
                            emitted_any = True
                            emotion_buf += fallback
                            await _maybe_update_emotion(force_final=True)
                            yield fallback
                    else:
                        await _maybe_update_emotion(force_final=True)
                elif etype == "error":
                    logger.error(f"[voice_session] Agent 执行异常: {event.get('error')}")
                    if not self._role_emotion_emitted and self._current_emotion != "sad":
                        await self.send_emotion("sad", force=True)
                    yield "抱歉，刚刚出了点小问题，请再说一遍。"
                    return
            tail = cleaner.flush()
            if tail and not abort_event.is_set():
                if not emotion_finalized and len(emotion_buf) < 120:
                    emotion_buf += tail
                await _maybe_update_emotion(force_final=True)
                yield tail
            elif not abort_event.is_set():
                await _maybe_update_emotion(force_final=True)

        async def _on_pcm_chunk(pcm_chunk: bytes) -> None:
            for pkt in self.codec.encode_pcm_chunk(pcm_chunk, flush=False):
                await pacer.put_opus_frame(pkt)

        try:
            tts_kwargs: dict[str, Any] = {
                "on_pcm_chunk": _on_pcm_chunk,
                "on_sentence_start": pacer.put_sentence_start,
                "abort_event": abort_event,
            }
            if self.tts_voice_override:
                tts_kwargs["voice_override"] = self.tts_voice_override
            if self.tts_rate_override is not None:
                tts_kwargs["rate_override"] = self.tts_rate_override

            await self.tts.stream_synthesize(
                _agent_text_stream(),
                **tts_kwargs,
            )
            if not abort_event.is_set():
                for pkt in self.codec.encode_pcm_chunk(b"", flush=True):
                    await pacer.put_opus_frame(pkt)

                # 若本轮触发了音乐点播，播完报幕词后无缝推流音乐 PCM → Opus（支持随时按 BOOT/唤醒打断）
                track = self.pending_music_track
                self.pending_music_track = None
                if (
                    track is None
                    and not direct_music_resolved
                    and not abort_event.is_set()
                    and not should_close_after_turn
                ):
                    fallback_song = extract_music_request(user_text)
                    if fallback_song:
                        logger.warning(
                            f"[voice_session] 检测到明确点歌请求但模型未调用 play_music，触发兜底检索: "
                            f"user_text={user_text!r} -> song_name={fallback_song!r}"
                        )
                        track = await resolve_music_track(fallback_song)
                if track is not None and not abort_event.is_set():
                    await self._stream_music_into_pacer(track, pacer, abort_event)

                if not abort_event.is_set():
                    await pacer.finish()
                else:
                    await pacer.cancel()
            else:
                await pacer.cancel()
        except asyncio.CancelledError:
            await pacer.cancel()
            raise
        except Exception as exc:
            await pacer.cancel()
            logger.opt(exception=exc).error(f"[voice_session] 对话轮次异常: {exc}")
        finally:
            self.is_speaking = False
            self.last_activity_at = time.monotonic()
            if not self.closed and not abort_event.is_set() and pacer.tts_started:
                self._ignore_audio_until = time.monotonic() + 0.25
                with contextlib.suppress(Exception):
                    await self.send_json(
                        {"type": "tts", "state": "stop", "session_id": self.session_id}
                    )
            if should_close_after_turn and not self.closed and not abort_event.is_set():
                logger.info(
                    f"[voice_session] 检测到告别指令({user_text!r})，播报完成后主动结束会话回待机 device={self.device_id}"
                )
                await asyncio.sleep(0.35)
                if not self.closed:
                    with contextlib.suppress(Exception):
                        await self.ws.close(code=1000, reason="user_goodbye")

    async def _stream_music_into_pacer(
        self,
        track: MusicTrack,
        pacer: OpusFramePacer,
        abort_event: asyncio.Event,
    ) -> None:
        logger.info(
            f"[voice_session] 开始推流音乐 device={self.device_id} track={track.display_name} "
            f"provider={track.provider} trial={track.is_trial}"
        )
        self.codec.reset_encoder_buffer()
        await pacer.put_sentence_start(f"♪ {track.display_name}")
        gen = stream_music_pcm(
            track,
            sample_rate=self.out_sample_rate,
            abort_event=abort_event,
        )
        music_started = False
        try:
            async for pcm_chunk in gen:
                if abort_event.is_set():
                    break
                if not music_started:
                    music_started = True
                    await self.send_ui(
                        {
                            "cmd": "music_start",
                            "title": track.title,
                            "artist": track.artist,
                            "display": track.display_name,
                            "is_trial": bool(track.is_trial),
                        }
                    )
                self.last_activity_at = time.monotonic()
                for pkt in self.codec.encode_pcm_chunk(pcm_chunk, flush=False):
                    # 收紧音乐缓冲至 ~0.7s（12 帧），让 BOOT 或唤醒打断响应更利落
                    while pacer.queue_size >= 12 and not abort_event.is_set():
                        await asyncio.sleep(0.04)
                    if abort_event.is_set():
                        break
                    await pacer.put_opus_frame(pkt)
            if not abort_event.is_set():
                for pkt in self.codec.encode_pcm_chunk(b"", flush=True):
                    await pacer.put_opus_frame(pkt)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                f"[voice_session] 音乐推流异常 track={track.display_name}: {type(exc).__name__}: {exc}"
            )
        finally:
            with contextlib.suppress(Exception):
                await gen.aclose()
            if music_started and not self.closed:
                with contextlib.suppress(Exception):
                    await self.send_ui({"cmd": "music_stop"})

    async def _is_aborted(self, abort_event: asyncio.Event) -> bool:
        return self.closed or abort_event.is_set()

    def _launch_turn(self, coro) -> None:
        self._active_turn_task = asyncio.create_task(coro)

    async def _handle_text_message(self, raw_text: str) -> None:
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            logger.warning(f"[voice_session] 忽略非 JSON 消息: {raw_text[:120]}")
            return

        mtype = msg.get("type")
        self.last_activity_at = time.monotonic()

        if mtype == "hello":
            self.features = msg.get("features") or {}
            logger.info(
                f"[voice_session] 收到 hello device={self.device_id} features={self.features}"
            )
            await self.send_json(
                {
                    "type": "hello",
                    "version": 1,
                    "transport": "websocket",
                    "session_id": self.session_id,
                    "audio_params": {
                        "format": "opus",
                        "sample_rate": self.out_sample_rate,
                        "channels": 1,
                        "frame_duration": AUDIO_FRAME_DURATION_MS,
                    },
                }
            )
            if self.features.get("mcp"):
                asyncio.create_task(self.mcp_bridge.initialize_and_discover())
            if self._dashboard_task is not None and not self._dashboard_task.done():
                self._dashboard_task.cancel()
            self._dashboard_task = asyncio.create_task(self._push_initial_dashboard())

        elif mtype == "listen":
            state = msg.get("state")
            mode = msg.get("mode")
            if mode:
                self.listen_mode = str(mode)
            logger.info(
                f"[voice_session] 收到 listen device={self.device_id} state={state} mode={self.listen_mode} text={msg.get('text')!r}"
            )
            if state == "detect":
                await self.abort_active_turn("wake_word_detect")
                self.vad.reset()
                self._launch_turn(self._play_wakeup_greeting())
            elif state == "start":
                await self._cancel_asr_stream()
                self.is_listening = True
                self.vad.reset()
            elif state == "stop":
                self.is_listening = False
                if self.listen_mode == "manual":
                    captured = self.vad.flush_utterance()
                    asr_stream = self._asr_stream
                    self._asr_stream = None
                    if captured:
                        await self.abort_active_turn("new_manual_utterance")
                        self._launch_turn(self._handle_utterance(captured, asr_stream=asr_stream))
                    elif asr_stream is not None:
                        await asr_stream.cancel()

        elif mtype == "abort":
            reason = str(msg.get("reason") or "client_abort")
            await self.abort_active_turn(reason)
            self.vad.reset()

        elif mtype == "mcp":
            payload = msg.get("payload")
            if isinstance(payload, dict):
                self.mcp_bridge.handle_incoming(payload)

        else:
            logger.debug(f"[voice_session] 未处理消息类型: {mtype}")

    async def _handle_binary_audio(self, opus_packet: bytes) -> None:
        # 播报期间及刚停止播报 250ms 尾音窗口内（未开启硬件/服务端 AEC）忽略上行音频，防止回声误触发
        if self.is_speaking and not self.features.get("aec"):
            return
        if not self.features.get("aec") and time.monotonic() < self._ignore_audio_until:
            return
        if self._active_turn_task is not None and not self._active_turn_task.done():
            return

        pcm = self.codec.decode_frame(opus_packet)
        if not pcm:
            return

        step = self.vad.feed_pcm_step(pcm, manual_mode=(self.listen_mode == "manual"))
        if self._use_stream_asr:
            if step.speech_aborted:
                await self._cancel_asr_stream()
                return
            if step.speech_started and self._asr_stream is None:
                self._asr_stream = self.asr.start_stream()
            if step.stream_pcm and self._asr_stream is not None:
                self._asr_stream.feed_pcm(step.stream_pcm)

        if step.utterance_pcm:
            asr_stream = self._asr_stream
            self._asr_stream = None
            self.last_activity_at = time.monotonic()
            self._launch_turn(self._handle_utterance(step.utterance_pcm, asr_stream=asr_stream))

    async def _idle_watchdog(self) -> None:
        timeout_s = max(15, int(getattr(config, "VOICE_IDLE_TIMEOUT_SECONDS", 45)))
        while not self.closed:
            await asyncio.sleep(5)
            if self.is_speaking:
                self.last_activity_at = time.monotonic()
                continue
            if (time.monotonic() - self.last_activity_at) >= timeout_s:
                logger.info(
                    f"[voice_session] 空闲超时({timeout_s}s)，主动关闭连接 device={self.device_id}"
                )
                with contextlib.suppress(Exception):
                    await self.ws.close(code=1000, reason="idle_timeout")
                return

    async def run(self) -> None:
        logger.info(
            f"[voice_session] 设备接入 device={self.device_id} client={self.client_id} "
            f"ip={self.client_ip or 'unknown'} user={self.user_id} sr={self.out_sample_rate} "
            f"asr={getattr(self.asr, 'model', 'custom')}"
        )
        watchdog = asyncio.create_task(self._idle_watchdog())
        try:
            while True:
                event = await self.ws.receive()
                etype = event.get("type")
                if etype == "websocket.disconnect":
                    break
                if event.get("text") is not None:
                    await self._handle_text_message(event["text"])
                elif event.get("bytes") is not None:
                    await self._handle_binary_audio(event["bytes"])
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.warning(f"[voice_session] 连接异常 device={self.device_id}: {type(exc).__name__}: {exc}")
        finally:
            self.closed = True
            watchdog.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await watchdog
            if self._dashboard_task is not None and not self._dashboard_task.done():
                self._dashboard_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._dashboard_task
            self._dashboard_task = None
            await self.abort_active_turn("disconnect")
            self.mcp_bridge.cancel_all()
            logger.info(f"[voice_session] 设备断开并已释放资源 device={self.device_id}")
