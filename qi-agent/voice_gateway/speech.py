"""阿里云百炼语音服务：Paraformer 流式 ASR（SileroVAD 控尾）+ Qwen3-ASR-Flash 兜底 + CosyVoice 并行预建连流式 TTS。"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import re
import time
import uuid
from typing import AsyncIterator, Awaitable, Callable, List, Optional, Tuple

import httpx
import websockets

import config
from core.logging_config import get_logger
from voice_gateway.audio import OpusCodec, pcm_to_wav_bytes

logger = get_logger("voice_speech")

_MEANINGFUL_TEXT_RE = re.compile(r"[\w\u4e00-\u9fff]")
_NEWLINE_RE = re.compile(r"[\r\n]+")
_ELLIPSIS_RE = re.compile(r"…+|\.{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_CLAUSE_PUNCT = set("。！？；，：、.!?;:,")
_STRONG_PUNCT = set("。！？!?")
_CLOSING_PUNCT = set("”’」』）】》\"'")


class TTSTextChunker:
    """将大模型细碎流式 token 清洗并合并为安全短句，彻底避免 CosyVoice 因孤立换行/引号/省略号触发幻觉循环。"""

    def __init__(self, *, min_clause_chars: int = 4, max_buffer_chars: int = 18):
        self.min_clause_chars = max(1, min_clause_chars)
        self.max_buffer_chars = max(min_clause_chars + 2, max_buffer_chars)
        self._buf = ""

    @staticmethod
    def _normalize(chunk: str) -> str:
        text = _NEWLINE_RE.sub(" ", chunk)
        text = _ELLIPSIS_RE.sub("，", text)
        text = text.replace("‘", "").replace("’", "")
        text = _MULTI_SPACE_RE.sub(" ", text)
        return text

    @staticmethod
    def _meaningful_count(text: str) -> int:
        return len(_MEANINGFUL_TEXT_RE.findall(text))

    def _emit_if_valid(self, text: str) -> Optional[str]:
        cleaned = text.strip()
        if not cleaned or not _MEANINGFUL_TEXT_RE.search(cleaned):
            return None
        return cleaned

    def feed(self, chunk: str) -> List[str]:
        if not chunk:
            return []
        self._buf += self._normalize(chunk)
        emitted: List[str] = []

        while self._buf:
            # 清理开头无意义的孤立空白或前一句残留的右引号
            stripped_lead = self._buf.lstrip(" \t")
            while stripped_lead and stripped_lead[0] in _CLOSING_PUNCT:
                stripped_lead = stripped_lead[1:].lstrip(" \t")
            self._buf = stripped_lead
            if not self._buf:
                break

            cut = -1
            for idx, ch in enumerate(self._buf):
                if ch in _CLAUSE_PUNCT:
                    end = idx + 1
                    # 若标点恰好位于末尾，且可能是 `？”` / `。”` 组合，暂缓一个 token 等右引号附着
                    if ch in _STRONG_PUNCT and end == len(self._buf):
                        break
                    while end < len(self._buf) and self._buf[end] in _CLOSING_PUNCT:
                        end += 1
                    candidate = self._buf[:end]
                    if self._meaningful_count(candidate) >= self.min_clause_chars:
                        cut = end
                        break

            if cut != -1:
                piece = self._emit_if_valid(self._buf[:cut])
                self._buf = self._buf[cut:]
                if piece:
                    emitted.append(piece)
                continue

            if len(self._buf) >= self.max_buffer_chars and self._meaningful_count(self._buf) >= self.min_clause_chars:
                # 避免把尾部的强标点与下一个 token 的右引号硬拆开
                if self._buf[-1] in _STRONG_PUNCT and len(self._buf) > 1:
                    cut = len(self._buf) - 1
                else:
                    cut = len(self._buf)
                piece = self._emit_if_valid(self._buf[:cut])
                self._buf = self._buf[cut:]
                if piece:
                    emitted.append(piece)
                continue

            break

        return emitted

    def flush(self) -> Optional[str]:
        piece = self._emit_if_valid(self._buf)
        self._buf = ""
        return piece


class BailianQwen3ASR:
    """使用阿里云百炼 OpenAI 兼容接口调用 qwen3-asr-flash（零临时文件、自带噪声拒识，支持作为流式 ASR 兜底）。"""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        timeout_seconds: float = 20.0,
    ):
        self.api_key = (api_key or getattr(config, "DASHSCOPE_API_KEY", "")).strip()
        self.model = (model or getattr(config, "VOICE_ASR_FALLBACK_MODEL", "qwen3-asr-flash")).strip()
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.timeout_seconds = timeout_seconds

    async def transcribe(self, pcm_16k: bytes) -> str:
        if not pcm_16k:
            return ""
        if not self.api_key:
            logger.error("[voice_asr] DASHSCOPE_API_KEY 未配置，无法执行语音识别")
            return ""

        wav_bytes = pcm_to_wav_bytes(pcm_16k, sample_rate=16000, channels=1)
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": f"data:audio/wav;base64,{b64}"},
                        }
                    ],
                }
            ],
            "asr_options": {"enable_itn": True},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(self.url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = (
                ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            ).strip()
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.info(
                f"[voice_asr] model={self.model} audio_ms={len(pcm_16k) * 1000 // 32000} "
                f"elapsed_ms={elapsed_ms} text={text!r}"
            )
            if not _MEANINGFUL_TEXT_RE.search(text):
                return ""
            return text
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            logger.error(f"[voice_asr] 识别失败 elapsed_ms={elapsed_ms}: {type(exc).__name__}: {exc}")
            return ""


class BailianParaformerStreamSession:
    """单轮流式识别会话：开口即建连实时推 PCM，本地 SileroVAD 判停后立即发 finish-task 收尾。"""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        sample_rate: int,
        ws_url: str,
        fallback_asr: Optional[BailianQwen3ASR] = None,
        finish_timeout_seconds: float = 6.0,
    ):
        self.api_key = api_key
        self.model = model
        self.sample_rate = sample_rate
        self.ws_url = ws_url
        self._fallback_asr = fallback_asr
        self._finish_timeout_seconds = finish_timeout_seconds

        self._task_id = uuid.uuid4().hex
        self._queue: asyncio.Queue[Tuple[str, Optional[bytes]]] = asyncio.Queue()
        self._abort_event = asyncio.Event()
        self._result_ready = asyncio.Event()
        self._started_at = time.monotonic()
        self._conn_ms: Optional[int] = None
        self._audio_bytes = 0
        self._finished = False
        self._errored = False
        self._result_text = ""
        self._task: Optional[asyncio.Task] = None

        if self.api_key:
            self._task = asyncio.create_task(self._run())
        else:
            self._errored = True
            self._result_ready.set()
            logger.error("[voice_asr_stream] DASHSCOPE_API_KEY 未配置，无法启动流式识别")

    def _run_task_msg(self) -> dict:
        return {
            "header": {
                "action": "run-task",
                "task_id": self._task_id,
                "streaming": "duplex",
            },
            "payload": {
                "task_group": "audio",
                "task": "asr",
                "function": "recognition",
                "model": self.model,
                "parameters": {
                    "format": "pcm",
                    "sample_rate": self.sample_rate,
                    "punctuation_prediction_enabled": True,
                    "inverse_text_normalization_enabled": True,
                },
                "input": {},
            },
        }

    def feed_pcm(self, pcm: bytes) -> None:
        if not pcm or self._finished or self._abort_event.is_set() or self._task is None:
            return
        self._audio_bytes += len(pcm)
        self._queue.put_nowait(("pcm", pcm))

    async def _run(self) -> None:
        headers = {"Authorization": f"bearer {self.api_key}"}
        started_event = asyncio.Event()
        finals: List[str] = []
        partial = ""

        try:
            async with websockets.connect(
                self.ws_url,
                additional_headers=headers,
                open_timeout=6,
                ping_interval=20,
                ping_timeout=20,
                close_timeout=0.2,
            ) as ws:
                self._conn_ms = int((time.monotonic() - self._started_at) * 1000)
                await ws.send(json.dumps(self._run_task_msg(), ensure_ascii=False))

                async def _sender() -> None:
                    try:
                        await asyncio.wait_for(started_event.wait(), timeout=6.0)
                        while not self._abort_event.is_set():
                            kind, payload = await self._queue.get()
                            if self._abort_event.is_set() or kind == "cancel":
                                return
                            if kind == "pcm" and payload:
                                # 按百炼推荐的 ~100ms（3200B）切片发送，避免单帧过大
                                for offset in range(0, len(payload), 3200):
                                    await ws.send(payload[offset : offset + 3200])
                            elif kind == "finish":
                                await ws.send(
                                    json.dumps(
                                        {
                                            "header": {
                                                "action": "finish-task",
                                                "task_id": self._task_id,
                                                "streaming": "duplex",
                                            },
                                            "payload": {"input": {}},
                                        },
                                        ensure_ascii=False,
                                    )
                                )
                                return
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if not self._abort_event.is_set():
                            self._errored = True
                            logger.warning(
                                f"[voice_asr_stream] 发送音频流异常: {type(exc).__name__}: {exc}"
                            )

                sender_task = asyncio.create_task(_sender())
                try:
                    while not self._abort_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
                        except asyncio.TimeoutError:
                            if self._errored:
                                break
                            continue
                        except websockets.ConnectionClosed:
                            if not self._finished:
                                self._errored = True
                            break

                        if not isinstance(raw, str):
                            continue
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        header = data.get("header") or {}
                        event = header.get("event")
                        if event == "task-started":
                            started_event.set()
                        elif event == "result-generated":
                            sentence = (
                                ((data.get("payload") or {}).get("output") or {}).get("sentence")
                                or {}
                            )
                            txt = str(sentence.get("text") or "").strip()
                            if sentence.get("sentence_end"):
                                if txt:
                                    finals.append(txt)
                                partial = ""
                            else:
                                partial = txt
                        elif event == "task-finished":
                            self._result_text = ("".join(finals) + partial).strip()
                            self._result_ready.set()
                            return
                        elif event == "task-failed":
                            self._errored = True
                            logger.error(
                                f"[voice_asr_stream] 识别失败: "
                                f"{header.get('error_code')} - {header.get('error_message')}"
                            )
                            self._result_ready.set()
                            return
                finally:
                    if not sender_task.done():
                        sender_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await sender_task
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._abort_event.is_set():
                self._errored = True
                logger.warning(
                    f"[voice_asr_stream] 连接或识别异常: {type(exc).__name__}: {exc}"
                )
        finally:
            self._result_ready.set()

    async def finish(self, *, fallback_pcm: bytes = b"") -> str:
        if self._finished:
            return self._result_text
        self._finished = True
        t_fin = time.monotonic()

        if self._task is not None:
            self._queue.put_nowait(("finish", None))
            try:
                await asyncio.wait_for(
                    self._result_ready.wait(), timeout=self._finish_timeout_seconds
                )
            except asyncio.TimeoutError:
                self._errored = True
                self._task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._task
                logger.warning("[voice_asr_stream] 等待 finish-task 收尾超时")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._errored = True
                logger.warning(f"[voice_asr_stream] 收尾异常: {type(exc).__name__}: {exc}")

        finish_wait_ms = int((time.monotonic() - t_fin) * 1000)
        audio_ms = (self._audio_bytes or len(fallback_pcm)) * 1000 // max(1, self.sample_rate * 2)
        text = self._result_text.strip()
        logger.info(
            f"[voice_asr_stream] model={self.model} conn_ms={self._conn_ms} "
            f"finish_wait_ms={finish_wait_ms} audio_ms={audio_ms} "
            f"errored={self._errored} text={text!r}"
        )

        if self._errored and self._fallback_asr is not None and fallback_pcm and not self._abort_event.is_set():
            logger.warning("[voice_asr_stream] 流式识别异常，自动降级至 qwen3-asr-flash 兜底")
            return await self._fallback_asr.transcribe(fallback_pcm)

        if not _MEANINGFUL_TEXT_RE.search(text):
            return ""
        return text

    async def cancel(self) -> None:
        self._abort_event.set()
        self._finished = True
        self._queue.put_nowait(("cancel", None))
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task


class BailianParaformerStreamASR:
    """阿里云百炼 paraformer-realtime-v2 流式语音识别（配合本地 SileroVAD 主动发 finish-task）。"""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        sample_rate: int = 16000,
        ws_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/inference/",
        fallback_asr: Optional[BailianQwen3ASR] = None,
    ):
        self.api_key = (api_key or getattr(config, "DASHSCOPE_API_KEY", "")).strip()
        self.model = (
            model or getattr(config, "VOICE_ASR_MODEL", "paraformer-realtime-v2")
        ).strip()
        self.sample_rate = sample_rate
        self.ws_url = ws_url
        self.fallback_asr = fallback_asr or BailianQwen3ASR(api_key=self.api_key)

    def start_stream(self) -> BailianParaformerStreamSession:
        return BailianParaformerStreamSession(
            api_key=self.api_key,
            model=self.model,
            sample_rate=self.sample_rate,
            ws_url=self.ws_url,
            fallback_asr=self.fallback_asr,
        )

    async def transcribe(self, pcm_16k: bytes) -> str:
        """非流式兜底入口（用于未提前开启流式会话的场景）。"""
        return await self.fallback_asr.transcribe(pcm_16k)


class BailianCosyVoiceTTS:
    """阿里云百炼 CosyVoice 双向流式 WebSocket 语音合成（并行预建连 + 原生支持免费复刻音色）。"""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        voice: Optional[str] = None,
        sample_rate: Optional[int] = None,
        volume: Optional[int] = None,
        rate: Optional[float] = None,
        ws_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/inference/",
    ):
        self.api_key = (api_key or getattr(config, "DASHSCOPE_API_KEY", "")).strip()
        self.model = (model or getattr(config, "VOICE_TTS_MODEL", "cosyvoice-v2")).strip()
        self.voice = (voice or getattr(config, "VOICE_TTS_VOICE", "longxiaochun_v2")).strip()
        self.sample_rate = int(sample_rate or getattr(config, "VOICE_TTS_SAMPLE_RATE", 16000))
        self.volume = int(volume if volume is not None else getattr(config, "VOICE_TTS_VOLUME", 50))
        self.rate = float(rate if rate is not None else getattr(config, "VOICE_TTS_RATE", 1.0))
        self.ws_url = ws_url

    def _run_task_msg(
        self,
        task_id: str,
        voice_override: Optional[str] = None,
        rate_override: Optional[float] = None,
    ) -> dict:
        eff_rate = float(rate_override) if rate_override is not None else self.rate
        return {
            "header": {
                "action": "run-task",
                "task_id": task_id,
                "streaming": "duplex",
            },
            "payload": {
                "task_group": "audio",
                "task": "tts",
                "function": "SpeechSynthesizer",
                "model": self.model,
                "parameters": {
                    "text_type": "PlainText",
                    "voice": (voice_override or self.voice),
                    "format": "pcm",
                    "sample_rate": self.sample_rate,
                    "volume": self.volume,
                    "rate": eff_rate,
                    "pitch": 1.0,
                    "enable_ssml": False,
                },
                "input": {},
            },
        }

    async def stream_synthesize(
        self,
        text_stream: AsyncIterator[str],
        *,
        on_pcm_chunk: Callable[[bytes], Awaitable[None]],
        on_sentence_start: Optional[Callable[[str], Awaitable[None]]] = None,
        abort_event: asyncio.Event,
        voice_override: Optional[str] = None,
        rate_override: Optional[float] = None,
    ) -> int:
        """并行预建连 + 双向流式合成：立即启动文本流生产（触发 LLM）并与 CosyVoice WSS 握手并行。"""
        if not self.api_key:
            logger.error("[voice_tts] DASHSCOPE_API_KEY 未配置，无法执行语音合成")
            return 0

        headers = {"Authorization": f"bearer {self.api_key}"}
        total_pcm_bytes = 0
        t0 = time.monotonic()
        ws_ms: Optional[int] = None
        first_text_ms: Optional[int] = None
        first_audio_ms: Optional[int] = None

        text_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        producer_done = False

        async def _produce_text() -> None:
            nonlocal producer_done, first_text_ms
            chunker = TTSTextChunker()
            try:
                async for raw_chunk in text_stream:
                    if abort_event.is_set():
                        return
                    if not raw_chunk:
                        continue
                    for piece in chunker.feed(raw_chunk):
                        if first_text_ms is None:
                            first_text_ms = int((time.monotonic() - t0) * 1000)
                        await text_queue.put(piece)
                if not abort_event.is_set():
                    tail = chunker.flush()
                    if tail:
                        if first_text_ms is None:
                            first_text_ms = int((time.monotonic() - t0) * 1000)
                        await text_queue.put(tail)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not abort_event.is_set():
                    logger.warning(f"[voice_tts] 文本流生产异常: {type(exc).__name__}: {exc}")
            finally:
                producer_done = True
                await text_queue.put(None)

        # 关键提速：在建立 CosyVoice WSS 连接之前立即启动文本流生产者，让 LLM 请求与 WSS 握手完全并行
        producer_task = asyncio.create_task(_produce_text())
        buffered_first_chunk: Optional[str] = None

        try:
            for attempt in range(2):
                if abort_event.is_set():
                    break

                if attempt > 0:
                    # 仅在首次预建连因长工具调用空闲断开时触发：先等首段文本到达后再重连，避免二次空闲断开
                    if buffered_first_chunk is None:
                        while not abort_event.is_set():
                            try:
                                item = await asyncio.wait_for(text_queue.get(), timeout=0.5)
                            except asyncio.TimeoutError:
                                continue
                            if item is None:
                                return total_pcm_bytes
                            buffered_first_chunk = item
                            break
                    if abort_event.is_set():
                        break

                task_id = uuid.uuid4().hex
                started_event = asyncio.Event()
                sent_any_text = False
                need_retry_after_idle = False

                try:
                    t_ws = time.monotonic()
                    async with websockets.connect(
                        self.ws_url,
                        additional_headers=headers,
                        open_timeout=10,
                        ping_interval=10,
                        ping_timeout=15,
                        close_timeout=0.2,
                    ) as ws:
                        if ws_ms is None:
                            ws_ms = int((time.monotonic() - t_ws) * 1000)
                        await ws.send(
                            json.dumps(
                                self._run_task_msg(task_id, voice_override, rate_override),
                                ensure_ascii=False,
                            )
                        )

                        async def _sender() -> None:
                            nonlocal sent_any_text, buffered_first_chunk
                            try:
                                await asyncio.wait_for(started_event.wait(), timeout=10.0)
                                if buffered_first_chunk is not None and not abort_event.is_set():
                                    chunk_to_send = buffered_first_chunk
                                    buffered_first_chunk = None
                                    sent_any_text = True
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "header": {
                                                    "action": "continue-task",
                                                    "task_id": task_id,
                                                    "streaming": "duplex",
                                                },
                                                "payload": {"input": {"text": chunk_to_send}},
                                            },
                                            ensure_ascii=False,
                                        )
                                    )

                                while not abort_event.is_set():
                                    try:
                                        chunk = await asyncio.wait_for(text_queue.get(), timeout=0.5)
                                    except asyncio.TimeoutError:
                                        continue
                                    if chunk is None:
                                        break
                                    if abort_event.is_set():
                                        return
                                    sent_any_text = True
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "header": {
                                                    "action": "continue-task",
                                                    "task_id": task_id,
                                                    "streaming": "duplex",
                                                },
                                                "payload": {"input": {"text": chunk}},
                                            },
                                            ensure_ascii=False,
                                        )
                                    )

                                if not abort_event.is_set() and sent_any_text:
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "header": {
                                                    "action": "finish-task",
                                                    "task_id": task_id,
                                                    "streaming": "duplex",
                                                },
                                                "payload": {"input": {}},
                                            },
                                            ensure_ascii=False,
                                        )
                                    )
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                if not abort_event.is_set():
                                    logger.warning(
                                        f"[voice_tts] 发送文本流异常: {type(exc).__name__}: {exc}"
                                    )

                        sender_task = asyncio.create_task(_sender())
                        try:
                            while not abort_event.is_set():
                                try:
                                    msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                                except asyncio.TimeoutError:
                                    if sender_task.done() and not sent_any_text and producer_done:
                                        break
                                    continue
                                except websockets.ConnectionClosed:
                                    if not sent_any_text and not producer_done and attempt == 0:
                                        need_retry_after_idle = True
                                    break

                                if abort_event.is_set():
                                    break

                                if isinstance(msg, (bytes, bytearray)):
                                    if first_audio_ms is None:
                                        first_audio_ms = int((time.monotonic() - t0) * 1000)
                                    total_pcm_bytes += len(msg)
                                    await on_pcm_chunk(bytes(msg))
                                elif isinstance(msg, str):
                                    try:
                                        data = json.loads(msg)
                                    except json.JSONDecodeError:
                                        continue
                                    header = data.get("header") or {}
                                    event = header.get("event")
                                    if event == "task-started":
                                        started_event.set()
                                    elif event == "result-generated":
                                        output = (data.get("payload") or {}).get("output") or {}
                                        if (
                                            output.get("type") == "sentence-begin"
                                            and on_sentence_start is not None
                                        ):
                                            sentence_text = str(output.get("original_text") or "").strip()
                                            if sentence_text:
                                                await on_sentence_start(sentence_text)
                                    elif event == "task-finished":
                                        break
                                    elif event == "task-failed":
                                        if not sent_any_text and not producer_done and attempt == 0:
                                            need_retry_after_idle = True
                                        else:
                                            logger.error(
                                                f"[voice_tts] 合成失败: {header.get('error_code')} - "
                                                f"{header.get('error_message')}"
                                            )
                                        break
                        finally:
                            if not sender_task.done():
                                sender_task.cancel()
                                with contextlib.suppress(asyncio.CancelledError, Exception):
                                    await sender_task
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if not abort_event.is_set():
                        logger.warning(f"[voice_tts] 连接异常: {type(exc).__name__}: {exc}")

                if need_retry_after_idle and not abort_event.is_set():
                    logger.info("[voice_tts] 预建连在等待工具/首字期间空闲关闭，待首字到达后自动重连")
                    continue
                break
        finally:
            if not producer_task.done():
                producer_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await producer_task

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info(
            f"[voice_tts] model={self.model} voice={voice_override or self.voice} "
            f"rate={rate_override if rate_override is not None else self.rate} "
            f"sr={self.sample_rate} ws_ms={ws_ms} first_text_ms={first_text_ms} "
            f"first_audio_ms={first_audio_ms} elapsed_ms={elapsed_ms} "
            f"pcm_bytes={total_pcm_bytes} aborted={abort_event.is_set()}"
        )
        return total_pcm_bytes

    async def synthesize_to_opus_frames(
        self,
        text: str,
        *,
        voice_override: Optional[str] = None,
    ) -> List[bytes]:
        """一次性将短句合成为 60ms Opus 帧列表（用于缓存唤醒词回复，实现 0ms 响应）。"""
        codec = OpusCodec(in_sample_rate=16000, out_sample_rate=self.sample_rate)
        frames: List[bytes] = []
        abort_event = asyncio.Event()

        async def _one_chunk() -> AsyncIterator[str]:
            yield text

        async def _on_pcm(chunk: bytes) -> None:
            frames.extend(codec.encode_pcm_chunk(chunk, flush=False))

        await self.stream_synthesize(
            _one_chunk(),
            on_pcm_chunk=_on_pcm,
            abort_event=abort_event,
            voice_override=voice_override,
        )
        frames.extend(codec.encode_pcm_chunk(b"", flush=True))
        return frames


_cached_wakeup_frames: Optional[List[bytes]] = None
_cached_wakeup_lock: Optional[asyncio.Lock] = None


async def get_cached_wakeup_opus(tts: BailianCosyVoiceTTS, greeting: str = "我在呢！") -> List[bytes]:
    """首次唤醒时合成并缓存在内存中，后续唤醒零延迟直发。"""
    global _cached_wakeup_frames, _cached_wakeup_lock
    if _cached_wakeup_frames is not None:
        return _cached_wakeup_frames
    if _cached_wakeup_lock is None:
        _cached_wakeup_lock = asyncio.Lock()
    async with _cached_wakeup_lock:
        if _cached_wakeup_frames is None:
            frames = await tts.synthesize_to_opus_frames(greeting)
            if frames:
                _cached_wakeup_frames = frames
            return frames
        return _cached_wakeup_frames
