"""Opus 编解码、内存 WAV 打包与 60ms 音频帧流控器。"""
from __future__ import annotations

import asyncio
import io
import time
import wave
from typing import Awaitable, Callable, List, Optional, Tuple

from core.logging_config import get_logger

logger = get_logger("voice_audio")

AUDIO_FRAME_DURATION_MS = 60
PRE_BUFFER_FRAMES = 3  # 180ms 预缓冲，兼顾首声低延迟与抗 Wi-Fi / 云端流式抖动


def pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """将 16-bit PCM 裸流封装为内存 WAV 字节（零临时文件）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


class OpusCodec:
    """单连接 Opus 解码器（16kHz 上行）与编码器（16kHz/24kHz 下行，60ms/帧）。"""

    def __init__(
        self,
        *,
        in_sample_rate: int = 16000,
        out_sample_rate: int = 16000,
        frame_duration_ms: int = AUDIO_FRAME_DURATION_MS,
    ):
        import opuslib_next

        self.in_sample_rate = in_sample_rate
        self.out_sample_rate = out_sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.in_frame_samples = in_sample_rate * frame_duration_ms // 1000
        self.out_frame_samples = out_sample_rate * frame_duration_ms // 1000
        self.out_frame_bytes = self.out_frame_samples * 2  # 16-bit mono

        self._decoder = opuslib_next.Decoder(in_sample_rate, 1)
        self._encoder = opuslib_next.Encoder(
            out_sample_rate, 1, opuslib_next.APPLICATION_AUDIO
        )
        self._pcm_buf = bytearray()

    def decode_frame(self, opus_packet: bytes) -> bytes:
        if not opus_packet:
            return b""
        try:
            return bytes(self._decoder.decode(opus_packet, self.in_frame_samples))
        except Exception as exc:
            logger.debug(f"[voice_audio] decode_frame skipped invalid opus packet: {exc}")
            return b""

    def encode_pcm_chunk(self, pcm_chunk: bytes, *, flush: bool = False) -> List[bytes]:
        if pcm_chunk:
            self._pcm_buf.extend(pcm_chunk)
        packets: List[bytes] = []
        while len(self._pcm_buf) >= self.out_frame_bytes:
            frame = bytes(self._pcm_buf[: self.out_frame_bytes])
            del self._pcm_buf[: self.out_frame_bytes]
            packets.append(bytes(self._encoder.encode(frame, self.out_frame_samples)))
        if flush and self._pcm_buf:
            pad_len = self.out_frame_bytes - len(self._pcm_buf)
            frame = bytes(self._pcm_buf) + (b"\x00" * pad_len)
            self._pcm_buf.clear()
            packets.append(bytes(self._encoder.encode(frame, self.out_frame_samples)))
        return packets

    def reset_encoder_buffer(self) -> None:
        self._pcm_buf.clear()


class OpusFramePacer:
    """按严格 60ms 节拍向 ESP32 推送 Opus 音频帧与字幕事件，防流式停顿后突发爆包。"""

    def __init__(
        self,
        *,
        send_bytes: Callable[[bytes], Awaitable[None]],
        send_json: Callable[[dict], Awaitable[None]],
        session_id: str,
        abort_event: asyncio.Event,
        frame_duration_ms: int = AUDIO_FRAME_DURATION_MS,
        pre_buffer_frames: int = PRE_BUFFER_FRAMES,
        auto_emit_tts_start: bool = False,
    ):
        self._send_bytes = send_bytes
        self._send_json = send_json
        self._session_id = session_id
        self._abort_event = abort_event
        self._interval_s = frame_duration_ms / 1000.0
        self._pre_buffer = max(0, pre_buffer_frames)
        self._auto_emit_tts_start = auto_emit_tts_start
        self._tts_started = False
        self._queue: asyncio.Queue[Tuple[str, Optional[object]]] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None
        self.frames_sent = 0

    @property
    def tts_started(self) -> bool:
        return self._tts_started

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def put_sentence_start(self, text: str) -> None:
        if text and not self._abort_event.is_set():
            await self._queue.put(("sentence_start", text))

    async def put_opus_frame(self, packet: bytes) -> None:
        if packet and not self._abort_event.is_set():
            await self._queue.put(("audio", packet))

    async def finish(self) -> None:
        await self._queue.put(("end", None))
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            finally:
                self._task = None

    async def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _sleep_interruptible(self, seconds: float) -> bool:
        """休眠指定时长；若期间被 abort 打断则返回 False。"""
        if seconds <= 0:
            return not self._abort_event.is_set()
        try:
            await asyncio.wait_for(self._abort_event.wait(), timeout=seconds)
            return False
        except asyncio.TimeoutError:
            return not self._abort_event.is_set()

    async def _ensure_tts_started(self) -> None:
        if self._auto_emit_tts_start and not self._tts_started:
            self._tts_started = True
            await self._send_json(
                {"type": "tts", "state": "start", "session_id": self._session_id}
            )

    async def _run(self) -> None:
        anchor_time: Optional[float] = None
        paced_index = 0
        last_sent_time: Optional[float] = None
        min_gap_s = self._interval_s * 0.5  # 防连续突发超过 ESP32 解码队列吞吐

        while not self._abort_event.is_set():
            try:
                kind, payload = await asyncio.wait_for(self._queue.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue

            if self._abort_event.is_set():
                return

            if kind == "sentence_start":
                await self._ensure_tts_started()
                await self._send_json(
                    {
                        "type": "tts",
                        "state": "sentence_start",
                        "text": str(payload or ""),
                        "session_id": self._session_id,
                    }
                )
            elif kind == "audio":
                packet = payload
                assert isinstance(packet, (bytes, bytearray))
                await self._ensure_tts_started()
                now = time.monotonic()

                if self.frames_sent < self._pre_buffer:
                    # 预缓冲阶段以 15ms 间隔平滑灌入 ESP32 解码队列，避免瞬时 TCP 粘包拥堵
                    if last_sent_time is not None:
                        pre_wait = 0.015 - (now - last_sent_time)
                        if pre_wait > 0 and not await self._sleep_interruptible(pre_wait):
                            return
                    if self._abort_event.is_set():
                        return
                    await self._send_bytes(bytes(packet))
                    last_sent_time = time.monotonic()
                    self.frames_sent += 1
                    if self.frames_sent == self._pre_buffer:
                        anchor_time = last_sent_time
                        paced_index = 0
                else:
                    if anchor_time is None:
                        anchor_time = now
                        paced_index = 0
                    paced_index += 1
                    target = anchor_time + paced_index * self._interval_s
                    delay = target - now

                    if delay < -self._interval_s:
                        # 上游流式暂停导致时钟落后：重锚节拍时钟，绝不 0ms 连续爆包压垮 ESP32 缓冲
                        if last_sent_time is not None:
                            gap_wait = min_gap_s - (now - last_sent_time)
                            if gap_wait > 0 and not await self._sleep_interruptible(gap_wait):
                                return
                        if self._abort_event.is_set():
                            return
                        await self._send_bytes(bytes(packet))
                        last_sent_time = time.monotonic()
                        anchor_time = last_sent_time
                        paced_index = 0
                        self.frames_sent += 1
                    else:
                        if delay > 0 and not await self._sleep_interruptible(delay):
                            return
                        if self._abort_event.is_set():
                            return
                        await self._send_bytes(bytes(packet))
                        last_sent_time = time.monotonic()
                        self.frames_sent += 1
            elif kind == "end":
                if self.frames_sent > 0:
                    # 等待 ESP32 播放完预缓冲与末尾残帧，再发送 tts: stop
                    tail_wait = (min(self.frames_sent, self._pre_buffer) + 2) * self._interval_s
                    await self._sleep_interruptible(tail_wait)
                return
