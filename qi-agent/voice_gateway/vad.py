"""SileroVAD（ONNXRuntime CPU 推理）双阈值静音检测。"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from core.logging_config import get_logger

logger = get_logger("voice_vad")

_VAD_CHUNK_SAMPLES = 512
_VAD_CHUNK_BYTES = _VAD_CHUNK_SAMPLES * 2  # 16kHz 16-bit mono = 32ms
_PRE_SPEECH_MAX_BYTES = 1920 * 12  # 保留约 720ms 预录音，避免吞首字
_MAX_UTTERANCE_BYTES = 16000 * 2 * 25  # 单轮最长 25 秒兜底


class SileroVADModel:
    """进程级共享的 SileroVAD ONNX 模型实例（仅占 ~15MB 内存）。"""

    def __init__(self, model_path: str | Path):
        import onnxruntime

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"SileroVAD 模型文件不存在: {path}")

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.model_path = path
        logger.info(f"[voice_vad] SileroVAD ONNX 已加载: {path}")

    def infer(
        self,
        chunk_int16: np.ndarray,
        state: np.ndarray,
        context: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        audio_float32 = chunk_int16.astype(np.float32) / 32768.0
        audio_input = np.concatenate(
            [context, audio_float32.reshape(1, -1)], axis=1
        ).astype(np.float32)
        out, next_state = self.session.run(
            None,
            {
                "input": audio_input,
                "state": state,
                "sr": np.array(16000, dtype=np.int64),
            },
        )
        next_context = audio_input[:, -64:]
        return float(out.item()), next_state, next_context


_shared_vad_model: Optional[SileroVADModel] = None


def get_shared_vad_model(model_path: str | Path) -> SileroVADModel:
    global _shared_vad_model
    if _shared_vad_model is None:
        _shared_vad_model = SileroVADModel(model_path)
    return _shared_vad_model


@dataclass
class VADStep:
    """单帧音频喂入 VAD 后的流式事件结果。"""

    speech_started: bool = False
    stream_pcm: bytes = b""
    utterance_pcm: Optional[bytes] = None
    speech_aborted: bool = False


class VADSessionState:
    """单个 ESP32 连接的 VAD 与语音缓冲状态机。"""

    def __init__(
        self,
        model: SileroVADModel,
        *,
        threshold: float = 0.55,
        threshold_low: float = 0.35,
        min_silence_ms: int = 400,
        min_speech_bytes: int = 1920 * 8,
    ):
        self._model = model
        self.threshold = threshold
        self.threshold_low = threshold_low
        self.min_silence_ms = min_silence_ms
        self.min_speech_bytes = min_speech_bytes
        self.frame_window_threshold = 3
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._vad_buf = bytearray()
        self._pcm_capture = bytearray()
        self._voice_window: deque[bool] = deque(maxlen=5)
        self._last_is_voice = False
        self.have_voice = False
        self.last_voice_ms = 0.0
        self.voice_stop = False

    def feed_pcm_step(self, pcm_frame: bytes, *, manual_mode: bool = False) -> VADStep:
        """喂入一帧 16kHz PCM，返回流式 ASR 所需的起止与增量音频事件。"""
        if not pcm_frame:
            return VADStep()

        was_manual_active = manual_mode and len(self._pcm_capture) > 0
        was_voice = self.have_voice
        self._pcm_capture.extend(pcm_frame)

        if manual_mode:
            if len(self._pcm_capture) > _MAX_UTTERANCE_BYTES:
                del self._pcm_capture[: len(self._pcm_capture) - _MAX_UTTERANCE_BYTES]
            return VADStep(
                speech_started=not was_manual_active,
                stream_pcm=pcm_frame,
            )

        self._vad_buf.extend(pcm_frame)
        now_ms = time.monotonic() * 1000.0
        current_have_voice = False

        while len(self._vad_buf) >= _VAD_CHUNK_BYTES:
            chunk = bytes(self._vad_buf[:_VAD_CHUNK_BYTES])
            del self._vad_buf[:_VAD_CHUNK_BYTES]

            arr = np.frombuffer(chunk, dtype=np.int16)
            prob, self._state, self._context = self._model.infer(
                arr, self._state, self._context
            )
            if prob >= self.threshold:
                is_voice = True
            elif prob <= self.threshold_low:
                is_voice = False
            else:
                is_voice = self._last_is_voice
            self._last_is_voice = is_voice

            self._voice_window.append(is_voice)
            current_have_voice = (
                self._voice_window.count(True) >= self.frame_window_threshold
            )

            if self.have_voice and not current_have_voice:
                if (now_ms - self.last_voice_ms) >= self.min_silence_ms:
                    self.voice_stop = True
            if current_have_voice:
                self.have_voice = True
                self.last_voice_ms = now_ms

        # 未开口前只保留最近 ~720ms 预缓冲
        if not self.have_voice:
            if len(self._pcm_capture) > _PRE_SPEECH_MAX_BYTES:
                del self._pcm_capture[: len(self._pcm_capture) - _PRE_SPEECH_MAX_BYTES]
            return VADStep()

        # 单轮结束或超长保护：截断提交
        if self.voice_stop or len(self._pcm_capture) >= _MAX_UTTERANCE_BYTES:
            captured = self.flush_utterance()
            if captured is None:
                return VADStep(speech_aborted=True)
            return VADStep(
                speech_started=not was_voice,
                stream_pcm=captured if not was_voice else pcm_frame,
                utterance_pcm=captured,
            )

        if not was_voice:
            # 刚检测到开口：将预缓冲 + 当前帧一次性推送给流式 ASR，避免吞首字
            return VADStep(speech_started=True, stream_pcm=bytes(self._pcm_capture))

        return VADStep(stream_pcm=pcm_frame)

    def feed_pcm(self, pcm_frame: bytes, *, manual_mode: bool = False) -> Optional[bytes]:
        """喂入一帧 16kHz PCM；若检测到一句话结束则返回完整 PCM 录音并重置缓冲，否则返回 None。"""
        return self.feed_pcm_step(pcm_frame, manual_mode=manual_mode).utterance_pcm

    def flush_utterance(self) -> Optional[bytes]:
        """提取已捕获的语音 PCM（不足最短有效时长时丢弃）并重置状态。"""
        captured = bytes(self._pcm_capture)
        self.reset()
        if len(captured) < self.min_speech_bytes:
            return None
        return captured
