"""语音音乐检索与流式转码播放（网易云 API 容器 + 本地音乐目录兜底 + ffmpeg → 16kHz PCM）。"""
from __future__ import annotations

import asyncio
import contextlib
import difflib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, List, Optional

import httpx

import config
from core.logging_config import get_logger

logger = get_logger("voice_music")

_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac"}


@dataclass
class MusicTrack:
    title: str
    artist: str
    source: str  # HTTP URL 或本地文件绝对路径
    is_local: bool = False
    is_trial: bool = False
    provider: str = "netease"

    @property
    def display_name(self) -> str:
        return f"{self.artist}的《{self.title}》" if self.artist else f"《{self.title}》"


def _list_local_tracks(music_dir: Optional[str] = None) -> List[Path]:
    root = Path(music_dir or getattr(config, "VOICE_MUSIC_DIR", "") or "")
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _AUDIO_EXTS
    )


def _match_local_track(song_name: str, music_dir: Optional[str] = None) -> Optional[MusicTrack]:
    files = _list_local_tracks(music_dir)
    if not files:
        return None
    query = str(song_name or "").strip()
    if not query or query.lower() in {"random", "随便", "随机", "任意"}:
        picked = random.choice(files)
        return MusicTrack(
            title=picked.stem,
            artist="",
            source=str(picked),
            is_local=True,
            provider="local",
        )

    lower_q = query.lower()
    # 1. 子串直接命中
    for p in files:
        if lower_q in p.stem.lower():
            return MusicTrack(
                title=p.stem,
                artist="",
                source=str(p),
                is_local=True,
                provider="local",
            )
    # 2. 模糊匹配（较高阈值，避免把想听网易云的歌误匹配到不相干的本地文件）
    stems = [p.stem for p in files]
    best = difflib.get_close_matches(query, stems, n=1, cutoff=0.6)
    if best:
        for p in files:
            if p.stem == best[0]:
                return MusicTrack(
                    title=p.stem,
                    artist="",
                    source=str(p),
                    is_local=True,
                    provider="local",
                )
    return None


async def _search_netease_track(
    song_name: str,
    *,
    api_url: Optional[str] = None,
    cookie: Optional[str] = None,
    timeout_s: float = 6.0,
) -> Optional[MusicTrack]:
    base = (api_url if api_url is not None else getattr(config, "NETEASE_MUSIC_API_URL", "")).strip().rstrip("/")
    if not base:
        return None

    ncm_cookie = (cookie if cookie is not None else getattr(config, "NETEASE_MUSIC_COOKIE", "")).strip()
    common_params = {"cookie": ncm_cookie} if ncm_cookie else {}

    query = str(song_name or "").strip()
    is_random = (not query) or query.lower() in {"random", "随便", "随机", "来首歌", "放首歌", "任意"}

    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        candidates: List[dict] = []
        if is_random:
            resp = await client.get(f"{base}/personalized/newsong", params={"limit": 12, **common_params})
            resp.raise_for_status()
            body = resp.json()
            raw_list = body.get("result") or []
            random.shuffle(raw_list)
            for item in raw_list[:8]:
                song = item.get("song") or {}
                sid = item.get("id") or song.get("id")
                if not sid:
                    continue
                artists = song.get("artists") or []
                artist = " / ".join(str(a.get("name") or "") for a in artists[:2] if a.get("name"))
                candidates.append({"id": sid, "title": str(item.get("name") or ""), "artist": artist})
        else:
            resp = await client.get(
                f"{base}/cloudsearch",
                params={"keywords": query, "type": 1, "limit": 8, **common_params},
            )
            resp.raise_for_status()
            body = resp.json()
            songs = (body.get("result") or {}).get("songs") or []
            for s in songs[:8]:
                sid = s.get("id")
                if not sid:
                    continue
                artists = s.get("ar") or s.get("artists") or []
                artist = " / ".join(str(a.get("name") or "") for a in artists[:2] if a.get("name"))
                candidates.append({"id": sid, "title": str(s.get("name") or ""), "artist": artist})

        if not candidates:
            return None

        ids_csv = ",".join(str(c["id"]) for c in candidates)
        url_resp = await client.get(
            f"{base}/song/url/v1",
            params={"id": ids_csv, "level": "standard", **common_params},
        )
        url_resp.raise_for_status()
        url_items = url_resp.json().get("data") or []
        by_id = {int(item["id"]): item for item in url_items if item.get("id") and item.get("url")}

        # 优先选择可完整播放（非 VIP 30 秒试听）的歌曲；若全部为试听则回退到首个可播试听版
        trial_fallback: Optional[MusicTrack] = None
        for cand in candidates:
            info = by_id.get(int(cand["id"]))
            if not info:
                continue
            play_url = str(info.get("url") or "").strip()
            if not play_url:
                continue
            is_trial = bool(info.get("freeTrialInfo"))
            track = MusicTrack(
                title=cand["title"] or query,
                artist=cand["artist"],
                source=play_url,
                is_local=False,
                is_trial=is_trial,
                provider="netease",
            )
            if not is_trial:
                return track
            if trial_fallback is None:
                trial_fallback = track

        return trial_fallback


async def resolve_music_track(song_name: str) -> Optional[MusicTrack]:
    """解析待播放音轨：优先精确本地命中 → 网易云在线点歌 → 本地随机兜底。"""
    query = str(song_name or "").strip()
    is_random = (not query) or query.lower() in {"random", "随便", "随机", "任意"}

    if not is_random:
        local_hit = _match_local_track(query)
        if local_hit is not None:
            return local_hit

    try:
        ncm_track = await _search_netease_track(query)
        if ncm_track is not None:
            return ncm_track
    except Exception as exc:
        logger.warning(f"[voice_music] 网易云检索异常，将尝试本地曲库兜底: {type(exc).__name__}: {exc}")

    return _match_local_track("random" if is_random else query) or _match_local_track("random")


async def stream_music_pcm(
    track: MusicTrack,
    *,
    sample_rate: int = 16000,
    abort_event: Optional[asyncio.Event] = None,
    max_seconds: Optional[int] = None,
    chunk_bytes: int = 1920 * 4,
) -> AsyncIterator[bytes]:
    """通过 ffmpeg 将音乐 URL 或本地文件实时转码为 16kHz 单声道 16-bit PCM 流，支持随时中断。"""
    limit_s = int(max_seconds or getattr(config, "VOICE_MUSIC_MAX_SECONDS", 300))
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if not track.is_local:
        cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "3"])
    cmd.extend(
        [
            "-i",
            track.source,
            "-t",
            str(limit_s),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ]
    )

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        while True:
            if abort_event is not None and abort_event.is_set():
                break
            try:
                data = await asyncio.wait_for(proc.stdout.read(chunk_bytes), timeout=10.0)
            except asyncio.TimeoutError:
                logger.warning(f"[voice_music] 音频流读取超时，提前结束播放: {track.display_name}")
                break
            if not data:
                break
            yield data
    finally:
        # 仅向管道输出裸 PCM，无需写文件头；中止时直接 SIGKILL 避免 ffmpeg 阻塞在满管道写上拖慢打断
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=2.0)
