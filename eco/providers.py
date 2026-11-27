"""Speech recognition, chat (translation/notes) and speech synthesis behind small protocols.

`OpenAICompat*` talk to any OpenAI-compatible endpoint. `Fake*` run fully offline and are
used by the tests and by `eco demo` when no key is configured.
"""

from __future__ import annotations

import io
import json
import re
from typing import Protocol

import httpx
import numpy as np
import soundfile as sf

from .config import Settings


class ASR(Protocol):
    async def transcribe(self, audio: np.ndarray, sample_rate: int, language: str | None = None) -> str: ...


class Chat(Protocol):
    async def complete(self, system: str, user: str, json_mode: bool = False) -> str: ...


class TTS(Protocol):
    async def speak(self, text: str) -> tuple[np.ndarray, int]: ...


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _headers(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}


class OpenAICompatASR:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60):
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.key, self.model = api_key, model
        self.client = httpx.AsyncClient(timeout=timeout)

    async def transcribe(self, audio, sample_rate, language=None):
        data = {"model": self.model, "response_format": "json"}
        if language:
            data["language"] = language
        r = await self.client.post(self.url, headers=_headers(self.key), data=data,
                                   files={"file": ("speech.wav", wav_bytes(audio, sample_rate), "audio/wav")})
        r.raise_for_status()
        return r.json().get("text", "").strip()


class LocalWhisperASR:
    """On-device recognition with faster-whisper (pip install 'eco[local]')."""

    def __init__(self, size: str = "small"):
        from faster_whisper import WhisperModel  # imported lazily: optional dependency
        self.model = WhisperModel(size, compute_type="int8")

    async def transcribe(self, audio, sample_rate, language=None):
        import asyncio
        if sample_rate != 16000:
            audio = resample(audio, sample_rate, 16000)

        def run():
            segs, _ = self.model.transcribe(np.asarray(audio, np.float32), language=language, vad_filter=False)
            return " ".join(s.text.strip() for s in segs).strip()

        return await asyncio.to_thread(run)


class OpenAICompatChat:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 90):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key, self.model = api_key, model
        self.client = httpx.AsyncClient(timeout=timeout)

    async def complete(self, system, user, json_mode=False):
        body = {"model": self.model, "temperature": 0.2,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = await self.client.post(self.url, headers=_headers(self.key), json=body)
        if r.status_code == 400 and json_mode:  # some providers reject response_format
            body.pop("response_format")
            r = await self.client.post(self.url, headers=_headers(self.key), json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""


class OpenAICompatTTS:
    def __init__(self, base_url: str, api_key: str, model: str, voice: str, timeout: float = 60):
        self.url = base_url.rstrip("/") + "/audio/speech"
        self.key, self.model, self.voice = api_key, model, voice
        self.client = httpx.AsyncClient(timeout=timeout)

    async def speak(self, text):
        r = await self.client.post(self.url, headers=_headers(self.key),
                                   json={"model": self.model, "voice": self.voice, "input": text,
                                         "response_format": "wav"})
        r.raise_for_status()
        audio, sr = sf.read(io.BytesIO(r.content), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr


# ---------------------------------------------------------------- offline fakes

class FakeASR:
    """Returns scripted lines in order (or a duration label when the script runs out)."""

    def __init__(self, script: list[str] | None = None):
        self.script = list(script or [])

    async def transcribe(self, audio, sample_rate, language=None):
        if self.script:
            return self.script.pop(0)
        return f"[speech {len(audio) / sample_rate:.1f}s]"


class FakeChat:
    """Deterministic stand-in: tags translations and builds notes from keywords."""

    async def complete(self, system, user, json_mode=False):
        if "meeting notes" in system.lower():
            lines = re.findall(r"^\[(\d+)\][^:]*: (.+)$", user, flags=re.M)
            decisions = [{"text": t, "line_ids": [int(i)]} for i, t in lines
                         if re.search(r"\b(lock|decid|agree|ship|fechad|decid)", t, re.I)]
            todos = [{"task": t, "owner": "", "line_ids": [int(i)]} for i, t in lines
                     if re.search(r"\b(I'll|I will|will do|vou|fix)", t, re.I)]
            return json.dumps({"summary": f"{len(lines)} lines discussed.", "topics": [],
                               "decisions": decisions, "todos": todos,
                               "fishbone_question": "", "fishbone": []})
        text = user.rsplit("TEXT:", 1)[-1].strip()
        return f"«{text}»"


class FakeTTS:
    async def speak(self, text):
        sr = 16000
        t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
        return (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(audio) == 0:
        return np.asarray(audio, np.float32)
    n = int(round(len(audio) * dst / src))
    x_old = np.linspace(0, 1, len(audio), endpoint=False)
    x_new = np.linspace(0, 1, n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def build(settings: Settings, offline: bool = False) -> tuple[ASR, Chat, TTS]:
    if offline or not settings.has_key:
        return FakeASR(), FakeChat(), FakeTTS()
    if settings.asr_backend == "local":
        asr: ASR = LocalWhisperASR(settings.local_whisper_size)
    else:
        asr = OpenAICompatASR(settings.asr_base_url or settings.base_url, settings.api_key, settings.asr_model)
    chat = OpenAICompatChat(settings.base_url, settings.api_key, settings.chat_model)
    tts = OpenAICompatTTS(settings.tts_base_url or settings.base_url, settings.api_key,
                          settings.tts_model, settings.tts_voice)
    return asr, chat, tts
