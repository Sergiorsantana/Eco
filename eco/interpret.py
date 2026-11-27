"""Interpreting: you talk, the other side hears your words in their language.

say(): recognize → translate into `speaker_language` → synthesize. The audio is played into a
virtual microphone (BlackHole / VB-Cable / a PulseAudio null sink) that you select as the
microphone in Zoom, Teams, Meet...

push_to_talk(): hold the right Alt (⌥) key, talk, let go. Needs `pip install 'eco[hotkey,audio]'`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np

from .audio import play
from .config import Settings
from .providers import ASR, TTS, Chat
from .translate import Translator


@dataclass
class Spoken:
    text: str
    translation: str
    audio: np.ndarray
    sample_rate: int


class Interpreter:
    def __init__(self, settings: Settings, asr: ASR, chat: Chat, tts: TTS):
        self.settings = settings
        self.asr, self.tts = asr, tts
        self.translator = Translator(chat, settings.speaker_language, settings.glossary)

    async def say(self, audio: np.ndarray, sample_rate: int) -> Spoken | None:
        text = (await self.asr.transcribe(audio, sample_rate)).strip()
        if not text:
            return None
        translation = await self.translator.translate(text)
        voice, sr = await self.tts.speak(translation)
        return Spoken(text, translation, voice, sr)


async def push_to_talk(interp: Interpreter, mic: str | int | None, virtual_mic: str | int | None,
                       on_spoken=print) -> None:
    from pynput import keyboard  # optional dependency
    from .audio import _sd, find_device

    sd = _sd()
    sr = interp.settings.sample_rate
    loop = asyncio.get_running_loop()
    frames: list[np.ndarray] = []
    held = asyncio.Event()
    released: asyncio.Queue[None] = asyncio.Queue()
    keys = {keyboard.Key.alt_r, getattr(keyboard.Key, "alt_gr", keyboard.Key.alt_r)}

    def on_press(k):
        if k in keys and not held.is_set():
            frames.clear()
            loop.call_soon_threadsafe(held.set)

    def on_release(k):
        if k in keys and held.is_set():
            loop.call_soon_threadsafe(held.clear)
            loop.call_soon_threadsafe(released.put_nowait, None)

    def cb(indata, n, t, status):
        if held.is_set():
            frames.append(indata[:, 0].copy())

    with keyboard.Listener(on_press=on_press, on_release=on_release), \
            sd.InputStream(device=find_device(mic), channels=1, samplerate=sr, dtype="float32", callback=cb):
        print("Hold right Alt (⌥) and talk; release to send. Ctrl+C to stop.")
        while True:
            await released.get()
            if not frames:
                continue
            spoken = await interp.say(np.concatenate(frames), sr)
            if spoken:
                on_spoken(f"{spoken.text}\n  → {spoken.translation}")
                await play(spoken.audio, spoken.sample_rate, virtual_mic)
