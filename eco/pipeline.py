"""Real-time pipeline: audio → utterances → recognition → translation → live notes.

Subscribers receive JSON-able events:
  {"type": "level", "rms": float}
  {"type": "line", "line": {...}}                       recognized text, shown at once
  {"type": "translation", "id": int, "translation": str} arrives a moment later
  {"type": "notes", "notes": {...}}                     refreshed every N lines
  {"type": "status", "state": "listening"|"stopped"|"error", "message": str}
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterable, Callable
from dataclasses import asdict

import numpy as np

from .config import Settings
from .models import Session
from .notes import write_notes
from .providers import ASR, Chat
from .segmenter import Segmenter, Utterance
from .translate import Translator

log = logging.getLogger("eco")
Listener = Callable[[dict], None]


class Pipeline:
    def __init__(self, settings: Settings, asr: ASR, chat: Chat, session: Session | None = None,
                 source_tag: str = "online", language: str | None = None,
                 speakers: list[str] | None = None):
        self.settings = settings
        self.asr, self.chat = asr, chat
        self.session = session or Session(target_language=settings.target_language)
        self.translator = Translator(chat, settings.target_language, settings.glossary)
        self.segmenter = Segmenter(sample_rate=settings.sample_rate)
        self.source_tag = source_tag
        self.language = language
        self.speakers = list(speakers or [])   # scripted speaker names (demo); diarization otherwise
        self.listeners: list[Listener] = []
        self._utts: asyncio.Queue[Utterance | None] = asyncio.Queue()
        self._since_notes = 0
        self._notes_task: asyncio.Task | None = None
        self._notes_dirty = False

    # ---------------------------------------------------------------- events
    def subscribe(self, fn: Listener) -> Callable[[], None]:
        self.listeners.append(fn)
        return lambda: self.listeners.remove(fn) if fn in self.listeners else None

    def emit(self, event: dict) -> None:
        for fn in list(self.listeners):
            try:
                fn(event)
            except Exception:  # a broken subscriber must not stop the meeting
                log.exception("listener failed")

    # ---------------------------------------------------------------- run
    async def run(self, chunks: AsyncIterable[np.ndarray]) -> Session:
        worker = asyncio.create_task(self._worker())
        self.emit({"type": "status", "state": "listening", "message": ""})
        n = 0
        try:
            async for chunk in chunks:
                n += 1
                if n % 3 == 0:
                    self.emit({"type": "level", "rms": float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0})
                for utt in self.segmenter.feed(chunk):
                    await self._utts.put(utt)
        finally:
            for utt in self.segmenter.flush():
                await self._utts.put(utt)
            await self._utts.put(None)
            await worker
            await self.refresh_notes(final=True)
            self.emit({"type": "status", "state": "stopped", "message": ""})
        return self.session

    async def _worker(self) -> None:
        # one utterance at a time keeps subtitles in order; translation runs right after recognition
        while (utt := await self._utts.get()) is not None:
            try:
                await self.process(utt)
            except Exception as e:
                log.exception("utterance failed")
                self.emit({"type": "status", "state": "error", "message": str(e)})

    async def process(self, utt: Utterance) -> None:
        text = (await self.asr.transcribe(utt.audio, self.settings.sample_rate, self.language)).strip()
        if not text or _is_noise(text):
            return
        history = list(self.session.lines)
        speaker = self.speakers[len(history)] if len(history) < len(self.speakers) else ""
        line = self.session.add_line(utt.start, utt.end, text, source=self.source_tag, speaker=speaker)
        self.emit({"type": "line", "line": asdict(line)})
        line.translation = await self.translator.translate(text, history)
        self.emit({"type": "translation", "id": line.id, "translation": line.translation})
        self._since_notes += 1
        if self._since_notes >= self.settings.notes_every_lines:
            self._since_notes = 0
            self._schedule_notes()

    # ---------------------------------------------------------------- notes
    def _schedule_notes(self) -> None:
        if self._notes_task and not self._notes_task.done():
            self._notes_dirty = True  # refresh again when the current one finishes
            return
        self._notes_task = asyncio.create_task(self._notes_loop())

    async def _notes_loop(self) -> None:
        while True:
            self._notes_dirty = False
            await self.refresh_notes()
            if not self._notes_dirty:
                return

    async def refresh_notes(self, final: bool = False) -> None:
        if final and self._notes_task and not self._notes_task.done():
            await self._notes_task
        if not self.session.lines:
            return
        try:
            self.session.notes = await write_notes(self.chat, self.session, self.settings.target_language,
                                                   self.settings.glossary)
            self.emit({"type": "notes", "notes": asdict(self.session.notes), "final": final})
        except Exception as e:
            log.warning("notes failed: %s", e)
            self.emit({"type": "status", "state": "error", "message": f"notes: {e}"})


_NOISE = {"", "you", "thank you.", "thanks for watching!", "obrigado.", "[music]", "[silence]"}


def _is_noise(text: str) -> bool:
    """Whisper hallucinates these on silence/music."""
    return text.lower().strip() in _NOISE
