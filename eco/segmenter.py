"""Energy-based voice activity detection that cuts a continuous stream into utterances.

Audio arrives as float32 mono chunks. An utterance closes after `silence_ms` of quiet
or when it reaches `max_ms` (so long monologues still produce subtitles quickly).
The noise floor adapts, so it works on both quiet rooms and loud system audio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Utterance:
    audio: np.ndarray   # float32 mono
    start: float        # seconds since stream start
    end: float


class Segmenter:
    def __init__(self, sample_rate: int = 16000, frame_ms: int = 30, silence_ms: int = 600,
                 min_ms: int = 400, max_ms: int = 12000, threshold_ratio: float = 3.0,
                 min_rms: float = 0.004, preroll_ms: int = 150):
        self.sr = sample_rate
        self.frame = int(sample_rate * frame_ms / 1000)
        self.silence_frames = max(1, silence_ms // frame_ms)
        self.min_samples = int(sample_rate * min_ms / 1000)
        self.max_samples = int(sample_rate * max_ms / 1000)
        self.preroll_frames = max(0, preroll_ms // frame_ms)
        self.ratio = threshold_ratio
        self.min_rms = min_rms
        self.noise = min_rms
        self._buf = np.zeros(0, dtype=np.float32)
        self._frames: list[np.ndarray] = []
        self._pre: list[np.ndarray] = []
        self._quiet = 0
        self._pos = 0              # samples consumed so far
        self._utt_start = 0

    @property
    def threshold(self) -> float:
        return max(self.min_rms, self.noise * self.ratio)

    def feed(self, chunk: np.ndarray) -> list[Utterance]:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        self._buf = np.concatenate([self._buf, chunk])
        out: list[Utterance] = []
        while len(self._buf) >= self.frame:
            frame, self._buf = self._buf[: self.frame], self._buf[self.frame:]
            out.extend(self._frame(frame))
        return out

    def flush(self) -> list[Utterance]:
        if self._frames:
            utt = self._close()
            return [utt] if utt else []
        return []

    def _frame(self, frame: np.ndarray) -> list[Utterance]:
        rms = float(np.sqrt(np.mean(frame ** 2)) + 1e-12)
        speaking = rms > self.threshold
        start_of_frame = self._pos
        self._pos += len(frame)
        out: list[Utterance] = []
        if not self._frames:
            if speaking:
                self._utt_start = start_of_frame - sum(len(f) for f in self._pre)
                self._frames = self._pre + [frame]
                self._pre = []
                self._quiet = 0
            else:
                # adapt the noise floor only during silence
                self.noise = 0.95 * self.noise + 0.05 * rms
                self._pre = (self._pre + [frame])[-self.preroll_frames:] if self.preroll_frames else []
            return out
        self._frames.append(frame)
        self._quiet = 0 if speaking else self._quiet + 1
        length = sum(len(f) for f in self._frames)
        if self._quiet >= self.silence_frames or length >= self.max_samples:
            utt = self._close()
            if utt:
                out.append(utt)
        return out

    def _close(self) -> Utterance | None:
        # drop trailing silence but keep a little tail
        keep = len(self._frames) - max(0, self._quiet - 3)
        audio = np.concatenate(self._frames[:keep]) if keep > 0 else np.zeros(0, np.float32)
        start = self._utt_start
        self._frames, self._quiet = [], 0
        if len(audio) < self.min_samples:
            return None
        return Utterance(audio=audio, start=max(0, start) / self.sr, end=(max(0, start) + len(audio)) / self.sr)
