"""Audio sources: a live input device (microphone or system-audio loopback) and files.

To hear *system audio* (the call / stream your computer plays) pick a loopback device:
  macOS   BlackHole 2ch (route output through a Multi-Output Device)
  Windows "Stereo Mix" or "CABLE Output" (VB-Cable)
  Linux   the "Monitor of ..." source of your speakers (PulseAudio / PipeWire)
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np

LOOPBACK_HINTS = ("monitor", "blackhole", "stereo mix", "cable output", "loopback", "soundflower")


def _sd():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:  # PortAudio missing
        raise RuntimeError("Live audio needs sounddevice + PortAudio: pip install 'eco[audio]' "
                           "(Linux: apt install libportaudio2)") from e
    return sd


def list_devices() -> list[dict]:
    sd = _sd()
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append({"index": i, "name": d["name"], "inputs": d["max_input_channels"],
                    "outputs": d["max_output_channels"],
                    "loopback": any(h in d["name"].lower() for h in LOOPBACK_HINTS)})
    return out


def find_device(query: str | int | None, kind: str = "input") -> int | None:
    if query is None or query == "":
        return None
    if isinstance(query, int) or str(query).isdigit():
        return int(query)
    key = "inputs" if kind == "input" else "outputs"
    for d in list_devices():
        if str(query).lower() in d["name"].lower() and d[key] > 0:
            return d["index"]
    raise ValueError(f"no {kind} device matching {query!r}; run `eco devices`")


async def device_stream(device: str | int | None, sample_rate: int = 16000,
                        block_ms: int = 100) -> AsyncIterator[np.ndarray]:
    """Yield float32 mono chunks from an input device until cancelled."""
    sd = _sd()
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=200)
    idx = find_device(device, "input")
    channels = max(1, min(2, sd.query_devices(idx, "input")["max_input_channels"])) if idx is not None else 1

    def callback(indata, frames, time_info, status):  # runs on the audio thread
        mono = indata.mean(axis=1).astype(np.float32).copy()
        loop.call_soon_threadsafe(_put_nowait, q, mono)

    with sd.InputStream(device=idx, channels=channels, samplerate=sample_rate,
                        blocksize=int(sample_rate * block_ms / 1000), dtype="float32", callback=callback):
        while True:
            yield await q.get()


def _put_nowait(q: asyncio.Queue, item) -> None:
    if q.full():  # never block the audio thread: drop the oldest chunk
        q.get_nowait()
    q.put_nowait(item)


def decode_file(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio/video file to float32 mono with ffmpeg (falls back to soundfile)."""
    path = Path(path)
    if shutil.which("ffmpeg"):
        proc = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                               "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"],
                              capture_output=True, check=True)
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    import soundfile as sf
    from .providers import resample
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), sr, sample_rate)


async def file_stream(path: str | Path, sample_rate: int = 16000, block_ms: int = 100,
                      realtime: bool = False) -> AsyncIterator[np.ndarray]:
    audio = decode_file(path, sample_rate)
    step = int(sample_rate * block_ms / 1000)
    for i in range(0, len(audio), step):
        yield audio[i:i + step]
        await asyncio.sleep(block_ms / 1000 if realtime else 0)


async def play(audio: np.ndarray, sample_rate: int, device: str | int | None = None) -> None:
    """Play audio to an output device, e.g. the virtual microphone during interpreting."""
    sd = _sd()
    idx = find_device(device, "output")
    await asyncio.to_thread(lambda: (sd.play(audio, sample_rate, device=idx), sd.wait()))
