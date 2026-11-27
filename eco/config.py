"""Settings: environment variables override ~/.eco/config.json, which overrides defaults."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

HOME = Path(os.environ.get("ECO_HOME", Path.home() / ".eco"))
CONFIG_FILE = HOME / "config.json"


@dataclass
class Settings:
    # Any OpenAI-compatible service: OpenRouter, OpenAI, Ling, ZenMux, a LAN server...
    base_url: str = "https://openrouter.ai/api/v1"
    api_key: str = ""
    chat_model: str = "openai/gpt-4o-mini"
    asr_model: str = "whisper-1"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"
    # Each stage can point at a different machine; empty = use base_url/api_key.
    asr_base_url: str = ""
    tts_base_url: str = ""
    # "api" = OpenAI-style /audio/transcriptions, "local" = faster-whisper on this machine.
    asr_backend: str = "api"
    local_whisper_size: str = "small"
    target_language: str = "Portuguese"
    speaker_language: str = "English"     # language others hear when you interpret
    sample_rate: int = 16000
    notes_every_lines: int = 6            # refresh live notes after N new lines
    glossary: list[str] = field(default_factory=list)  # names/terms kept consistent

    @classmethod
    def load(cls) -> "Settings":
        data: dict = {}
        if CONFIG_FILE.exists():
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        for f in fields(cls):
            env = os.environ.get(f"ECO_{f.name.upper()}")
            if env is None:
                continue
            if f.name == "glossary":
                data[f.name] = [t.strip() for t in env.split(",") if t.strip()]
            elif f.type in ("int", int):
                data[f.name] = int(env)
            else:
                data[f.name] = env
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self) -> None:
        HOME.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            CONFIG_FILE.chmod(0o600)  # the key stays on this device
        except OSError:
            pass

    @property
    def has_key(self) -> bool:
        return bool(self.api_key) or _is_lan(self.base_url)


def _is_lan(url: str) -> bool:
    host = url.split("//", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    return host in ("localhost", "127.0.0.1") or host.startswith(("192.168.", "10.", "172."))
