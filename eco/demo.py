"""A short sample meeting that runs without a microphone.

Speech bursts are synthesized and "recognized" from a script, so recognition is offline; if a key
is configured, translation and notes still use the real AI service.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np

SCRIPT = [
    ("Ana", "Okay, where are we on the mobile release?"),
    ("Bruno", "I think we can ship on the fourteenth, as long as design approves the onboarding by Friday."),
    ("Ana", "What is still blocking it?"),
    ("Bruno", "The checkout still times out on the staging server."),
    ("Carla", "And about thirty percent of the Android tests have not run yet."),
    ("Bruno", "I'll fix the checkout timeout this week."),
    ("Carla", "I will finish the Android test run by Wednesday."),
    ("Ana", "Great, let's lock in the fourteenth then."),
]


def speech_burst(seconds: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)           # syllable-like envelope
    tone = np.sin(2 * np.pi * rng.uniform(140, 220) * t)
    return (0.15 * env * tone + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


async def demo_stream(sr: int = 16000, block_ms: int = 100, realtime: bool = True) -> AsyncIterator[np.ndarray]:
    rng = np.random.default_rng(7)
    audio = [np.zeros(int(0.5 * sr), np.float32)]
    for _, text in SCRIPT:
        audio.append(speech_burst(min(6.0, 0.8 + len(text) / 30), sr, rng))
        audio.append(np.zeros(int(0.9 * sr), np.float32))
    full = np.concatenate(audio)
    step = int(sr * block_ms / 1000)
    for i in range(0, len(full), step):
        yield full[i:i + step]
        if realtime:
            await asyncio.sleep(block_ms / 1000 / 2)   # twice real time: a 9-second-ish preview


def demo_script_text() -> list[str]:
    return [text for _, text in SCRIPT]


def demo_speakers() -> list[str]:
    return [who for who, _ in SCRIPT]


# Pre-written Portuguese output for the sample meeting, so the offline preview shows what a
# real AI service produces. Only used for the sample meeting when no key is configured.
TRANSLATIONS_PT = {
    SCRIPT[0][1]: "Certo, em que pé está o lançamento do app?",
    SCRIPT[1][1]: "Acho que dá para lançar no dia 14, desde que o design aprove o onboarding até sexta.",
    SCRIPT[2][1]: "O que ainda está travando?",
    SCRIPT[3][1]: "O checkout ainda dá timeout no servidor de staging.",
    SCRIPT[4][1]: "E cerca de trinta por cento dos testes de Android ainda não rodaram.",
    SCRIPT[5][1]: "Eu corrijo o timeout do checkout esta semana.",
    SCRIPT[6][1]: "Eu termino a rodada de testes de Android até quarta.",
    SCRIPT[7][1]: "Ótimo, então fica fechado o dia 14.",
}

NOTES_PT = {
    "summary": "O lançamento do app fica para o dia 14, desde que o design aprove o onboarding até sexta. "
               "Os bloqueios são o timeout do checkout em staging e os testes de Android pendentes.",
    "topics": ["Data de lançamento", "Checkout", "Testes Android"],
    "decisions": [{"text": "Lançar no dia 14, com o onboarding aprovado até sexta", "line_ids": [2, 8]}],
    "todos": [
        {"task": "Corrigir o timeout do checkout esta semana", "owner": "Bruno", "line_ids": [6]},
        {"task": "Terminar os testes de Android até quarta", "owner": "Carla", "line_ids": [7]},
        {"task": "Aprovar o onboarding até sexta", "owner": "Design", "line_ids": [2]},
    ],
    "fishbone_question": "Por que o lançamento ainda não está garantido?",
    "fishbone": [
        {"cause": "Design", "detail": "Onboarding ainda sem aprovação", "line_ids": [2]},
        {"cause": "Pagamentos", "detail": "Checkout com timeout em staging", "line_ids": [4]},
        {"cause": "Testes", "detail": "30% dos testes Android pendentes", "line_ids": [5]},
    ],
}


class DemoChat:
    """Offline stand-in for the sample meeting: returns the pre-written Portuguese output."""

    def __init__(self, delay: float = 0.35):
        self.delay = delay

    async def complete(self, system, user, json_mode=False):
        import json
        import re
        await asyncio.sleep(self.delay)
        if "meeting notes" in system.lower():
            n = len(re.findall(r"^\[\d+\]", user, flags=re.M))
            notes = dict(NOTES_PT)
            keep = lambda items: [i for i in items if max(i["line_ids"], default=0) <= n]
            notes["decisions"], notes["todos"], notes["fishbone"] = (keep(NOTES_PT["decisions"]),
                                                                     keep(NOTES_PT["todos"]), keep(NOTES_PT["fishbone"]))
            if n < len(SCRIPT):
                notes["summary"] = "Discutindo a data de lançamento do app e o que ainda bloqueia."
            return json.dumps(notes, ensure_ascii=False)
        text = user.rsplit("TEXT:", 1)[-1].strip()
        return TRANSLATIONS_PT.get(text, text)
