"""Context-aware translation: recent lines and a glossary keep names and terms consistent."""

from __future__ import annotations

from .models import Line
from .providers import Chat

SYSTEM = (
    "You are a live meeting interpreter. Translate the TEXT into {target}. "
    "Use the previous lines only as context; translate only the TEXT. Keep names, product names "
    "and the glossary terms exactly as spelled. If the TEXT is already in {target}, return it "
    "unchanged. Reply with the translation only, no quotes or notes."
)


class Translator:
    def __init__(self, chat: Chat, target: str, glossary: list[str] | None = None, context_lines: int = 4):
        self.chat, self.target = chat, target
        self.glossary = list(glossary or [])
        self.context_lines = context_lines

    def prompt(self, text: str, history: list[Line]) -> str:
        parts = []
        if self.glossary:
            parts.append("GLOSSARY: " + ", ".join(self.glossary))
        recent = history[-self.context_lines:]
        if recent:
            parts.append("PREVIOUS LINES:\n" + "\n".join(f"- {ln.text}" for ln in recent))
        parts.append("TEXT: " + text)
        return "\n\n".join(parts)

    async def translate(self, text: str, history: list[Line] | None = None, target: str | None = None) -> str:
        if not text.strip():
            return ""
        system = SYSTEM.format(target=target or self.target)
        out = await self.chat.complete(system, self.prompt(text, history or []))
        return out.strip().strip('"').strip()
