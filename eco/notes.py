"""Live meeting notes: summary, topics, decisions, to-dos and a fishbone of causes.

Every item cites the transcript line ids it came from, so the UI can jump back to
what was actually said.
"""

from __future__ import annotations

import json
import re

from .models import Notes, Session
from .providers import Chat

SYSTEM = """You write meeting notes in {lang} from a live transcript.
Return ONLY a JSON object with these keys:
  "summary": 2-4 sentences, conclusions first,
  "topics": short topic labels,
  "decisions": [{{"text": ..., "line_ids": [ints]}}],
  "todos": [{{"task": ..., "owner": name or "", "line_ids": [ints]}}],
  "fishbone_question": the main open problem as a "Why ...?" question, or "",
  "fishbone": [{{"cause": short category, "detail": one line, "line_ids": [ints]}}]
Cite the [id] of the transcript lines each item comes from. Do not invent facts.
Glossary (correct spellings): {glossary}"""


def transcript_for_prompt(session: Session, max_lines: int = 400) -> str:
    lines = session.lines[-max_lines:]
    return "\n".join(f"[{ln.id}] {ln.speaker or 'Speaker'}: {ln.text}" for ln in lines)


def parse_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("model reply has no JSON object")
    return json.loads(text[start:end + 1])


async def write_notes(chat: Chat, session: Session, lang: str, glossary: list[str] | None = None) -> Notes:
    if not session.lines:
        return Notes()
    system = SYSTEM.format(lang=lang, glossary=", ".join(glossary or []) or "(none)")
    reply = await chat.complete(system, transcript_for_prompt(session), json_mode=True)
    notes = Notes.from_dict(parse_json(reply))
    valid = {ln.id for ln in session.lines}
    for d in notes.decisions:
        d["line_ids"] = [i for i in d["line_ids"] if i in valid]
    for t in notes.todos:
        t.line_ids = [i for i in t.line_ids if i in valid]
    for b in notes.fishbone:
        b.line_ids = [i for i in b.line_ids if i in valid]
    return notes
