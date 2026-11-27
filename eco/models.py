"""Session data: transcript lines and notes, persisted as JSON under ~/.eco/sessions."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import HOME

SESSIONS_DIR = HOME / "sessions"


@dataclass
class Line:
    id: int
    start: float              # seconds from session start
    end: float
    text: str                 # what was said
    translation: str = ""
    speaker: str = ""         # e.g. "S1"; filled by diarization when available
    source: str = "online"    # "online" (system audio), "room" (microphone), "me" (interpreting)


@dataclass
class TodoItem:
    task: str
    owner: str = ""
    line_ids: list[int] = field(default_factory=list)


@dataclass
class Branch:
    cause: str
    detail: str = ""
    line_ids: list[int] = field(default_factory=list)


@dataclass
class Notes:
    summary: str = ""
    topics: list[str] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)   # {"text":..., "line_ids":[...]}
    todos: list[TodoItem] = field(default_factory=list)
    fishbone_question: str = ""
    fishbone: list[Branch] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Notes":
        def ids(x):
            return [int(i) for i in x.get("line_ids", []) if str(i).lstrip("-").isdigit()]

        return cls(
            summary=str(d.get("summary", "")),
            topics=[str(t) for t in d.get("topics", [])],
            decisions=[{"text": str(x.get("text", "")), "line_ids": ids(x)} if isinstance(x, dict)
                       else {"text": str(x), "line_ids": []} for x in d.get("decisions", [])],
            todos=[TodoItem(task=str(x.get("task", "")), owner=str(x.get("owner", "")), line_ids=ids(x))
                   if isinstance(x, dict) else TodoItem(task=str(x)) for x in d.get("todos", [])],
            fishbone_question=str(d.get("fishbone_question", "")),
            fishbone=[Branch(cause=str(x.get("cause", "")), detail=str(x.get("detail", "")), line_ids=ids(x))
                      for x in d.get("fishbone", []) if isinstance(x, dict)],
        )


@dataclass
class Session:
    title: str = "Untitled meeting"
    id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    created: float = field(default_factory=time.time)
    source_language: str = ""
    target_language: str = ""
    lines: list[Line] = field(default_factory=list)
    notes: Notes = field(default_factory=Notes)

    def add_line(self, start: float, end: float, text: str, **kw) -> Line:
        line = Line(id=len(self.lines) + 1, start=start, end=end, text=text, **kw)
        self.lines.append(line)
        return line

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Session":
        s = cls(title=d["title"], id=d["id"], created=d["created"],
                source_language=d.get("source_language", ""), target_language=d.get("target_language", ""))
        s.lines = [Line(**ln) for ln in d.get("lines", [])]
        s.notes = Notes.from_dict(d.get("notes", {}))
        return s

    def save(self, directory: Path | None = None) -> Path:
        directory = directory or SESSIONS_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, ref: str, directory: Path | None = None) -> "Session":
        directory = directory or SESSIONS_DIR
        path = Path(ref)
        if not path.exists():
            matches = sorted(directory.glob(f"{ref}*.json"))
            if not matches:
                raise FileNotFoundError(f"No session matching {ref!r} in {directory}")
            path = matches[-1]
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def list_sessions(directory: Path | None = None) -> list[Session]:
    directory = directory or SESSIONS_DIR
    if not directory.exists():
        return []
    return [Session.load(str(p)) for p in sorted(directory.glob("*.json"), reverse=True)]
