"""Export a session to Markdown, SRT (bilingual subtitles) or Word."""

from __future__ import annotations

import time
from pathlib import Path

from .models import Session


def _ts(seconds: float, srt: bool = False) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}" if srt else (f"{h:02}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}")


def _cite(ids: list[int]) -> str:
    return f" _(lines {', '.join(map(str, ids))})_" if ids else ""


def to_markdown(s: Session) -> str:
    n = s.notes
    out = [f"# {s.title}", "",
           f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(s.created))} · "
           f"{len(s.lines)} lines · {s.source_language or 'auto'} → {s.target_language or '-'}", ""]
    if n.summary:
        out += ["## Summary", "", n.summary, ""]
    if n.topics:
        out += ["## Topics", ""] + [f"- {t}" for t in n.topics] + [""]
    if n.decisions:
        out += ["## Decisions", ""] + [f"{i}. {d['text']}{_cite(d['line_ids'])}"
                                       for i, d in enumerate(n.decisions, 1)] + [""]
    if n.todos:
        out += ["## To-dos", ""] + [f"- [ ] {t.task}" + (f" — **{t.owner}**" if t.owner else "") + _cite(t.line_ids)
                                    for t in n.todos] + [""]
    if n.fishbone:
        out += ["## " + (n.fishbone_question or "Causes"), ""]
        out += [f"- **{b.cause}**: {b.detail}{_cite(b.line_ids)}" for b in n.fishbone] + [""]
    out += ["## Transcript", ""]
    for ln in s.lines:
        who = f"**{ln.speaker}** " if ln.speaker else ""
        out.append(f"`{_ts(ln.start)}` {who}{ln.text}  ")
        if ln.translation:
            out.append(f"> {ln.translation}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def to_srt(s: Session, bilingual: bool = True) -> str:
    blocks = []
    for i, ln in enumerate(s.lines, 1):
        text = ln.text if not ln.translation else (f"{ln.text}\n{ln.translation}" if bilingual else ln.translation)
        end = ln.end if ln.end > ln.start else ln.start + 2
        blocks.append(f"{i}\n{_ts(ln.start, True)} --> {_ts(end, True)}\n{text}\n")
    return "\n".join(blocks)


def to_docx(s: Session, path: Path) -> Path:
    from docx import Document  # optional dependency: pip install 'eco[docx]'
    doc = Document()
    doc.add_heading(s.title, 0)
    n = s.notes
    if n.summary:
        doc.add_heading("Summary", 1)
        doc.add_paragraph(n.summary)
    if n.decisions:
        doc.add_heading("Decisions", 1)
        for d in n.decisions:
            doc.add_paragraph(d["text"], style="List Number")
    if n.todos:
        doc.add_heading("To-dos", 1)
        for t in n.todos:
            doc.add_paragraph(t.task + (f" — {t.owner}" if t.owner else ""), style="List Bullet")
    if n.fishbone:
        doc.add_heading(n.fishbone_question or "Causes", 1)
        for b in n.fishbone:
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(b.cause + ": ").bold = True
            p.add_run(b.detail)
    doc.add_heading("Transcript", 1)
    for ln in s.lines:
        p = doc.add_paragraph()
        p.add_run(f"{_ts(ln.start)}  ").bold = True
        p.add_run(ln.text)
        if ln.translation:
            p.add_run("\n" + ln.translation).italic = True
    doc.save(path)
    return path


def export(s: Session, fmt: str, path: Path | None = None) -> Path:
    fmt = fmt.lower()
    ext = {"md": "md", "markdown": "md", "srt": "srt", "docx": "docx", "word": "docx"}.get(fmt)
    if not ext:
        raise ValueError(f"unknown format {fmt!r}: use md, srt or docx")
    path = Path(path or f"{s.id}.{ext}")
    if ext == "docx":
        return to_docx(s, path)
    path.write_text(to_markdown(s) if ext == "md" else to_srt(s), encoding="utf-8")
    return path
