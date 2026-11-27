"""Command line: eco serve | live | import | demo | interpret | export | sessions | devices | config."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import webbrowser
from dataclasses import asdict

from .config import CONFIG_FILE, Settings


def _print_event(e: dict) -> None:
    if e["type"] == "line":
        ln = e["line"]
        who = f"{ln['speaker']}: " if ln["speaker"] else ""
        print(f"\n[{ln['start']:6.1f}s] {who}{ln['text']}")
    elif e["type"] == "translation":
        print(f"          → {e['translation']}")
    elif e["type"] == "notes" and e.get("final"):
        print("\n── notes ──\n" + json.dumps(e["notes"], indent=2, ensure_ascii=False))
    elif e["type"] == "status" and e["state"] == "error":
        print(f"! {e['message']}", file=sys.stderr)


async def _run_pipeline(settings: Settings, chunks, title: str, offline: bool, asr=None,
                        speakers=None, source_tag="online"):
    from .models import Session
    from .pipeline import Pipeline
    from .providers import build

    built_asr, chat, _ = build(settings, offline)
    p = Pipeline(settings, asr or built_asr, chat, Session(title=title, target_language=settings.target_language),
                 source_tag=source_tag, speakers=speakers)
    p.subscribe(_print_event)
    try:
        await p.run(chunks)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    path = p.session.save()
    print(f"\nSaved {path}")
    return p.session


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser("eco", description="Live subtitles, interpreting and meeting notes.")
    ap.add_argument("--offline", action="store_true", help="no AI service: fake recognition/translation")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="open the web app")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")

    s = sub.add_parser("live", help="subtitle a live input device in the terminal")
    s.add_argument("--device", help="name or index (see `eco devices`); pick a loopback for system audio")
    s.add_argument("--title", default="Live meeting")
    s.add_argument("--room", action="store_true", help="tag lines as in-room (microphone)")

    s = sub.add_parser("import", help="transcribe, translate and summarize a recording or video")
    s.add_argument("path")
    s.add_argument("--title")

    sub.add_parser("demo", help="run the sample meeting in the terminal")

    s = sub.add_parser("interpret", help="push-to-talk interpreting into a virtual microphone")
    s.add_argument("--mic", help="your microphone")
    s.add_argument("--out", help="virtual microphone output, e.g. BlackHole, CABLE Input")

    s = sub.add_parser("export", help="export a saved meeting")
    s.add_argument("session", help="session id (prefix ok) or JSON path")
    s.add_argument("-f", "--format", default="md", choices=["md", "srt", "docx"])
    s.add_argument("-o", "--output")

    sub.add_parser("sessions", help="list saved meetings")
    sub.add_parser("devices", help="list audio devices")

    s = sub.add_parser("config", help="show or set settings, e.g. eco config api_key=sk-... target_language=Portuguese")
    s.add_argument("pairs", nargs="*")

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    settings = Settings.load()
    if not settings.has_key and not a.offline and a.cmd in ("live", "import", "demo", "interpret", "serve"):
        print("No AI key set: running offline preview (fake recognition/translation). "
              "Set one with: eco config api_key=sk-...", file=sys.stderr)

    if a.cmd == "serve":
        import uvicorn
        from .server import create_app
        url = f"http://127.0.0.1:{a.port}"
        print(f"Eco running at {url}")
        if not a.no_browser:
            webbrowser.open(url)
        uvicorn.run(create_app(settings, a.offline), host="127.0.0.1", port=a.port, log_level="warning")

    elif a.cmd == "live":
        from .audio import device_stream
        asyncio.run(_run_pipeline(settings, device_stream(a.device, settings.sample_rate), a.title, a.offline,
                                  source_tag="room" if a.room else "online"))

    elif a.cmd == "import":
        from pathlib import Path
        from .audio import file_stream
        asyncio.run(_run_pipeline(settings, file_stream(a.path, settings.sample_rate), a.title or Path(a.path).stem,
                                  a.offline, source_tag="import"))

    elif a.cmd == "demo":
        from .demo import demo_script_text, demo_speakers, demo_stream
        from .providers import FakeASR
        asyncio.run(_run_pipeline(settings, demo_stream(settings.sample_rate, realtime=False), "Sample meeting",
                                  a.offline, asr=FakeASR(demo_script_text()), speakers=demo_speakers()))

    elif a.cmd == "interpret":
        from .interpret import Interpreter, push_to_talk
        from .providers import build
        asr, chat, tts = build(settings, a.offline)
        try:
            asyncio.run(push_to_talk(Interpreter(settings, asr, chat, tts), a.mic, a.out))
        except KeyboardInterrupt:
            pass

    elif a.cmd == "export":
        from .export import export
        from .models import Session
        print(export(Session.load(a.session), a.format, a.output))

    elif a.cmd == "sessions":
        import time
        from .models import list_sessions
        for s in list_sessions():
            print(f"{s.id}  {time.strftime('%Y-%m-%d %H:%M', time.localtime(s.created))}  "
                  f"{len(s.lines):4} lines  {s.title}")

    elif a.cmd == "devices":
        from .audio import list_devices
        for d in list_devices():
            tag = "  ← system audio" if d["loopback"] else ""
            print(f"{d['index']:3}  in:{d['inputs']} out:{d['outputs']}  {d['name']}{tag}")

    elif a.cmd == "config":
        if not a.pairs:
            d = asdict(settings)
            d["api_key"] = ("…" + settings.api_key[-4:]) if settings.api_key else ""
            print(json.dumps(d, indent=2, ensure_ascii=False))
            print(f"\n({CONFIG_FILE})")
            return
        for pair in a.pairs:
            k, _, v = pair.partition("=")
            if not hasattr(settings, k):
                sys.exit(f"unknown setting {k!r}")
            cur = getattr(settings, k)
            setattr(settings, k, int(v) if isinstance(cur, int) else
                    [t.strip() for t in v.split(",") if t.strip()] if isinstance(cur, list) else v)
        settings.save()
        print("saved")


if __name__ == "__main__":
    main()
