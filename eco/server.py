"""Local web app: live subtitles + notes in the browser, over a WebSocket.

Runs on 127.0.0.1 only; the API key never leaves this machine except to the AI service you set.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import tempfile
from dataclasses import asdict, fields, replace
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from . import audio as audio_mod
from .config import Settings
from .demo import DemoChat, demo_script_text, demo_speakers, demo_stream
from .export import export, to_markdown, to_srt
from .interpret import Interpreter
from .models import Session, list_sessions
from .pipeline import Pipeline
from .providers import FakeASR, build, wav_bytes

log = logging.getLogger("eco")
WEB = Path(__file__).parent / "web"


class StartReq(BaseModel):
    source: str = "demo"            # "demo" | "device"
    device: str | None = None
    title: str = "Untitled meeting"


class Hub:
    """Holds the one running meeting and fans its events out to every browser tab."""

    def __init__(self, settings: Settings, offline: bool = False):
        self.settings, self.offline = settings, offline
        self.pipeline: Pipeline | None = None
        self.task: asyncio.Task | None = None
        self.sockets: set[asyncio.Queue] = set()

    def broadcast(self, event: dict) -> None:
        for q in list(self.sockets):
            if q.qsize() < 500:
                q.put_nowait(event)

    @property
    def running(self) -> bool:
        return bool(self.task and not self.task.done())

    async def start(self, req: StartReq) -> Session:
        if self.running:
            raise HTTPException(409, "a meeting is already running")
        asr, chat, _ = build(self.settings, self.offline)
        speakers = None
        if req.source == "demo":
            asr, speakers, chunks = FakeASR(demo_script_text()), demo_speakers(), demo_stream(self.settings.sample_rate)
            if self.offline or not self.settings.has_key:
                chat = DemoChat()   # pre-written sample output; real service when a key is set
            req.title = req.title if req.title != "Untitled meeting" else "Sample meeting"
        elif req.source == "device":
            chunks = audio_mod.device_stream(req.device, self.settings.sample_rate)
        else:
            raise HTTPException(400, "source must be demo or device")
        session = Session(title=req.title, target_language=self.settings.target_language)
        settings = replace(self.settings, notes_every_lines=3) if req.source == "demo" else self.settings
        self.pipeline = Pipeline(settings, asr, chat, session, speakers=speakers)
        self.pipeline.subscribe(self.broadcast)
        self.task = asyncio.create_task(self._run(chunks))
        return session

    async def import_file(self, path: Path, title: str) -> None:
        if self.running:
            raise HTTPException(409, "a meeting is already running")
        asr, chat, _ = build(self.settings, self.offline)
        self.pipeline = Pipeline(self.settings, asr, chat, Session(title=title, target_language=self.settings.target_language),
                                 source_tag="import")
        self.pipeline.subscribe(self.broadcast)
        self.task = asyncio.create_task(self._run(audio_mod.file_stream(path, self.settings.sample_rate), cleanup=path))

    async def _run(self, chunks, cleanup: Path | None = None) -> None:
        assert self.pipeline
        try:
            await self.pipeline.run(chunks)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.exception("meeting failed")
            self.broadcast({"type": "status", "state": "error", "message": str(e)})
        finally:
            self.pipeline.session.save()
            self.broadcast({"type": "saved", "id": self.pipeline.session.id})
            if cleanup:
                cleanup.unlink(missing_ok=True)

    async def stop(self) -> None:
        if self.running:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


def create_app(settings: Settings | None = None, offline: bool = False) -> FastAPI:
    settings = settings or Settings.load()
    hub = Hub(settings, offline)
    app = FastAPI(title="Eco")
    app.state.hub = hub

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/state")
    async def state():
        p = hub.pipeline
        return {"running": hub.running, "has_key": settings.has_key and not offline,
                "target_language": settings.target_language,
                "session": p.session.to_dict() if p else None}

    @app.get("/api/devices")
    async def devices():
        try:
            return audio_mod.list_devices()
        except RuntimeError as e:
            raise HTTPException(503, str(e))

    @app.post("/api/start")
    async def start(req: StartReq):
        s = await hub.start(req)
        return {"id": s.id}

    @app.post("/api/stop")
    async def stop():
        await hub.stop()
        return {"ok": True}

    @app.post("/api/import")
    async def import_(file: UploadFile = File(...)):
        suffix = Path(file.filename or "audio").suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
        await hub.import_file(Path(tmp.name), Path(file.filename or "Imported recording").stem)
        return {"ok": True}

    @app.post("/api/interpret")
    async def interpret(file: UploadFile = File(...)):
        """Browser push-to-talk: receives a recording, returns the translated speech as WAV."""
        asr, chat, tts = build(settings, offline)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
            tmp.write(await file.read())
        try:
            pcm = audio_mod.decode_file(tmp.name, settings.sample_rate)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        spoken = await Interpreter(settings, asr, chat, tts).say(pcm, settings.sample_rate)
        if not spoken:
            return {"text": "", "translation": "", "audio": ""}
        hub.broadcast({"type": "spoken", "text": spoken.text, "translation": spoken.translation})
        return {"text": spoken.text, "translation": spoken.translation,
                "audio": base64.b64encode(wav_bytes(spoken.audio, spoken.sample_rate)).decode()}

    @app.get("/api/sessions")
    async def sessions():
        return [{"id": s.id, "title": s.title, "created": s.created, "lines": len(s.lines)} for s in list_sessions()]

    @app.get("/api/sessions/{sid}")
    async def session(sid: str):
        try:
            return Session.load(sid).to_dict()
        except FileNotFoundError:
            raise HTTPException(404, "not found")

    @app.get("/api/sessions/{sid}/export")
    async def export_(sid: str, fmt: str = "md"):
        try:
            s = Session.load(sid)
        except FileNotFoundError:
            raise HTTPException(404, "not found")
        if fmt == "docx":
            path = export(s, "docx", Path(tempfile.gettempdir()) / f"{s.id}.docx")
            return FileResponse(path, filename=path.name)
        body = to_markdown(s) if fmt == "md" else to_srt(s)
        return PlainTextResponse(body, headers={"Content-Disposition": f'attachment; filename="{s.id}.{fmt}"'})

    @app.get("/api/settings")
    async def get_settings():
        d = asdict(settings)
        d["api_key"] = ("•" * 8 + settings.api_key[-4:]) if settings.api_key else ""
        return d

    @app.post("/api/settings")
    async def set_settings(body: dict):
        known = {f.name: f for f in fields(Settings)}
        for k, v in body.items():
            if k not in known or (k == "api_key" and str(v).startswith("•")):
                continue
            setattr(settings, k, int(v) if known[k].type in ("int", int) else v)
        settings.save()
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue()
        hub.sockets.add(q)
        try:
            while True:
                await sock.send_json(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.sockets.discard(q)

    return app
