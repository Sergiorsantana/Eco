import asyncio
import json

import numpy as np
import pytest

from eco.config import Settings
from eco.demo import demo_script_text, demo_speakers, demo_stream
from eco.export import to_markdown, to_srt, export
from eco.interpret import Interpreter
from eco.models import Session
from eco.notes import parse_json, write_notes
from eco.pipeline import Pipeline
from eco.providers import FakeASR, FakeChat, FakeTTS, resample
from eco.segmenter import Segmenter
from eco.translate import Translator

SR = 16000


def tone(sec, amp=0.2):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def silence(sec):
    return np.zeros(int(sec * SR), np.float32)


def chunks(audio, ms=100):
    step = SR * ms // 1000
    return [audio[i:i + step] for i in range(0, len(audio), step)]


# ---------------------------------------------------------------- segmenter

def test_segmenter_splits_on_silence():
    seg = Segmenter(SR)
    audio = np.concatenate([silence(0.5), tone(1.0), silence(1.0), tone(1.5), silence(1.0)])
    utts = [u for c in chunks(audio) for u in seg.feed(c)] + seg.flush()
    assert len(utts) == 2
    assert utts[0].start == pytest.approx(0.5, abs=0.2)
    assert utts[1].end - utts[1].start == pytest.approx(1.5, abs=0.3)


def test_segmenter_caps_long_speech_and_drops_blips():
    seg = Segmenter(SR, max_ms=3000)
    utts = [u for c in chunks(np.concatenate([tone(7.0), silence(1)])) for u in seg.feed(c)] + seg.flush()
    assert len(utts) >= 2 and all(u.end - u.start <= 3.1 for u in utts)
    seg = Segmenter(SR)
    assert [u for c in chunks(np.concatenate([tone(0.1), silence(1)])) for u in seg.feed(c)] + seg.flush() == []


def test_segmenter_ignores_steady_noise():
    rng = np.random.default_rng(0)
    noise = (0.003 * rng.standard_normal(SR * 3)).astype(np.float32)
    seg = Segmenter(SR)
    assert [u for c in chunks(noise) for u in seg.feed(c)] + seg.flush() == []


# ---------------------------------------------------------------- translation & notes

class RecordingChat(FakeChat):
    def __init__(self, reply=None):
        self.calls, self.reply = [], reply

    async def complete(self, system, user, json_mode=False):
        self.calls.append((system, user, json_mode))
        return self.reply if self.reply is not None else await super().complete(system, user, json_mode)


async def test_translator_sends_context_and_glossary():
    chat = RecordingChat()
    s = Session()
    s.add_line(0, 1, "We talked to Joaquim at Nubank.")
    out = await Translator(chat, "Portuguese", ["Nubank", "Joaquim"]).translate("He agreed.", s.lines)
    assert out == "«He agreed.»"
    system, user, _ = chat.calls[0]
    assert "Portuguese" in system and "GLOSSARY: Nubank, Joaquim" in user and "Joaquim at Nubank" in user


def test_parse_json_handles_fences_and_prose():
    assert parse_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('here: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json("no json")


async def test_notes_drop_invented_line_ids():
    s = Session()
    s.add_line(0, 1, "Let's ship Friday.")
    reply = json.dumps({"summary": "Ship Friday.", "decisions": [{"text": "Ship Friday", "line_ids": [1, 99]}],
                        "todos": [{"task": "Tell QA", "owner": "Ana", "line_ids": ["1"]}],
                        "fishbone_question": "Why late?", "fishbone": [{"cause": "QA", "detail": "slow", "line_ids": [7]}]})
    notes = await write_notes(RecordingChat(reply), s, "English")
    assert notes.decisions[0]["line_ids"] == [1]
    assert notes.todos[0].owner == "Ana" and notes.todos[0].line_ids == [1]
    assert notes.fishbone[0].line_ids == []


# ---------------------------------------------------------------- pipeline

async def test_pipeline_end_to_end_on_demo():
    settings = Settings(notes_every_lines=3, target_language="Portuguese")
    p = Pipeline(settings, FakeASR(demo_script_text()), FakeChat(), speakers=demo_speakers())
    events = []
    p.subscribe(events.append)
    session = await p.run(demo_stream(SR, realtime=False))
    assert [ln.text for ln in session.lines] == demo_script_text()
    assert [ln.speaker for ln in session.lines] == demo_speakers()
    assert all(ln.translation.startswith("«") for ln in session.lines)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "status" and kinds[-1] == "status"
    # each line is shown first, then its translation
    first_line = kinds.index("line")
    assert kinds[first_line + 1] == "translation"
    finals = [e for e in events if e["type"] == "notes" and e.get("final")]
    assert finals and finals[-1]["notes"]["decisions"]           # "let's lock in" is a decision
    assert any("fix" in t["task"] for t in finals[-1]["notes"]["todos"])


async def test_pipeline_survives_failing_asr():
    class Boom(FakeASR):
        async def transcribe(self, *a, **k):
            raise RuntimeError("service down")

    p = Pipeline(Settings(), Boom(), FakeChat())
    events = []
    p.subscribe(events.append)
    await p.run(_aiter(chunks(np.concatenate([tone(1), silence(1)]))))
    assert any(e["type"] == "status" and e["state"] == "error" and "service down" in e["message"] for e in events)
    assert events[-1] == {"type": "status", "state": "stopped", "message": ""}


async def _aiter(xs):
    for x in xs:
        yield x
        await asyncio.sleep(0)


# ---------------------------------------------------------------- export & persistence

def sample_session():
    s = Session(title="Weekly sync", target_language="Portuguese")
    s.add_line(3.2, 5.9, "Ship on the 14th.", translation="Lançar no dia 14.", speaker="Ana")
    s.add_line(3725.5, 3727.0, "I'll fix it.", translation="Eu conserto.")
    from eco.models import Notes
    s.notes = Notes.from_dict({"summary": "Ship on the 14th.", "decisions": [{"text": "Ship 14th", "line_ids": [1]}],
                               "todos": [{"task": "Fix checkout", "owner": "Bruno", "line_ids": [2]}]})
    return s


def test_srt_and_markdown():
    s = sample_session()
    srt = to_srt(s)
    assert "1\n00:00:03,200 --> 00:00:05,900\nShip on the 14th.\nLançar no dia 14.\n" in srt
    assert "01:02:05,500 --> 01:02:07,000" in srt
    md = to_markdown(s)
    assert "# Weekly sync" in md and "- [ ] Fix checkout — **Bruno** _(lines 2)_" in md
    assert "`01:02:05` I'll fix it." in md and "> Eu conserto." in md


def test_session_roundtrip_and_docx(tmp_path):
    s = sample_session()
    s.save(tmp_path)
    loaded = Session.load(s.id[:10], tmp_path)
    assert loaded.to_dict() == s.to_dict()
    path = export(loaded, "docx", tmp_path / "out.docx")
    assert path.stat().st_size > 1000


# ---------------------------------------------------------------- interpreting & misc

async def test_interpreter_translates_into_speaker_language():
    chat = RecordingChat()
    spoken = await Interpreter(Settings(speaker_language="English"), FakeASR(["Vou mandar hoje."]), chat, FakeTTS()) \
        .say(tone(1), SR)
    assert spoken.translation == "«Vou mandar hoje.»" and len(spoken.audio) > 0
    assert "English" in chat.calls[0][0]


def test_resample_length():
    assert len(resample(np.ones(48000, np.float32), 48000, 16000)) == 16000


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("ECO_TARGET_LANGUAGE", "Japanese")
    monkeypatch.setenv("ECO_NOTES_EVERY_LINES", "9")
    monkeypatch.setenv("ECO_GLOSSARY", "Nubank, Pix")
    s = Settings.load()
    assert (s.target_language, s.notes_every_lines, s.glossary) == ("Japanese", 9, ["Nubank", "Pix"])
    assert Settings(base_url="http://192.168.0.5:8000/v1").has_key


def test_web_app_demo_flow(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import eco.models as models
    monkeypatch.setattr(models, "SESSIONS_DIR", tmp_path)
    from eco.server import create_app

    app = create_app(Settings(notes_every_lines=2), offline=True)
    with TestClient(app) as c:
        assert "Eco" in c.get("/").text
        assert c.get("/api/state").json()["has_key"] is False
        with c.websocket_connect("/ws") as ws:
            assert c.post("/api/start", json={"source": "demo"}).status_code == 200
            seen = []
            while True:
                e = ws.receive_json()
                seen.append(e["type"])
                if e["type"] == "saved":
                    sid = e["id"]
                    break
        assert seen.count("line") == len(demo_script_text())
        assert c.get("/api/sessions").json()[0]["id"] == sid
        md = c.get(f"/api/sessions/{sid}/export?fmt=md").text
        assert "# Sample meeting" in md and "Ana" in md
        assert "-->" in c.get(f"/api/sessions/{sid}/export?fmt=srt").text
        assert c.get("/api/settings").json()["api_key"] == ""


# ---------------------------------------------------------------- real HTTP clients against a mock service

async def test_openai_compat_clients_wire_format():
    import httpx
    from eco.providers import OpenAICompatASR, OpenAICompatChat, OpenAICompatTTS, wav_bytes

    seen = {}

    def handler(req: httpx.Request):
        seen[req.url.path] = req
        if req.url.path.endswith("/audio/transcriptions"):
            assert b'name="model"' in req.content and b"RIFF" in req.content
            return httpx.Response(200, json={"text": " hello there "})
        if req.url.path.endswith("/chat/completions"):
            body = json.loads(req.content)
            if "response_format" in body:
                return httpx.Response(400, json={"error": "unsupported"})  # forces the fallback
            return httpx.Response(200, json={"choices": [{"message": {"content": "olá"}}]})
        if req.url.path.endswith("/audio/speech"):
            return httpx.Response(200, content=wav_bytes(tone(0.2), SR))
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    asr = OpenAICompatASR("https://ai.example/v1/", "sk-test", "whisper-1")
    chat = OpenAICompatChat("https://ai.example/v1", "sk-test", "m")
    tts = OpenAICompatTTS("https://ai.example/v1", "sk-test", "tts-1", "alloy")
    for c in (asr, chat, tts):
        c.client = httpx.AsyncClient(transport=transport)
    assert await asr.transcribe(tone(1), SR, "en") == "hello there"
    assert await chat.complete("s", "u", json_mode=True) == "olá"
    audio, sr = await tts.speak("olá")
    assert sr == SR and len(audio) == int(0.2 * SR)
    assert seen["/v1/chat/completions"].headers["authorization"] == "Bearer sk-test"


async def test_demo_chat_gives_portuguese_and_grows_notes():
    from eco.demo import DemoChat, NOTES_PT
    p = Pipeline(Settings(notes_every_lines=3), FakeASR(demo_script_text()), DemoChat(delay=0), speakers=demo_speakers())
    session = await p.run(demo_stream(SR, realtime=False))
    assert session.lines[0].translation == "Certo, em que pé está o lançamento do app?"
    assert session.notes.summary == NOTES_PT["summary"] and len(session.notes.todos) == 3
