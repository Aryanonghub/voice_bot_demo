#!/usr/bin/env python3
"""Entry point of the voice agent (Part A), like calling-runtime/agent_runtime.py in the startup project.

    python calling-runtime/agent_runtime.py web              # live call in Chrome: http://localhost:8765
    python calling-runtime/agent_runtime.py console          # live call in the terminal (mic + speakers)
    python calling-runtime/agent_runtime.py download-files   # one-time: Smart Turn (+ optional LiveKit) models
    (web / console accept --nlu --stt --tts; web also --port)

web: the page streams the microphone (16 kHz, 16-bit, getUserMedia with echoCancellation) over a
websocket; each 20 ms frame goes into the same VoiceSession the harness uses, and the agent's 20 ms
frames stream back and play in the page.
Hosting it for others (all optional, environment variables): HOST, PORT, DEMO_CODE (the link
/?code=... may use the server's API keys; everyone else enters their own in the page), MAX_CALLS (at
once), MAX_CALL_S (length), MAX_CALLS_PER_DAY (on the server's keys; UTC day, resets on restart),
SAVE_CALLS=0 (no recordings or transcripts).
The browser's echo cancellation means laptop speakers work
and you can still interrupt (console needs headphones for that).
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import datetime as dt
import hmac
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent                  # calling-runtime/
sys.path.insert(0, str(HERE))

from runtime.voice.pcm import FRAME, FRAME_S, to_wav_bytes  # noqa: E402
from runtime.voice.session import VoiceSession  # noqa: E402
from runtime.providers.stt import STT, STTError  # noqa: E402
from runtime.providers.tts import TTS  # noqa: E402
from runtime.config import load_config  # noqa: E402
from runtime.call.pipeline import make_nlu, new_call  # noqa: E402
from runtime.nlu.llm import LLMError  # noqa: E402

# What the page's settings panel can choose, per call.
OPTIONS = {
    "turn": {"smart_turn": "Smart Turn v3 (Pipecat, audio model)",
             "livekit": "LiveKit turn detector (text model, testing only)",
             "word_list": "Word list only (no model)"},
    "vad": {"silero": "Silero VAD", "webrtc": "webrtcvad"},
    "nlu": {"chain": "Chain: OpenAI → Groq → Gemini", "groq": "Groq gpt-oss-20b only", "gemini": "Gemini Flash-Lite only",
            "rules": "Rules only (offline, no LLM)"},
    "stt": {"deepgram": "Deepgram nova-3 streaming", "groq": "Groq Whisper", "mlx": "mlx-whisper (offline)"},
    "tts": {"edge": "edge-tts neural voices", "say": "macOS say (offline)"},
}


def _cached(app, kind: str, name: str, build):
    """STT/TTS/LLM clients are built once per choice and reused across calls."""
    key = (kind, name)
    if key not in app["cache"]:
        app["cache"][key] = build()
    return app["cache"][key]


def _picked(app, query, kind: str) -> str:
    default = app["default_nlu"] if kind == "nlu" else app["cfg"].settings["audio"][kind]["provider"]
    return query.get(kind) if query.get(kind) in OPTIONS[kind] else default


def _call_settings(app, query, keys: dict) -> tuple:
    """Per-call config from the page's choices (falls back to config/settings.yaml)."""
    cfg = app["cfg"]
    a = copy.deepcopy(cfg.settings["audio"])
    pick = {k: (query.get(k) if query.get(k) in OPTIONS[k] else None) for k in OPTIONS}
    if pick["turn"]:
        a["turn_model"] = pick["turn"]
    if pick["vad"]:
        a["vad"]["engine"] = pick["vad"]
    nlu_name, stt_name, tts_name = (_picked(app, query, k) for k in ("nlu", "stt", "tts"))
    if keys:    # the visitor's own: clients for this call only, never cached, never falling back to ours
        a["stt"]["api_keys"] = keys
        nlu_cfg = dataclasses.replace(cfg, settings={**cfg.settings, "nlu": {**cfg.settings["nlu"], "api_keys": keys}})
        nlu, stt = make_nlu(nlu_cfg, nlu_name), STT(a["stt"], stt_name)
    else:
        nlu = _cached(app, "nlu", nlu_name, lambda: make_nlu(cfg, nlu_name))
        stt = _cached(app, "stt", stt_name, lambda: STT(a["stt"], stt_name))
    tts = _cached(app, "tts", tts_name, lambda: TTS(a["tts"], tts_name))
    chosen = {"turn": a.get("turn_model", "smart_turn"),
              "vad": a["vad"]["engine"], "nlu": nlu_name, "stt": stt_name, "tts": tts_name}
    return a, nlu, stt, tts, chosen


def event_line(e: dict) -> dict | None:
    """Session event → a transcript line for the page (None = not shown)."""
    t = e["t"]
    match e["type"]:
        case "agent_says":
            return {"t": t, "who": "agent", "text": e["text"]}
        case "holding_line":
            return {"t": t, "who": "agent", "text": e["text"], "note": "holding line"}
        case "caller_said":
            note = "interrupted the agent" if e.get("handled_as") == "barge_in" else ""
            return {"t": t, "who": "you", "text": e["heard"], "note": note,
                    "timing": f"STT {e['stt_ms']} ms" + (f", LLM {e['nlu_ms']} ms" if e.get("nlu_ms") is not None else "")}
        case "backchannel_ignored" | "backchannel_heard":
            return {"t": t, "who": "system", "text": f"heard {e.get('heard') or e.get('partial')!r}: backchannel, agent kept talking"}
        case "barge_in":
            return {"t": t, "who": "system", "text": "agent stopped talking (you interrupted)"}
        case "echo_ignored":
            return {"t": t, "who": "system", "text": f"ignored the agent's own echo {e['heard']!r}"}
        case "noise_ignored":
            return None
        case "caller_silent":
            return {"t": t, "who": "system", "text": f"you were silent for {e['seconds']:g} s"}
        case "error" | "warning":
            return {"t": t, "who": "system", "text": f"{e['type']}: {e.get('error') or e.get('warning')}"}
    return None


@web.middleware
async def remember_code(request: web.Request, handler) -> web.StreamResponse:
    """/?code=<DEMO_CODE> is remembered in a cookie: that visitor may use the server's own API keys."""
    code = request.app["demo_code"]
    if code and request.path == "/" and _same(request.query.get("code"), code):
        resp = web.HTTPFound("/")
        resp.set_cookie("demo_code", code, max_age=7 * 86400, httponly=True, samesite="Lax",
                        secure=request.headers.get("X-Forwarded-Proto", request.scheme) == "https")
        return resp
    return await handler(request)


def _same(value: str | None, code: str) -> bool:
    return hmac.compare_digest((value or "").encode(), code.encode())


def may_use_server_keys(request: web.Request) -> bool:
    app = request.app
    return _same(request.cookies.get("demo_code"), app["demo_code"]) if app["demo_code"] else not app["public"]


# How to test a visitor's key before the call: (url, auth headers, statuses that mean "bad key").
KEY_CHECKS = {
    "OPENAI_API_KEY": ("https://api.openai.com/v1/models", lambda k: {"Authorization": f"Bearer {k}"}, (401,)),
    "DEEPGRAM_API_KEY": ("https://api.deepgram.com/v1/auth/token", lambda k: {"Authorization": f"Token {k}"}, (401,)),
    "GROQ_API_KEY": ("https://api.groq.com/openai/v1/models", lambda k: {"Authorization": f"Bearer {k}"}, (401,)),
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/models", lambda k: {"x-goog-api-key": k}, (400, 401, 403)),
}


class Refused(Exception):
    """The call can't start; the message is shown to the visitor."""


def parse_keys(raw: object) -> dict:
    """The visitor's own keys from the page's start message ({} = none given)."""
    keys = {}
    for name, value in (raw.items() if isinstance(raw, dict) else ()):
        value = value.strip() if isinstance(value, str) else ""
        if name in KEY_CHECKS and value:
            if not re.fullmatch(r"[A-Za-z0-9_.\-]{10,300}", value):
                raise Refused(f"That {name} doesn't look like an API key.")
            keys[name] = value
    return keys


async def check_keys(keys: dict, nlu_name: str, stt_name: str) -> None:
    if stt_name in ("deepgram", "groq") and not keys.keys() & {"DEEPGRAM_API_KEY", "GROQ_API_KEY"}:
        raise Refused("Add a Deepgram (or Groq) key for speech-to-text.")
    if nlu_name != "rules" and not keys.keys() & {"OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"}:
        raise Refused("Add an OpenAI, Groq or Gemini key for the LLM.")

    async def rejected(http: ClientSession, name: str) -> bool:
        url, headers, bad = KEY_CHECKS[name]
        try:
            async with http.get(url, headers=headers(keys[name])) as r:
                return r.status in bad
        except (ClientError, asyncio.TimeoutError):
            return False                    # can't tell: let the call try

    async with ClientSession(timeout=ClientTimeout(total=5)) as http:
        results = await asyncio.gather(*(rejected(http, n) for n in keys))
    wrong = [n for n, r in zip(keys, results) if r]
    if wrong:
        raise Refused("Key rejected by the provider: " + ", ".join(wrong))


async def ws_call(request: web.Request) -> web.WebSocketResponse:
    """One call per websocket. The first message is {"type": "start", "keys": {...}}: with keys, the call
    runs only on them; without, on the server's keys if this visitor may use them (MAX_CALLS_PER_DAY)."""
    active, counted = request.app["active"], False
    ws = web.WebSocketResponse(max_msg_size=0, heartbeat=20)
    await ws.prepare(request)
    try:
        try:
            first = await ws.receive_json(timeout=10)
        except (TypeError, ValueError, asyncio.TimeoutError):
            raise Refused("The call didn't start properly. Reload the page and try again.") from None
        keys = parse_keys(first.get("keys") if isinstance(first, dict) else None)
        _take_line(request, own_keys=bool(keys))
        counted = True
        await _run_call(request, ws, keys)
    except Refused as e:
        if not ws.closed:
            await ws.send_json({"type": "refused", "text": str(e)})
            await ws.close()
    finally:
        if counted:
            active["calls"] -= 1
    return ws


def _take_line(request: web.Request, own_keys: bool) -> None:
    app, active = request.app, request.app["active"]
    if not own_keys and not may_use_server_keys(request):
        raise Refused("Enter your own API keys to start a call.")
    if app["max_calls"] and active["calls"] >= app["max_calls"]:
        raise Refused("All demo lines are busy. Please try again in a few minutes.")
    if not own_keys:
        today = dt.datetime.now(dt.timezone.utc).date()
        if active["day"] != today:
            active.update(day=today, today=0)
        if app["max_calls_per_day"] and active["today"] >= app["max_calls_per_day"]:
            raise Refused("The demo has reached its call limit for today. You can still use your own API keys.")
        active["today"] += 1
    active["calls"] += 1


async def _run_call(request: web.Request, ws: web.WebSocketResponse, keys: dict) -> None:
    app = request.app
    save = app["save_calls"] and not keys      # never keep anything from a visitor's own-key call
    cfg = app["cfg"]
    loop = asyncio.get_running_loop()
    await ws.send_json({"type": "status", "text": "preparing…"})
    if keys:
        await check_keys(keys, _picked(app, request.query, "nlu"), _picked(app, request.query, "stt"))
    try:
        audio_cfg, nlu, stt, tts, chosen = await loop.run_in_executor(None, _call_settings, app, request.query, keys)
    except (LLMError, STTError) as e:       # e.g. "Groq only" chosen without a Groq key
        raise Refused(str(e)) from e
    call_id = f"live-web-{cfg.customer.call_date.isoformat()}T{dt.datetime.now().strftime('%H-%M-%S')}-{uuid.uuid4().hex[:4]}"
    agent = new_call(cfg, call_id, nlu=nlu)
    session = VoiceSession(agent, stt, tts, audio_cfg, cfg.settings["timing"])
    await loop.run_in_executor(None, session.prepare)
    session.start()
    used = {"turn": session.turns.label if session.turns.available else f"word list only, {session.vad.end_silence * 20} ms silence ({session.turns.error})",
            "vad": "Silero VAD" if session.vad.engine == "silero" else "webrtcvad",
            "nlu": OPTIONS["nlu"][chosen["nlu"]], "stt": stt.label, "tts": tts.label}
    await ws.send_json({"type": "status", "text": "on the call", "used": used})

    rec_in: list[np.ndarray] = []
    rec_out: list[np.ndarray] = []
    pending = np.zeros(0, dtype=np.int16)
    closed = asyncio.Event()

    async def speaker() -> None:
        """Every 20 ms: one agent frame to the browser, plus any new transcript lines."""
        shown, n, t0 = 0, 0, time.perf_counter()
        while not closed.is_set():
            n += 1
            await asyncio.sleep(max(0.0, t0 + n * FRAME_S - time.perf_counter()))
            frame = session.pull_frame()
            rec_out.append(frame)
            try:
                await ws.send_bytes(frame.tobytes())
                while shown < len(session.events):
                    line = event_line(session.events[shown])
                    shown += 1
                    if line:
                        await ws.send_json({"type": "line", **line})
                if app["max_call_s"] and n * FRAME_S > app["max_call_s"]:
                    await ws.send_json({"type": "line", "who": "system", "text": "demo time limit reached"})
                    closed.set()
                if session.done:
                    await asyncio.sleep(0.6)
                    closed.set()
            except ConnectionResetError:
                closed.set()

    task = asyncio.create_task(speaker())
    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                pending = np.concatenate([pending, np.frombuffer(msg.data, dtype=np.int16)])
                while len(pending) >= FRAME:
                    frame, pending = pending[:FRAME], pending[FRAME:]
                    rec_in.append(frame)
                    session.push_frame(frame)
            elif msg.type == WSMsgType.TEXT and json.loads(msg.data).get("type") == "hangup":
                break
            if closed.is_set():
                break
    finally:
        closed.set()
        await task
        session.stop()
        outcome = agent.end_call()
        runs = Path(app["runs_dir"])
        if save:
            runs.mkdir(parents=True, exist_ok=True)
            (runs / f"{call_id}.json").write_text(json.dumps({"outcome": outcome, "settings": chosen, "events": session.events}, indent=2,
                                                             ensure_ascii=False, default=str), encoding="utf-8")
        if save and rec_in and rec_out:
            k = min(len(rec_in), len(rec_out))
            stereo = np.stack([np.concatenate(rec_in[:k]), np.concatenate(rec_out[:k])], axis=1).reshape(-1)
            (runs / f"{call_id}.wav").write_bytes(to_wav_bytes(stereo, channels=2))
        if not ws.closed:
            await ws.send_json({"type": "outcome", "outcome": outcome, "saved": f"runs/{call_id}.json" if save else None})
            await ws.close()
        if save:
            print(json.dumps(outcome, ensure_ascii=False), flush=True)


async def index(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(HERE / "web" / "index.html")


async def healthz(_request: web.Request) -> web.Response:
    return web.Response(text="ok")


async def options(request: web.Request) -> web.Response:
    a = request.app["cfg"].settings["audio"]
    defaults = {"turn": a.get("turn_model", "smart_turn"),
                "vad": a["vad"]["engine"], "nlu": request.app["default_nlu"],
                "stt": a["stt"]["provider"], "tts": a["tts"]["provider"]}
    return web.json_response({"options": OPTIONS, "defaults": defaults,
                              "need_keys": not may_use_server_keys(request)})


def serve_web(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="agent_runtime.py web")
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "rules"])
    ap.add_argument("--stt", choices=["deepgram", "groq", "mlx", "whisper"])
    ap.add_argument("--tts", choices=["edge", "say"])
    load_dotenv()
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args(argv)

    cfg = load_config()
    a = cfg.settings["audio"]
    app = web.Application(middlewares=[remember_code])
    app["demo_code"] = os.environ.get("DEMO_CODE", "")
    app["public"] = args.host not in ("127.0.0.1", "localhost", "::1")
    app["max_calls"] = int(os.environ.get("MAX_CALLS", 0))        # 0 = no limit
    app["max_call_s"] = int(os.environ.get("MAX_CALL_S", 0))
    app["save_calls"] = os.environ.get("SAVE_CALLS", "1") != "0"
    app["max_calls_per_day"] = int(os.environ.get("MAX_CALLS_PER_DAY", 0))
    app["active"] = {"calls": 0, "day": None, "today": 0}
    if sys.platform != "darwin":                                  # these two only run on a Mac
        OPTIONS["stt"].pop("mlx", None)
        OPTIONS["tts"].pop("say", None)
    app["cfg"] = cfg
    app["cache"] = {}
    if args.stt:
        a["stt"]["provider"] = args.stt
    if args.tts:
        a["tts"]["provider"] = args.tts
    provider = args.nlu or cfg.settings["nlu"]["provider"]
    app["default_nlu"] = provider
    app["runs_dir"] = args.runs_dir
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_call)
    app.router.add_get("/options", options)
    app.router.add_get("/healthz", healthz)
    print("Settings are chosen per call in the page (defaults from config/settings.yaml).")
    print(f"Open http://localhost:{args.port} in Chrome (localhost is allowed to use the microphone).")
    web.run_app(app, host=args.host, port=args.port, print=None)


def download_files() -> None:
    from runtime.turns.smart_turn import SmartTurn
    st = SmartTurn({})
    print("Smart Turn v3:", "ready" if st.available else f"unavailable ({st.error})")
    try:
        import runpy
        runpy.run_module("runtime.turns.livekit_turn", run_name="__main__")     # optional comparison model
    except Exception as e:
        print("LiveKit turn detector (optional):", f"not downloaded ({type(e).__name__}: {e})")


def main() -> None:
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ("web", sys.argv[1:])
    if cmd == "web":
        serve_web(rest)
    elif cmd == "console":
        from runtime.voice import console
        sys.argv = ["agent_runtime.py console", *rest]
        sys.exit(console.main())
    elif cmd == "download-files":
        download_files()
    else:
        sys.exit(f"unknown command {cmd!r}: use web | console | download-files")


if __name__ == "__main__":
    main()
