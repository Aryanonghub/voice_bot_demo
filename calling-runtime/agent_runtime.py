#!/usr/bin/env python3
"""Entry point of the voice agent (Part A), like calling-runtime/agent_runtime.py in the startup project.

    python calling-runtime/agent_runtime.py web              # live call in Chrome: http://localhost:8765
    python calling-runtime/agent_runtime.py console          # live call in the terminal (mic + speakers)
    python calling-runtime/agent_runtime.py download-files   # one-time: Smart Turn (+ optional LiveKit) models
    (web / console accept --nlu --stt --tts; web also --port)

web: the page streams the microphone (16 kHz, 16-bit, getUserMedia with echoCancellation) over a
websocket; each 20 ms frame goes into the same VoiceSession the harness uses, and the agent's 20 ms
frames stream back and play in the page. The browser's echo cancellation means laptop speakers work
and you can still interrupt (console needs headphones for that).
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent                  # calling-runtime/
sys.path.insert(0, str(HERE))

from runtime.voice.pcm import FRAME, FRAME_S, to_wav_bytes  # noqa: E402
from runtime.voice.session import VoiceSession  # noqa: E402
from runtime.providers.stt import STT  # noqa: E402
from runtime.providers.tts import TTS  # noqa: E402
from runtime.config import load_config  # noqa: E402
from runtime.call.pipeline import make_nlu, new_call  # noqa: E402

# What the page's settings panel can choose, per call.
OPTIONS = {
    "turn": {"smart_turn": "Smart Turn v3 (Pipecat, audio model)",
             "livekit": "LiveKit turn detector (text model, testing only)",
             "word_list": "Word list only (no model)"},
    "vad": {"silero": "Silero VAD", "webrtc": "webrtcvad"},
    "nlu": {"chain": "Chain: Groq → Gemini", "groq": "Groq gpt-oss-20b only", "gemini": "Gemini Flash-Lite only",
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


def _call_settings(app, query) -> tuple:
    """Per-call config from the page's choices (falls back to config/settings.yaml)."""
    cfg = app["cfg"]
    a = copy.deepcopy(cfg.settings["audio"])
    pick = {k: (query.get(k) if query.get(k) in OPTIONS[k] else None) for k in OPTIONS}
    if pick["turn"]:
        a["turn_model"] = pick["turn"]
    if pick["vad"]:
        a["vad"]["engine"] = pick["vad"]
    nlu_name = pick["nlu"] or app["default_nlu"]
    stt_name = pick["stt"] or a["stt"]["provider"]
    tts_name = pick["tts"] or a["tts"]["provider"]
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


async def ws_call(request: web.Request) -> web.WebSocketResponse:
    app = request.app
    ws = web.WebSocketResponse(max_msg_size=0)
    await ws.prepare(request)
    cfg = app["cfg"]
    loop = asyncio.get_running_loop()
    await ws.send_json({"type": "status", "text": "preparing…"})
    audio_cfg, nlu, stt, tts, chosen = await loop.run_in_executor(None, _call_settings, app, request.query)
    call_id = f"live-web-{cfg.customer.call_date.isoformat()}T{dt.datetime.now().strftime('%H-%M-%S')}"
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
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{call_id}.json").write_text(json.dumps({"outcome": outcome, "settings": chosen, "events": session.events}, indent=2,
                                                         ensure_ascii=False, default=str), encoding="utf-8")
        if rec_in and rec_out:
            k = min(len(rec_in), len(rec_out))
            stereo = np.stack([np.concatenate(rec_in[:k]), np.concatenate(rec_out[:k])], axis=1).reshape(-1)
            (runs / f"{call_id}.wav").write_bytes(to_wav_bytes(stereo, channels=2))
        if not ws.closed:
            await ws.send_json({"type": "outcome", "outcome": outcome, "saved": f"runs/{call_id}.json"})
            await ws.close()
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
    return ws


async def index(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(HERE / "web" / "index.html")


async def options(request: web.Request) -> web.Response:
    a = request.app["cfg"].settings["audio"]
    defaults = {"turn": a.get("turn_model", "smart_turn"),
                "vad": a["vad"]["engine"], "nlu": request.app["default_nlu"],
                "stt": a["stt"]["provider"], "tts": a["tts"]["provider"]}
    return web.json_response({"options": OPTIONS, "defaults": defaults})


def serve_web(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="agent_runtime.py web")
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "rules"])
    ap.add_argument("--stt", choices=["deepgram", "groq", "mlx", "whisper"])
    ap.add_argument("--tts", choices=["edge", "say"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args(argv)

    load_dotenv()
    cfg = load_config()
    a = cfg.settings["audio"]
    app = web.Application()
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
    print("Settings are chosen per call in the page (defaults from config/settings.yaml).")
    print(f"Open http://localhost:{args.port} in Chrome (localhost is allowed to use the microphone).")
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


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
