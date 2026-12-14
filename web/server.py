#!/usr/bin/env python3
"""Talk to the agent from a browser tab: the browser's echo cancellation lets you use laptop speakers
and still interrupt the agent (the terminal version needs headphones for that).

    python web/server.py                 # then open http://localhost:8765 in Chrome
    python web/server.py --nlu rules     # same flags as talk_voice.py

The page streams the microphone (16 kHz, 16-bit, getUserMedia with echoCancellation) over a
websocket; each 20 ms frame goes into the same VoiceSession the harness and talk_voice.py use, and
the agent's 20 ms frames stream back and play in the page. Nothing here changes how the agent
behaves; it only replaces the terminal's sound card with the browser's.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.audio.pcm import FRAME, FRAME_S, to_wav_bytes  # noqa: E402
from agent.audio.session import VoiceSession  # noqa: E402
from agent.audio.stt import STT  # noqa: E402
from agent.audio.tts import TTS  # noqa: E402
from agent.config import load_config  # noqa: E402
from agent.pipeline import make_nlu, new_call  # noqa: E402

HERE = Path(__file__).resolve().parent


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
    cfg, stt, tts = app["cfg"], app["stt"], app["tts"]
    call_id = f"live-web-{cfg.customer.call_date.isoformat()}T{dt.datetime.now().strftime('%H-%M-%S')}"
    agent = new_call(cfg, call_id, nlu=app["nlu"])
    session = VoiceSession(agent, stt, tts, cfg.settings["audio"], cfg.settings["timing"])
    loop = asyncio.get_running_loop()
    await ws.send_json({"type": "status", "text": "preparing…"})
    await loop.run_in_executor(None, session.prepare)
    session.start()
    await ws.send_json({"type": "status", "text": "on the call", "stt": stt.label, "tts": tts.label,
                        "nlu": app["nlu_label"]})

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
        (runs / f"{call_id}.json").write_text(json.dumps({"outcome": outcome, "events": session.events}, indent=2,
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
    return web.FileResponse(HERE / "index.html")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "anthropic", "rules"])
    ap.add_argument("--stt", choices=["deepgram", "groq", "mlx", "whisper", "sarvam"])
    ap.add_argument("--tts", choices=["edge", "say", "sarvam"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config()
    a = cfg.settings["audio"]
    app = web.Application()
    app["cfg"] = cfg
    app["stt"], app["tts"] = STT(a["stt"], args.stt), TTS(a["tts"], args.tts)
    provider = args.nlu or cfg.settings["nlu"]["provider"]
    app["nlu"] = make_nlu(cfg, provider)
    n = cfg.settings["nlu"]
    app["nlu_label"] = {"gemini": n["gemini_model"], "anthropic": n["model"], "groq": n.get("groq_model"),
                        "chain": f"{n.get('groq_model')} (Groq) → {n['gemini_model']}"}.get(provider, "rules (offline)")
    app["runs_dir"] = args.runs_dir
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_call)
    print(f"STT: {app['stt'].label}\nTTS: {app['tts'].label}\nLLM: {app['nlu_label']}")
    print(f"Open http://localhost:{args.port} in Chrome (localhost is allowed to use the microphone).")
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
