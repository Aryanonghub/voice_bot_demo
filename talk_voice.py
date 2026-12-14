#!/usr/bin/env python3
"""Talk to the agent with your microphone and speakers (the same VoiceSession the audio harness uses).

    python talk_voice.py                     # Deepgram STT + Gemini + edge-tts, from config/settings.yaml
    python talk_voice.py --nlu rules --stt mlx --tts say         # fully offline

Use headphones: there is no echo cancellation, so with speakers the agent hears itself and
treats its own voice as a barge-in. On laptop speakers, pass --speakers: the mic is muted while the
agent talks (no echo, but also no interrupting it). Ctrl-C hangs up. The outcome JSON is printed at the end and
saved, with a stereo recording (you left, agent right), under runs/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv

from agent.audio.pcm import FRAME, RATE, to_wav_bytes
from agent.audio.session import VoiceSession
from agent.audio.stt import STT
from agent.audio.tts import TTS
from agent.config import load_config
from agent.pipeline import make_nlu, new_call


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "anthropic", "rules"])
    ap.add_argument("--stt", choices=["deepgram", "groq", "mlx", "whisper", "sarvam"])
    ap.add_argument("--tts", choices=["edge", "say", "sarvam"])
    ap.add_argument("--speakers", action="store_true",
                    help="no headphones: ignore the mic while the agent is talking (disables barge-in)")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config()
    a = cfg.settings["audio"]
    stt, tts = STT(a["stt"], args.stt), TTS(a["tts"], args.tts)
    call_id = f"live-{cfg.customer.call_date.isoformat()}T{dt.datetime.now().strftime('%H-%M-%S')}"
    agent = new_call(cfg, call_id, nlu=make_nlu(cfg, args.nlu))
    session = VoiceSession(agent, stt, tts, a, cfg.settings["timing"])
    print(f"STT: {stt.label}\nTTS: {tts.label}\nPreparing…", file=sys.stderr)
    session.prepare()

    last_out = [0.0]
    rec_in: list[np.ndarray] = []
    rec_out: list[np.ndarray] = []

    def callback(indata, outdata, frames, time_info, status):
        mic = indata[:, 0].copy()
        out = session.pull_frame()
        if out.any():
            last_out[0] = time.monotonic()
        if args.speakers and (session.speaking or time.monotonic() - last_out[0] < 0.6):
            # half-duplex: mute the mic while the agent talks and for 0.6 s after (the speaker is still
            # playing buffered audio, and the room echoes)
            mic = np.zeros_like(mic)
        outdata[:, 0] = out
        rec_in.append(mic)
        rec_out.append(out)
        session.push_frame(mic)

    shown = 0

    def printer():
        nonlocal shown
        while not stop.is_set():
            while shown < len(session.events):
                e = session.events[shown]
                shown += 1
                if e["type"] == "agent_says":
                    print(f"[{e['t']:6.1f}s] AGENT : {e['text']}")
                elif e["type"] == "holding_line":
                    print(f"[{e['t']:6.1f}s] AGENT : {e['text']}   (holding line)")
                elif e["type"] in ("caller_said", "backchannel_ignored"):
                    tag = {"backchannel_ignored": "  (backchannel, ignored)"}.get(e["type"], "")
                    print(f"[{e['t']:6.1f}s] YOU   : {e['heard']}{tag}   "
                          f"[stt {e['stt_ms']} ms{', nlu ' + str(e.get('nlu_ms')) + ' ms' if e.get('nlu_ms') is not None else ''}]")
                elif e["type"] == "echo_ignored":
                    print(f"[{e['t']:6.1f}s] ----- ignored own echo: {e['heard']!r}")
                elif e["type"] == "barge_in":
                    print(f"[{e['t']:6.1f}s] ----- agent stopped: {e['why']}")
                elif e["type"] == "error":
                    print(f"[{e['t']:6.1f}s] ERROR {e['error']}")
            time.sleep(0.05)

    stop = threading.Event()
    threading.Thread(target=printer, daemon=True).start()
    session.start()
    try:
        with sd.Stream(samplerate=RATE, blocksize=FRAME, channels=1, dtype="int16", latency="low", callback=callback):
            print("On the call. Speak after the agent; Ctrl-C to hang up.\n", file=sys.stderr)
            while not session.done:
                time.sleep(0.1)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    stop.set()
    session.stop()
    outcome = agent.end_call()
    time.sleep(0.1)
    print(json.dumps(outcome, indent=2, ensure_ascii=False))
    runs = Path(args.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{call_id}.json").write_text(json.dumps({"outcome": outcome, "events": session.events}, indent=2,
                                                     ensure_ascii=False, default=str), encoding="utf-8")
    if rec_in:
        stereo = np.stack([np.concatenate(rec_in), np.concatenate(rec_out)], axis=1).reshape(-1)
        (runs / f"{call_id}.wav").write_bytes(to_wav_bytes(stereo, channels=2))
    print(f"saved runs/{call_id}.json and .wav", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
