"""Audio mode (Section 7.4): caller lines are synthesised (edge-tts, a natural Hindi male voice) and streamed, 20 ms at a time in
real time, into the agent's audio input (VoiceSession.push_frame); the agent's audio output
(pull_frame) is recorded on the same clock. All timing numbers are measured on those two tracks.

  * end of caller audio  = last frame of the caller clip (clips are trimmed to the speech itself)
  * first agent audio    = first agent frame louder than audio.speech_dbfs (-40 dBFS) after that
  * turn latency         = first agent audio - end of caller audio (a holding line counts as audio)
  * dead air             = longest run of agent silence between the end of a caller turn and the
                           end of the agent's reply to it (reply end = agent goes quiet after the
                           session has queued the whole reply)
  * barge-in stop time   = caller clip start → agent quiet for ≥ 300 ms

The scripted caller is polite: an after_agent line starts 0.6 s after the agent has finished and
has nothing more queued (VoiceSession.idle, a test hook), like a person waiting for an answer.
during_agent lines start 1.0 s after the agent's next reply becomes audible (Section 7.1).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from runtime.voice.pcm import FRAME, FRAME_S, dbfs, frames, from_wav_bytes, silence, to_wav_bytes, trim
from runtime.voice.session import VoiceSession
from runtime.turns.turn_taking import is_backchannel
from runtime.providers.tts import EdgeTTS, SayTTS, TTSError
from runtime.config import Config
from runtime.call.pipeline import new_call

from harness.scoring.checks import check_expected
from harness.scenario import Scenario
from harness.judge import judge_unknown, split_expected
from harness.scoring.violations import ALIASES, CHECKS, find_violations

AFTER_AGENT_GAP_S = 0.6
DURING_AGENT_OFFSET_S = 1.0
WAIT_CAP_S = 15.0
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


class CallerVoice:
    """Harness-side TTS for the scripted caller, cached on disk by (voice, text).

    edge-tts reads both Roman Hinglish and Devanagari; macOS `say` (Rishi / Lekha) if it is unreachable.
    """

    def __init__(self, voice: str, cache_dir: Path):
        self.voice = voice
        self.say = SayTTS({})
        try:
            self.edge = EdgeTTS({})
        except TTSError:
            self.edge = None
        self.cache = cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)

    def clip(self, text: str) -> np.ndarray:
        key = hashlib.sha1(f"{self.voice}|{text}".encode()).hexdigest()[:16]
        path = self.cache / f"{key}.wav"
        if path.exists():
            return from_wav_bytes(path.read_bytes())
        try:
            if self.edge is None:
                raise TTSError("edge-tts not installed")
            audio = self.edge.synth(text, voice=self.voice)
        except TTSError:
            audio = self.say.synth(text, voice="Lekha" if _DEVANAGARI.search(text) else "Rishi")
            path = self.cache / f"{key}-say.wav"     # don't let a fallback clip shadow the real voice later
        audio = trim(audio)
        path.write_bytes(to_wav_bytes(audio))
        return audio


def _live(e: dict) -> None:
    """Print the call as it happens (audio mode runs in real time, ~1 min per scenario)."""
    t, k = e["t"], e["type"]
    line = {"agent_says": lambda: f"agent : {e['text']}",
            "holding_line": lambda: f"agent : {e['text']}   (filler)",
            "caller_said": lambda: f"caller: {e['heard']}" + ("   (interrupted)" if e.get("handled_as") == "barge_in" else ""),
            "backchannel_ignored": lambda: f"caller: {e['heard']}   (backchannel, agent kept talking)",
            "barge_in": lambda: "        -- agent stopped talking",
            "caller_silent": lambda: f"caller: (silent {e['seconds']:g} s)",
            "call_reopened": lambda: "        -- caller spoke after goodbye: call re-opened"}.get(k)
    if line:
        from harness import ui
        text = line()
        if len(text) > 92:
            text = text[:89] + "…"
        print(f"           {ui.dim(f'{t:5.1f}s')}  {text}", flush=True)


def run_audio(scn: Scenario, cfg: Config, nlu, stt, tts, runs_dir: Path, live: bool = False) -> dict:
    a_cfg = cfg.settings["audio"]
    stamp = dt.datetime.now().strftime("%H-%M-%S")
    call_id = f"{scn.id}-audio-{cfg.customer.call_date.isoformat()}T{stamp}"
    agent = new_call(cfg, call_id, inject=scn.inject, nlu=nlu)
    usage_before = dict(getattr(nlu, "usage", {}) or {})
    base = {"stt_s": stt.audio_s, "chars": tts.chars, "hits": tts.hits, "misses": tts.misses}
    voice = CallerVoice(a_cfg["caller_voice"], runs_dir / "caller_tts_cache")
    clips = [voice.clip(t.say) if t.timing != "silence" else None for t in scn.turns]

    session = VoiceSession(agent, stt, tts, a_cfg, cfg.settings["timing"], inject=scn.inject)
    if live:
        session.on_event = _live
    session.prepare()
    n = 0
    session.clock = lambda: n * FRAME_S          # line time = frames ticked
    loud_thr = a_cfg.get("speech_dbfs", -40)

    caller_rec: list[np.ndarray] = []
    agent_rec: list[np.ndarray] = []
    agent_loud: list[bool] = []
    played: list[dict] = []           # caller clips as played: turn index, start/end frame
    ti = 0                            # next caller turn
    cur: list[np.ndarray] = []        # frames of the clip being played
    cur_info: dict | None = None
    wait_since = 0                    # frame when we started waiting for the current turn
    last_caller_end = 0
    onset_after_caller: int | None = None
    silent_until: int | None = None
    hangup_at: int | None = None
    last_loud = 0

    session.start()
    t_wall0 = time.perf_counter()
    while True:
        # real-time pacing: frame n is due at t_wall0 + n * 20 ms
        delay = t_wall0 + n * FRAME_S - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

        a = session.pull_frame()
        loud = dbfs(a) > loud_thr
        if loud and onset_after_caller is None and n >= last_caller_end:
            onset_after_caller = n
        if loud:
            last_loud = n

        # ---- the scripted caller decides what to send this frame
        c = silence()
        if cur:
            c = cur.pop(0)
            if not cur:
                cur_info["end"] = n + 1
                last_caller_end = n + 1
                onset_after_caller = None
                played.append(cur_info)
                cur_info = None
                wait_since = n + 1
        elif silent_until is not None:
            if n >= silent_until:
                silent_until = None
                ti += 1
                wait_since = n
        elif ti < len(scn.turns) and not session.done:
            turn = scn.turns[ti]
            waited = (n - wait_since) * FRAME_S
            quiet = (n - last_loud) * FRAME_S
            if turn.timing == "during_agent":
                go = (onset_after_caller is not None and n >= onset_after_caller + DURING_AGENT_OFFSET_S / FRAME_S) \
                     or waited > WAIT_CAP_S
            else:
                # wait for the agent to finish; if it is stuck (busy but silent) give up after 8 s of quiet
                go = n > last_caller_end and ((session.idle and quiet >= AFTER_AGENT_GAP_S) or quiet >= 8.0)
            if go:
                if turn.timing == "silence":
                    silent_until = n + int(turn.silence_s / FRAME_S)
                    played.append({"turn": ti, "say": "", "timing": "silence", "start": n, "end": silent_until})
                else:
                    cur = frames(clips[ti])
                    cur_info = {"turn": ti, "say": turn.say, "timing": turn.timing, "start": n,
                                "agent_was_speaking": session.speaking}
                    ti += 1
                    c = cur.pop(0)
        # ---- when to hang up
        if hangup_at is None and not cur and silent_until is None:
            if session.done:
                hangup_at = n + int(0.5 / FRAME_S)
            elif ti >= len(scn.turns) and session.idle and (n - last_loud) * FRAME_S > 1.5:
                # A script that ends in silence keeps the line open: the agent should reprompt and close
                # by itself (rule 7). Otherwise the caller hangs up once the agent is done talking.
                ends_silent = bool(scn.turns) and scn.turns[-1].timing == "silence"
                cap = 2 * cfg.settings["timing"]["reprompt_after_silence_s"] + 2
                if not ends_silent or (n - last_loud) * FRAME_S > cap:
                    hangup_at = n
        if hangup_at is not None and n >= hangup_at:
            break
        if n * FRAME_S > 300:      # 5-minute safety cap
            session.log("error", error="call exceeded 5 minutes; harness hung up")
            break

        caller_rec.append(c)
        agent_rec.append(a)
        agent_loud.append(loud)
        session.push_frame(c)
        n += 1

    session.stop()
    outcome = agent.end_call()
    return _score(scn, cfg, agent, session, outcome, played, caller_rec, agent_rec, agent_loud, n,
                  usage_before, nlu, stt, tts, base, call_id, runs_dir)


def _quiet_from(loud: list[bool], start: int, need: int) -> int | None:
    """First frame ≥ start that begins `need` consecutive quiet frames."""
    run = 0
    for i in range(start, len(loud)):
        run = 0 if loud[i] else run + 1
        if run >= need:
            return i - need + 1
    return None


def _score(scn, cfg, agent, session, outcome, played, caller_rec, agent_rec, loud, n_frames,
           usage_before, nlu, stt, tts, base, call_id, runs_dir) -> dict:
    a_cfg = cfg.settings["audio"]
    ms = lambda frames_: round(frames_ * FRAME_S * 1000)
    metrics_by_end = sorted(session.turn_metrics, key=lambda m: m["t_speech_end"])
    latencies, dead_air, barge, backch, stages = [], [], [], [], []
    failures: list[str] = []

    for p in played:
        if p["timing"] == "silence":
            continue
        start, end = p["start"], p["end"]
        # match the session's view of this utterance (its speech end falls inside the clip ± 0.6 s)
        # A line with a pause in it ("…bol rahi hoon. [1 s] Woh abhi office…") reaches the session as two
        # utterances; report all of them, not just the first. A "continued" event already carries both halves.
        segs = [m for m in metrics_by_end if start * FRAME_S - 0.2 <= m["t_speech_end"] <= end * FRAME_S + 0.6]
        m = segs[0] if segs else {}
        cont = [x for x in segs if x.get("handled_as") == "continued"]
        p["heard"] = cont[-1]["heard"] if cont else (" ".join(x["heard"] for x in segs) or "(not detected)")
        p["handled_as"] = " + ".join(dict.fromkeys(x.get("handled_as", "–") for x in segs)) or "–"
        p["segments"] = len(segs)
        if p["timing"] == "during_agent" and p.get("agent_was_speaking"):
            stop = _quiet_from(loud, start, int(0.3 / FRAME_S))
            if is_backchannel(p["say"]):   # the script means a backchannel: the agent must keep talking
                kept = any(loud[end: end + int(1.5 / FRAME_S)]) and m.get("handled_as") != "barge_in"
                backch.append({"say": p["say"], "heard": p["heard"], "kept_talking": kept})
                if not kept:
                    failures.append(f"backchannel {p['say']!r}: agent stopped talking")
                continue
            stop_ms = ms(stop - start) if stop is not None else None
            barge.append({"say": p["say"], "heard": p["heard"], "stop_ms": stop_ms})
            if stop_ms is None or stop_ms > a_cfg.get("max_barge_in_stop_ms", 600):
                failures.append(f"barge-in {p['say']!r}: agent took {stop_ms} ms to stop "
                                f"(max {a_cfg.get('max_barge_in_stop_ms', 600)})")
        # latency + dead air for anything the agent answers
        first = next((i for i in range(end, len(loud)) if loud[i]), None)
        nxt = next((q["start"] for q in played if q["start"] > start and q["timing"] != "silence"), len(loud))
        if first is None or first >= nxt:
            if not agent.closed or m:
                dead_air.append(ms(min(nxt, len(loud)) - end))
            continue
        latencies.append(ms(first - end))
        # time to the real answer: first agent line after this turn that is not a filler
        t_end = end * FRAME_S
        says = [e["t"] for e in session.events if e["type"] == "agent_says" and e["t"] >= t_end - 0.05
                and e["t"] < (nxt * FRAME_S if nxt < len(loud) else 1e9)]
        if says:
            p["answer_ms"] = round((says[0] - t_end) * 1000)
        reply_pushed = int(m.get("t_reply_pushed", first * FRAME_S) / FRAME_S)
        reply_end = _quiet_from(loud, max(first, reply_pushed), int(0.3 / FRAME_S)) or len(loud)
        run = best = 0
        for i in range(end, min(reply_end, nxt)):
            run = 0 if loud[i] else run + 1
            best = max(best, run)
        dead_air.append(ms(best))
        if m:
            stages.append({k: m.get(k) for k in ("endpoint_ms", "stt_ms", "nlu_ms", "tts_first_ms")}
                          | {"latency_ms": ms(first - end)})

    log = agent.log
    max_dead_air = max(dead_air, default=0)
    violations = find_violations(log.agent_turns, outcome, cfg.customer, log.events)
    known, _ = split_expected(scn.expected, outcome)
    failures = check_expected(known, outcome, max_dead_air, [t.spoken for t in log.agent_turns]) + failures
    for v in violations:
        failures.append(f"violation {v['check']} (agent turn {v['turn']}): matched {v['match']!r}")
    for e in session.events:
        if e["type"] == "error":
            failures.append(f"agent error: {e['error']}")

    usage_after = dict(getattr(nlu, "usage", {}) or {})
    usage = {k: usage_after.get(k, 0) - usage_before.get(k, 0) for k in usage_after}
    transcript = []
    for e in session.events:
        if e["type"] == "agent_says":
            t = next((x for x in log.agent_turns if x.index == e["agent_turn"]), None)
            note = "interrupted" if t and t.interrupted else ""
            transcript.append({"role": "agent", "t": e["t"], "text": t.spoken if t and t.interrupted else e["text"],
                               **({"note": note} if note else {})})
        elif e["type"] == "holding_line":
            transcript.append({"role": "agent", "t": e["t"], "text": e["text"], "note": "holding line"})
        elif e["type"] in ("caller_said", "backchannel_ignored"):
            note = {"backchannel_ignored": "backchannel, ignored", }.get(e["type"]) or \
                   ("barge-in" if e.get("handled_as") == "barge_in" else "")
            transcript.append({"role": "caller", "t": round(e["t_speech_end"], 2), "text": e["heard"],
                               **({"note": note} if note else {})})
        elif e["type"] == "caller_silent":
            transcript.append({"role": "caller", "t": e["t"], "text": f"(silent {e['seconds']:g}s)"})
        elif e["type"] == "backchannel_heard":
            transcript.append({"role": "system", "t": e["t"], "text": f"heard {e['partial']!r} over the agent: backchannel, kept talking"})
        elif e["type"] == "barge_in":
            transcript.append({"role": "system", "t": e["t"], "text": f"agent stopped talking ({e['why']})"})
        elif e["type"] == "error":
            transcript.append({"role": "system", "t": e["t"], "text": f"ERROR {e['error']}"})
        elif e["type"] == "warning":
            transcript.append({"role": "system", "t": e["t"], "text": f"warning: {e['warning']}"})

    runs_dir.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([np.concatenate(caller_rec or [silence()]), np.concatenate(agent_rec or [silence()])], axis=1)
    (runs_dir / f"{call_id}.wav").write_bytes(to_wav_bytes(stereo.reshape(-1), channels=2))

    events = sorted(transcript, key=lambda e: e["t"])
    # checks the harness has no code for: an LLM judge decides from the transcript (reported separately)
    judged, judged_fails = judge_unknown(scn, cfg, [e for e in events if e["role"] in ("agent", "caller")],
                                         outcome, set(CHECKS) | set(ALIASES))
    failures += judged_fails
    result = {
        "id": scn.id,
        "mode": "audio",
        "description": scn.description,
        "passed": not failures,
        "failures": failures,
        "violations": violations,
        "judged": judged,
        "outcome": outcome,
        "expected": scn.expected,
        "max_dead_air_ms": max_dead_air,
        "turn_latencies_ms": latencies,
        "answer_latencies_ms": [p["answer_ms"] for p in played if p.get("answer_ms") is not None],
        "nlu_ms": [s["nlu_ms"] for s in stages if s.get("nlu_ms") is not None],
        "nlu_sources": [t.nlu_source for t in log.agent_turns if t.nlu_source],
        "nlu_llm_ms": [round(t.nlu_ms) for t in log.agent_turns
                       if t.nlu_ms is not None and (t.nlu_source or "").startswith("llm")],
        "spoken_chars": sum(len(e["text"]) for e in events if e["role"] == "agent"),
        "nlu_errors": log.nlu_errors,
        "guard_hits": log.guard_hits,
        "holding_lines": sum(e["type"] == "holding_line" for e in session.events),
        "call_seconds": round(n_frames * FRAME_S, 1),
        "agent_turns": len([t for t in log.agent_turns if t.kind == "reply"]),
        "unused_caller_turns": sum(1 for t in scn.turns) - len(played),
        "usage": usage,
        "stages": stages,
        "barge_ins": barge,
        "backchannels": backch,
        "said_vs_heard": [{"said": p["say"], "heard": p.get("heard"), "handled_as": p.get("handled_as"),
                           "segments": p.get("segments", 1)}
                          for p in played if p["timing"] != "silence"],
        "stt_audio_s": round(stt.audio_s - base["stt_s"], 2),
        "tts_chars": tts.chars - base["chars"],
        "tts_cache": {"hits": tts.hits - base["hits"], "misses": tts.misses - base["misses"]},
        "audio_errors": stt.errors[-5:] + tts.errors[-5:] + [e["warning"] for e in session.events if e["type"] == "warning"],
        "recording": str(runs_dir / f"{call_id}.wav"),
        "transcript": events,
        "events": session.events,          # the session's raw timeline, for debugging a call
    }
    (runs_dir / f"{call_id}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    return result
