"""The agent's real-time audio front end: 20 ms caller frames in, 20 ms agent frames out.

    caller frames ─▶ push_frame ─▶ VAD/endpointer ──(utterance)──▶ worker: STT → dialogue → TTS ─▶ out queue
                                      │                                                         │
                                      └── barge-in: caller speech ≥ barge_in_after_ms while ────┘ clear
                                          the agent is talking → stop playback
    agent frames ◀─ pull_frame ◀───────────────────────────────────────────────────────────── out queue

The same object runs under the harness (a simulated line that ticks every 20 ms in real time) and
under agent_runtime.py web / console (browser or microphone). It does not know which one it is talking to.

Turn-taking rules (rule 5), while the agent is talking — "pause, then decide":
  * once the caller has spoken continuously for barge_in_after_ms, PAUSE playback (so a real
    interruption gets silence within ~0.3 s) and transcribe what they said so far (~250 ms on Groq):
      backchannel words only ("haan haan", "hmm", "ji") → RESUME exactly where we paused;
      one short clipped word ("hai")                   → stay paused, listen a little longer;
      anything else, an STT error or a timeout         → STOP: drop the rest of the reply and answer
                                                         them once they finish;
  * a sound too short to trigger that: transcribe it when it ends; a backchannel is ignored (the agent
    never paused), anything else ("ruko") is handled as an interruption.
  * echo guard: on a laptop without headphones the mic hears the agent. Speech that starts while the
    agent is audible, consists only of words the agent just said ("ek sec" from "Ek second, please")
    AND is quiet like leaked audio (loudest frames below echo_max_dbfs) is its own voice: ignored,
    playback resumes. Loud speech is the caller even if the words match ("Namaste!" over the agent's
    "Namaste"). A single short word ("ji", "kya") is never called echo.
Turn ends (end-of-speech): end_silence_ms of silence, but if the transcript trails off on a word like
"main yah…", "lekin…", "mera…", wait up to unfinished_hold_s more for the rest and join the parts.
Continued thoughts: if the caller starts again within continuation_s of finishing, while the agent has
said less than continuation_heard_s of its reply (fillers don't count), they were not done ("Main unki
wife bol rahi hoon. … Woh abhi yahan nahi hain."): stop the reply, restore the call state from before
the first half, and understand both halves as one turn.
Rule 6 (dead air): a watchdog on the line clock plays a pre-synthesised holding line if no reply audio
is queued holding_after_s after the caller stopped speaking, whatever is slow (STT, NLU or TTS).
The dialogue's own NLU deadline (3 s → rules fallback) still bounds the wait for the real reply.
Rule 7 (silence): 5 s with nobody talking and nothing pending → silence_timeout().
After the goodbye the line stays open for close_grace_s: "ok bye" / "thank you" is ignored; anything
else re-opens the call as a continuation of the caller's last turn ("…ek minute, Saturday kar do").
"""
from __future__ import annotations

import concurrent.futures as cf
import queue
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from runtime.call.dialogue import AgentTurn, CallAgent
from runtime.nlu.language import dominant_language
from runtime.nlu.romanize import romanize
from runtime.voice.pcm import FRAME_S, dbfs, frames, silence
from runtime.providers.stt import STT
from runtime.turns.turn_taking import _TOKEN, _fold, classify_partial, is_backchannel, is_goodbye, looks_unfinished
from runtime.providers.tts import TTS
from runtime.turns.livekit_turn import LiveKitTurn
from runtime.turns.smart_turn import SmartTurn
from runtime.turns.vad import Endpointer

_SENTENCE = re.compile(r"(?<=[.?!।])\s+")


def _starts_with(text: str, prefix: str) -> bool:
    norm = lambda x: " ".join(_TOKEN.findall(x.lower()))
    return bool(prefix.strip()) and norm(text).startswith(norm(prefix))


@dataclass
class Job:
    kind: str                         # open | utterance | silence
    audio: np.ndarray | None = None
    t_speech_end: float = 0.0         # line time of the caller's last voiced frame
    t_detected: float = 0.0           # line time the endpointer fired
    during_agent: bool = False        # the utterance happened while the agent was talking
    barged: bool = False              # playback was already stopped for it
    stream_mark: float | None = None  # audio time the utterance began, if a live STT stream carries it
    near_agent: bool = False          # began while the agent was audible (echo is possible)
    t_speech_start: float = 0.0       # line time the utterance began
    metrics: dict = field(default_factory=dict)


class VoiceSession:
    def __init__(self, agent: CallAgent, stt: STT, tts: TTS, audio_cfg: dict, timing_cfg: dict,
                 inject: dict | None = None, clock=None):
        self.agent, self.stt, self.tts = agent, stt, tts
        self.cfg = audio_cfg
        self.inject = inject or {}
        self._t0 = time.monotonic()
        self.clock = clock or (lambda: time.monotonic() - self._t0)
        self.vad = Endpointer(audio_cfg["vad"])
        # End of turn (audio.turn_model): smart_turn = Pipecat's Smart Turn v3 on the audio (default);
        # livekit = LiveKit's turn detector on the raw transcript (comparison only, see livekit_turn.py);
        # word_list = no model, a longer silence + trailing words ("main yah…", "lekin…").
        self.turn_kind = audio_cfg.get("turn_model", "smart_turn")
        if self.turn_kind == "livekit":
            self.turns = LiveKitTurn(audio_cfg.get("livekit_turn", {}))
        else:
            self.turns = SmartTurn({**audio_cfg.get("smart_turn", {}), "enabled": self.turn_kind == "smart_turn"})
        if self.turns.available:
            wait = audio_cfg["vad"].get("end_silence_ms_livekit" if self.turn_kind == "livekit" else "end_silence_ms_with_turn_model", 550)
            self.vad.end_silence = max(1, int(wait / 1000 / FRAME_S))
        self.carry_audio: np.ndarray | None = None
        self.barge_in_ms = audio_cfg.get("barge_in_after_ms", 300)
        self.check_timeout = audio_cfg.get("barge_in_check_timeout_s", 0.4)
        self._checker = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="barge-check")
        self.check: cf.Future | None = None
        self.check_started = 0.0
        self.next_check_ms = 0.0
        self.paused = False               # playback held while we decide backchannel vs barge-in
        self.stream = None                # live STT stream for this call (Deepgram), if the provider streams
        self.recent_said: deque[str] = deque(maxlen=6)   # last distinct agent lines, for the echo guard
        self.last_audio_t = -1.0          # line time of the last non-silent agent frame
        self.utt_near_agent = False
        self.echo_max_dbfs = audio_cfg.get("echo_max_dbfs", -40)
        self.unfinished_hold = audio_cfg.get("unfinished_hold_s", 0.8)
        self.carry: tuple[str, str] | None = None   # (romanised, raw) start of a turn the caller hasn't finished
        self.continuation_s = audio_cfg.get("continuation_s", 1.5)
        self.continuation_heard_s = audio_cfg.get("continuation_heard_s", 1.5)
        self.last_turn: dict | None = None          # the last caller turn handled: state before it, text, timing
        self.utt_start = 0.0
        self.close_grace = audio_cfg.get("close_grace_s", 5.0)
        self.after_close_quiet = 0.0
        self.utt_mark = 0.0
        self._tts_pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="tts")
        self.reprompt_after = timing_cfg["reprompt_after_silence_s"]

        self.out: deque[tuple[np.ndarray, AgentTurn | None]] = deque()
        self.lock = threading.Lock()
        self.gen = 0                      # bumped on barge-in; stale TTS chunks are dropped
        self.jobs: queue.Queue[Job | None] = queue.Queue()
        self.busy = False
        self.inflight = 0                 # jobs queued or being processed (no gap between the two)
        self._inflight_lock = threading.Lock()
        self.events: list[dict] = []      # timeline in line time, for the report
        self.turn_metrics: list[dict] = []
        self.played: dict[int, int] = {}  # id(AgentTurn) → frames played
        self.pushed: dict[int, int] = {}
        self.current: AgentTurn | None = None
        self.quiet_s = 0.0
        self.utt_during_agent = False
        self.utt_barged = False
        self.ended = False

        self.holding_audio: dict[tuple[str, str], list[tuple[str, np.ndarray]]] = {}
        self.rng = random.Random(agent.out.call_id)   # varied fillers, reproducible per call
        self.last_filler = ""
        self.filler_lang: str | None = None    # language of the sentence just heard (set before the LLM runs)
        self.holding_after = audio_cfg.get("holding_after_s", 1.3)
        self.pending_since: float | None = None   # caller speech end we still owe a reply to
        self.holds = 0                            # filler lines played for the current wait
        self.worker = threading.Thread(target=self._run, daemon=True, name="voice-worker")

    # ------------------------------------------------------------------ lifecycle

    def prepare(self) -> None:
        """Before the call starts: connect the STT stream (~0.9 s to Deepgram) so it can hear the
        caller from the first word, and pre-synthesise the holding line per language (it must start
        instantly when due)."""
        try:
            self.stream = self.stt.open_stream()
            if self.stream and not self.stream.wait_ready(3.0):
                self.log("warning", warning=f"STT stream not ready ({self.stream.error or 'timeout'}); one-shot STT")
                self.stream = None
        except Exception as e:
            self.log("warning", warning=f"STT stream unavailable, using one-shot STT: {e}")
            self.stream = None
        replies = self.agent.cfg.replies
        jobs = {}
        for lang in ("hinglish", "en", "hi"):
            for key, fallback in (("fillers_short", "ack"), ("fillers_long", "holding")):
                for text in replies[lang].get(key) or [replies[lang][fallback]]:
                    jobs[(key, lang, text)] = self._tts_pool.submit(self.tts.synth, text, lang)
        for (key, lang, text), fut in jobs.items():
            self.holding_audio.setdefault((key, lang), []).append((text, fut.result()[0]))
        self.tts.chars = 0   # don't bill set-up synthesis to the call

    def start(self) -> None:
        self.worker.start()
        self._enqueue(Job("open"))

    def stop(self) -> None:
        self.ended = True
        self.jobs.put(None)
        self._checker.shutdown(wait=False, cancel_futures=True)
        self._tts_pool.shutdown(wait=False, cancel_futures=True)
        if self.stream:
            self.stream.close()
            self.stt.audio_s += self.stream.sent_s      # streaming bills the whole call's caller audio

    @property
    def speaking(self) -> bool:
        return bool(self.out)

    @property
    def idle(self) -> bool:
        """Nothing being said or prepared, and the caller isn't mid-utterance."""
        return self.inflight == 0 and not self.out and not self.vad.in_speech

    @property
    def done(self) -> bool:
        """Closed, said goodbye, and the caller has stayed quiet for close_grace_s since."""
        return self.agent.closed and self.idle and self.after_close_quiet >= self.close_grace

    on_event = None       # optional callback(event): live progress in a terminal

    def log(self, kind: str, **kw) -> None:
        e = {"t": round(self.clock(), 3), "type": kind, **kw}
        self.events.append(e)
        if self.on_event:
            try:
                self.on_event(e)
            except Exception:
                pass

    # ------------------------------------------------------------------ the line (called every 20 ms)

    def pull_frame(self) -> np.ndarray:
        with self.lock:
            if not self.out or self.paused:
                return silence()
            frame, turn = self.out.popleft()
        self.last_audio_t = self.clock()
        self.current = turn                 # None while a filler plays
        if turn is not None:
            self.played[id(turn)] = self.played.get(id(turn), 0) + 1
        return frame

    def push_frame(self, frame: np.ndarray) -> None:
        if self.ended:
            return
        if self.stream:
            self.stream.send(frame)
        ev = self.vad.feed(frame)
        if ev and ev[0] == "start":
            if self.stream:
                self.utt_mark = max(0.0, self.stream.sent_s - len(self.vad.buf) * FRAME_S)
                self.stream.start_utterance(self.utt_mark)
            self.utt_during_agent = self.speaking
            self.utt_near_agent = self.speaking
            self.utt_start = self.clock() - len(self.vad.buf) * FRAME_S
            self.utt_barged = False
            self.next_check_ms = 0.0
            self.log("caller_speech_start", during_agent=self.speaking)
        if self.check is not None or (self.vad.in_speech and self.speaking and not self.utt_barged):
            self._barge_in_check()
        if ev and ev[0] == "end":
            now = self.clock()
            audio = ev[1]
            job = Job("utterance", audio=audio, t_speech_end=now - self.vad.end_silence * FRAME_S,
                      t_detected=now, during_agent=self.utt_during_agent, barged=self.utt_barged,
                      stream_mark=self.utt_mark if self.stream else None, near_agent=self.utt_near_agent,
                      t_speech_start=self.utt_start)
            if not job.during_agent or job.barged:
                # a reply may be owed, also after the goodbye (the call can re-open): arm the filler
                # watchdog. "ok bye" disarms it as soon as the transcript is in (~0.4 s).
                self.pending_since = job.t_speech_end     # a short during-agent sound may be a backchannel
                self.holds = 0
            self._enqueue(job)
            self.utt_during_agent = self.utt_barged = False
        # Rule 6 watchdog. Re-arms after each holding line, so a long stall gets another one
        # rather than a gap; the dialogue's NLU deadline (3 s → fallback) bounds how many.
        if self.pending_since is not None and not self.out and \
                self.clock() - self.pending_since >= self.holding_after:
            self.pending_since = self.clock() + self._play_holding("fillers_short" if self.holds == 0 else "fillers_long")
            self.holds += 1
        if self.agent.closed and self.idle:
            self.after_close_quiet += FRAME_S
        else:
            self.after_close_quiet = 0.0
        # Rule 7: count silence only while nothing is pending on either side.
        if self.idle and not self.agent.closed:
            self.quiet_s += FRAME_S
            if self.quiet_s >= self.reprompt_after:
                self.quiet_s = 0.0
                self._enqueue(Job("silence"))
        else:
            self.quiet_s = 0.0

    def _barge_in_check(self) -> None:
        """Caller is talking over the agent: is it a backchannel or a real interruption?"""
        if self.check is None:
            if self.vad.burst_ms >= self.barge_in_ms and self.vad.speech_ms >= self.next_check_ms:
                if not self.paused:
                    self.paused = True
                    self.log("agent_paused", speech_ms=round(self.vad.speech_ms))
                if self.stream:
                    stream = self.stream
                    self.check = self._checker.submit(lambda: (stream.peek(self.check_timeout), 0.0, "stream"))
                else:
                    self.check = self._checker.submit(self.stt.transcribe, np.concatenate(self.vad.buf))
                self.check_started = self.clock()
            return
        if not self.check.done():
            if self.clock() - self.check_started > self.check_timeout:
                self.check = None
                self._barge_in("caller kept talking; partial STT too slow to tell")
            return
        try:
            heard = romanize(self.check.result()[0])
        except Exception as e:
            heard, err = "", e
            self.log("warning", warning=f"partial STT: {type(err).__name__}: {err}")
        self.check = None
        verdict = classify_partial(heard)
        if self._is_echo(heard, np.concatenate(self.vad.buf) if self.vad.buf else None):
            self.paused = False
            self.next_check_ms = self.vad.speech_ms + self.barge_in_ms
            self.log("echo_ignored", heard=heard)
        elif verdict == "backchannel":
            self.paused = False
            self.next_check_ms = self.vad.speech_ms + 150   # "haan…" may lead into a real interruption: look again soon
            self.log("backchannel_heard", partial=heard)
        elif not heard.strip():
            # STT heard no words: noise, not a person. Carry on and don't look again for a while.
            self.paused = False
            self.next_check_ms = self.vad.speech_ms + 600
            self.log("noise_ignored")
        elif verdict == "unsure" and self.vad.speech_ms < 1000 and self.vad.in_speech:
            # stay paused and listen a bit more
            self.next_check_ms = self.vad.speech_ms + 200
            self.log("barge_in_unsure", partial=heard)
        elif verdict == "unsure":
            # they already stopped: resume; the full-utterance transcript decides (and barges in if needed)
            self.paused = False
            self.log("barge_in_unsure", partial=heard)
        else:
            self._barge_in(f"caller talking over the agent: {heard!r}")

    def _remember(self, text: str) -> None:
        line = romanize(text)
        if line in self.recent_said:              # repeated holding lines must not push real lines out
            self.recent_said.remove(line)
        self.recent_said.append(line)

    def _is_echo(self, heard: str, audio: np.ndarray | None = None) -> bool:
        """The agent's own voice leaking into the mic: every word heard is one the agent just said
        (a cut-off word counts: "sec" from "second") and the audio is quiet, as leaked audio is.
        Loud speech is the caller, whatever the words."""
        if audio is not None and len(audio):
            levels = sorted(dbfs(f) for f in frames(audio))
            if levels[int(0.9 * (len(levels) - 1))] > self.echo_max_dbfs:
                return False
        words = [_fold(w) for w in _TOKEN.findall(heard.lower())]
        if len(words) == 1 and len(words[0]) <= 3:
            return False          # "ji", "kya", "ek": too short to tell echo from the caller
        said = {_fold(w) for line in self.recent_said for w in _TOKEN.findall(line.lower())}
        return bool(words) and all(w in said or (len(w) >= 3 and any(x.startswith(w) for x in said))
                                   for w in words)

    def _barge_in(self, why: str) -> None:
        with self.lock:
            self.out.clear()
            self.gen += 1
            self.paused = False
        self.utt_barged = True
        turn = self.current
        if turn is not None and not turn.interrupted:
            done = self.played.get(id(turn), 0)
            total = max(1, self.pushed.get(id(turn), 1))
            words = turn.text.split()
            turn.spoken = " ".join(words[: max(1, round(len(words) * min(1.0, done / total)))]) + " —"
            turn.interrupted = True
        self.log("barge_in", why=why, agent_turn=turn.index if turn else None)

    # ------------------------------------------------------------------ worker

    def _enqueue(self, job: Job) -> None:
        with self._inflight_lock:
            self.inflight += 1
        self.jobs.put(job)

    def _run(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            self.busy = True
            try:
                self._process(job)
            except Exception as e:  # never let the call die silently
                self.log("error", error=f"{type(e).__name__}: {e}")
            finally:
                self.busy = False
                with self._inflight_lock:
                    self.inflight -= 1

    def _process(self, job: Job) -> None:
        agent = self.agent
        before = len(agent.log.agent_turns)
        if job.kind == "open":
            agent.start()
        elif job.kind == "silence":
            self.log("caller_silent", seconds=self.reprompt_after)
            agent.t = self.clock()
            agent.silence_timeout()
        else:
            raw, stt_ms, stt_used = self._transcribe(job)
            if agent.closed:
                text = romanize(raw)
                last = next((t for t in reversed(agent.log.agent_turns) if t.kind == "reply"), None)
                if getattr(agent, "final_close", False) and text.strip():
                    agent.after_close(text)       # a final decision stands: only noted, not re-opened
                    self.log("after_close_ignored", heard=text)
                    self.pending_since = None
                    return
                if not text.strip() or is_goodbye(text) or self.last_turn is None:
                    # "ok bye", "thank you": the call is over. If they talked over the goodbye
                    # (e.g. "a person will call you back"), say it again once.
                    if last is not None and last.interrupted and not getattr(last, "repeated", False):
                        last.repeated = True
                        self.log("closing_repeated", agent_turn=last.index)
                        self._speak(last, job)
                    self.log("after_close_ignored", heard=text)
                    self.pending_since = None
                    return
                # Something real after the goodbye: re-open, as a continuation of their last turn.
                self.log("call_reopened", heard=text)
                job.t_speech_start = self.last_turn["t_end"]     # forces the continuation merge below
            text = romanize(raw)        # STT sometimes mixes in Devanagari; downstream expects Roman Hinglish
            reopening = agent.closed
            if text.strip():
                # fillers follow the sentence just heard, by word majority, before the LLM has even run
                lang = dominant_language(raw, self.filler_lang or agent.lang)
                # Deepgram writes all Hindi in Devanagari; only a caller the agent answers in Hindi gets
                # Devanagari fillers, others get the Roman Hinglish ones (same voice, consistent on screen)
                self.filler_lang = "hinglish" if lang == "hi" and agent.lang != "hi" else lang
            m = job.metrics = {"heard_raw": raw,"t_speech_end": round(job.t_speech_end, 3),
                               "endpoint_ms": round((job.t_detected - job.t_speech_end) * 1000),
                               "stt_ms": round(stt_ms), "stt": stt_used, "heard": text,
                               "caller_audio_ms": round(len(job.audio) / 16), "during_agent": job.during_agent}
            if not text.strip():
                if not job.barged:
                    self.paused = False          # nothing was said after all: carry on talking
                    self.pending_since = None    # and no reply (or holding line) is owed
                self.log("caller_noise", **m)
                return
            if job.near_agent and self._is_echo(text, job.audio):
                self.paused = False
                self.pending_since = None
                m["handled_as"] = "echo"
                self.log("echo_ignored", **m)
                return
            self._last_raw = raw
            if self.carry:                       # the rest of a turn the caller paused in
                text, raw = f"{self.carry[0]} {text}", f"{self.carry[1]} {raw}"
                m["heard"], m["heard_raw"] = text, raw
                self.carry, self.carry_audio = None, None
            elif not job.during_agent and self._unfinished(text, job.audio) and self._caller_continues():
                self.carry = (text, raw)
                self.carry_audio = job.audio
                self.log("turn_held", heard=text)
                return
            if job.during_agent and not job.barged:
                if is_backchannel(text):
                    self.paused = False          # if a partial check paused us, carry on
                    m["handled_as"] = "backchannel"
                    self.log("backchannel_ignored", **m)
                    self.turn_metrics.append(m)
                    return
                self._barge_in(f"short interruption: {text!r}")
                self.pending_since = job.t_speech_end
            m["handled_as"] = "barge_in" if (job.during_agent or job.barged) else "turn"
            prev = self.last_turn
            if prev and (reopening or (job.t_speech_start - prev["t_end"] <= self.continuation_s
                                       and self._reply_heard_s(prev) < self.continuation_heard_s)):
                # They hadn't finished: undo the first half and take both halves as one turn.
                if self.out:
                    self._barge_in("caller was still talking")
                agent.restore(prev["state"])
                # the stream sometimes re-sends the first half inside the second: don't say it twice
                if not _starts_with(text, prev["text"]):
                    text, raw = f"{prev['text']} {text}", f"{prev['raw']} {raw}"
                m["heard"], m["heard_raw"], m["handled_as"] = text, raw, "continued"
            self.log("caller_said", **m)
            agent.t = self.clock()
            state = agent.snapshot()
            n_before = len(agent.log.agent_turns)
            before = n_before        # a merge above may have undone (shortened) the log: speak what's new from here
            agent.hear(text, note="barge-in" if m["handled_as"] == "barge_in" else "", llm_text=raw)
            self.last_turn = {"state": state, "text": text, "raw": raw, "t_end": job.t_speech_end,
                              "turns": agent.log.agent_turns[n_before:]}
            self.turn_metrics.append(m)
        for turn in agent.log.agent_turns[before:]:
            if turn.kind != "reply":
                continue   # holding lines are played by the watchdog, not from the log
            if job.kind == "utterance":
                job.metrics["nlu_ms"] = round(turn.nlu_ms or 0)
                job.metrics["nlu_source"] = turn.nlu_source
            self._speak(turn, job)
        job.metrics["t_reply_pushed"] = round(self.clock(), 3)
        if job.kind == "utterance":
            self.pending_since = None

    def _reply_heard_s(self, prev: dict) -> float:
        """How much of the agent's reply to `prev` the caller has heard (fillers excluded)."""
        return sum(self.played.get(id(t), 0) for t in prev["turns"]) * FRAME_S

    def _unfinished(self, text: str, audio: np.ndarray) -> bool:
        """Has the caller stopped mid-thought? Smart Turn on the turn's audio (how it sounds), plus the
        trailing-word list ("…lekin", "…aur") on the transcript."""
        if looks_unfinished(text):
            return True
        if not self.turns.available:
            return False
        try:
            if self.turn_kind == "livekit":      # text model: the conversation + the raw (Devanagari) transcript
                history = [("assistant" if m["role"] == "agent" else "user", m["text"]) for m in self.agent._transcript()]
                p = self.turns.probability(history, self._last_raw or text)
            elif audio is not None and len(audio):
                p = self.turns.probability(audio)
            else:
                return False
        except Exception as e:
            self.log("warning", warning=f"{self.turn_kind}: {type(e).__name__}: {e}")
            return False
        self.log("turn_model", p=round(p, 4), heard=text)
        return p < self.turns.threshold

    def _caller_continues(self) -> bool:
        """The caller trailed off ("main yah…"): wait up to unfinished_hold_s for them to go on, but never
        so long that no filler has started max_wait_before_filler_s after they stopped (rule 6).
        The holding-line watchdog is held off meanwhile; if they don't continue we answer now."""
        since, self.pending_since = self.pending_since, None
        budget = self.unfinished_hold
        if since is not None:
            budget = min(budget, since + self.cfg.get("max_wait_before_filler_s", 1.5) - self.clock())
        deadline = time.monotonic() + max(0.0, budget)
        while time.monotonic() < deadline:
            if self.vad.in_speech or not self.jobs.empty():
                return True
            time.sleep(0.02)
        self.pending_since = since
        return False

    def _transcribe(self, job: Job) -> tuple[str, float, str]:
        if self.stream and job.stream_mark is not None:
            t0 = time.monotonic()
            try:
                # empty text = Deepgram heard no words (noise): trust it; a slow one-shot retry only
                # delayed the "noise" verdict past the holding-line watchdog
                return self.stream.finalize(job.stream_mark), (time.monotonic() - t0) * 1000, "deepgram-stream"
            except Exception as e:
                self.log("warning", warning=f"stream STT failed, one-shot fallback used: {e}")
        return self.stt.transcribe(job.audio)

    def _speak(self, turn: AgentTurn, job: Job) -> None:
        gen = self.gen
        sentences = [s for s in _SENTENCE.split(turn.text) if s.strip()] or [turn.text]
        fail = self.inject.get("tts_fail_at_turn") == turn.index
        # synthesise all sentences at once; play them in order as each is ready (no gaps between them)
        futures = [self._tts_pool.submit(self.tts.synth, sentence, turn.lang, fail) for sentence in sentences]
        for i, fut in enumerate(futures):
            audio, ms, used = fut.result()
            if i == 0:
                job.metrics.setdefault("tts_first_ms", round(ms))
                job.metrics["tts"] = used
                self.log("agent_audio_ready", agent_turn=turn.index, tts_ms=round(ms), tts=used)
            fs = frames(audio)
            with self.lock:
                if gen != self.gen:
                    return              # caller barged in while we were synthesising
                self.out.extend((f, turn) for f in fs)
                if i == 0:
                    self._remember(turn.text)
                self.pending_since = None
                self.pushed[id(turn)] = self.pushed.get(id(turn), 0) + len(fs)
                if i == 0:
                    self.log("agent_says", agent_turn=turn.index, text=turn.text, lang=turn.lang)

    def _play_holding(self, key: str = "fillers_long") -> float:
        """Queue a pre-synthesised filler: a short acknowledgement first ("Hmm.", "Achha."), a longer hold
        if the wait goes on ("Bas ek pal."). Random, never the same as the last one. Returns its length (s)."""
        lang = self.filler_lang or self.agent.lang
        options = [o for o in self.holding_audio[(key, lang)] if o[0] != self.last_filler] or self.holding_audio[(key, lang)]
        text, audio = self.rng.choice(options)
        self.last_filler = text
        fs = frames(audio)
        with self.lock:
            self.out.extend((f, None) for f in fs)
        self._remember(text)
        self.log("holding_line", text=text)
        return len(fs) * FRAME_S
