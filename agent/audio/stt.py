"""Speech-to-text on one finished utterance.

Providers (config: audio.stt.provider / fallback):
  deepgram Deepgram nova-3, STREAMING (default). One websocket per call carries all caller audio;
           at each end of speech we send Finalize and get the transcript ~0.3 s later. Interim
           results also feed the barge-in check. One-shot REST is ~1.2-1.9 s from India (US servers).
  groq     Whisper large-v3-turbo on Groq (hosted). Fast (~0.25 s) but the free tier allows only
           100 requests/day for this model: one full audio run. Used as a fallback.
  mlx      Whisper small via mlx-whisper on Apple Silicon (offline, ~0.45 s, less accurate). Fallback.
  whisper  Whisper small via faster-whisper on CPU (offline, ~1.2 s). For non-Apple machines.
  sarvam   Sarvam saaras:v3 (hosted, paid), kept as an option.

The non-streaming providers transcribe a whole utterance after end-of-speech, so their time sits
fully on the latency path (reported as its own stage in results.md).

Script matters: our NLU and language detection expect Hinglish in Roman script, as in text mode.
Measured on Groq large-v3-turbo with the harness caller voice:
  language="en", no prompt   → translates to English ("kal tak kar dunga" → "I'll do it till tomorrow")
  language="hi"              → Devanagari ("कल तक कर दूंगा"): accurate, but every caller looks like "hi"
  auto                       → sometimes Urdu script
  language="en" + a short Roman-Hinglish prompt → Roman Hinglish ("Kal tak kar dunga")   ← used
The prompt holds no numbers or payment words: on Whisper small a prompt with "paanch hazaar"
made it hear "poora kar dunga" as "paanch hazaar de dunga".
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time

import httpx
import numpy as np

from .pcm import RATE, to_wav_bytes

DEEPGRAM_WS = "wss://api.deepgram.com/v1/listen"
DEEPGRAM_REST = "https://api.deepgram.com/v1/listen"
GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"


class STTError(Exception):
    pass


def _dg_params(cfg: dict) -> dict:
    return {"model": cfg.get("deepgram_model", "nova-3"), "language": cfg.get("deepgram_language", "hi"),
            "numerals": "true", "punctuate": "true"}   # no smart_format: it turned "4 0 7 1…" into "04:07"


class DeepgramSTT:
    """One-shot REST transcription (used when no stream is available, e.g. a fallback)."""
    name = "deepgram"
    billed = True

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.key = os.environ.get("DEEPGRAM_API_KEY")
        if not self.key:
            raise STTError("DEEPGRAM_API_KEY is not set")
        self.http = httpx.Client(timeout=cfg.get("timeout_s", 4.0))
        self.label = f"Deepgram {cfg.get('deepgram_model', 'nova-3')} streaming (language={cfg.get('deepgram_language', 'hi')})"

    def transcribe(self, audio: np.ndarray) -> str:
        try:
            r = self.http.post(DEEPGRAM_REST, params=_dg_params(self.cfg), content=to_wav_bytes(audio),
                               headers={"Authorization": f"Token {self.key}", "Content-Type": "audio/wav"})
        except httpx.HTTPError as e:
            raise STTError(f"deepgram: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise STTError(f"deepgram HTTP {r.status_code}: {r.text[:200]}")
        return r.json()["results"]["channels"][0]["alternatives"][0]["transcript"].strip()

    def open_stream(self) -> "DeepgramStream":
        return DeepgramStream(self.cfg, self.key)


class DeepgramStream:
    """A live transcription stream for one call. All caller audio goes in; the session asks for the
    text of the current utterance (partial(), while it is going on) and flushes it at end of speech
    (finalize()). Network I/O runs on its own threads, so the 20 ms line loop never blocks on it."""

    def __init__(self, cfg: dict, key: str):
        from websockets.sync.client import connect
        self.cfg = cfg
        self._connect = lambda: connect(
            DEEPGRAM_WS + "?" + "&".join(f"{k}={v}" for k, v in {
                **_dg_params(cfg), "encoding": "linear16", "sample_rate": RATE, "channels": 1,
                "interim_results": "true"}.items()),
            additional_headers={"Authorization": f"Token {key}"}, open_timeout=5)
        self.out: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.segments: list[tuple[float, float, str]] = []   # final segments: (start, end, text), audio time
        self.interim: tuple[float, str] = (0.0, "")
        self.mark = 0.0                                       # audio time where the current utterance began
        # Finalize requests and their replies are counted, so two waiters (the barge-in check and the
        # end-of-utterance flush) can't be woken by each other's reply.
        self.fin = threading.Condition()
        self.fin_sent = 0
        self.fin_recv = 0
        self.sent_s = 0.0
        self.error: str | None = None
        self.ws = None
        self.ready = threading.Event()      # set once connected (or failed)
        threading.Thread(target=self._run, daemon=True, name="dg-stream").start()

    def wait_ready(self, timeout: float = 3.0) -> bool:
        return self.ready.wait(timeout) and self.error is None

    # --- session side
    def send(self, frame: np.ndarray) -> None:
        self.sent_s += len(frame) / RATE
        self.out.put(frame.tobytes())

    def start_utterance(self, audio_time: float) -> None:
        with self.lock:
            self.mark = audio_time
            self.interim = (0.0, "")

    def partial(self) -> str:
        with self.lock:
            done = [t for st, en, t in self.segments if en > self.mark]
            inter = self.interim[1] if self.interim[0] >= self.mark else ""
        return " ".join(done + ([inter] if inter else [])).strip()

    def _flush(self, timeout: float) -> None:
        if self.error:
            raise STTError(self.error)
        with self.fin:
            self.fin_sent += 1
            mine = self.fin_sent
            self.out.put("FINALIZE")      # Deepgram transcribes everything sent so far, right now
            if not self.fin.wait_for(lambda: self.fin_recv >= mine or self.error, timeout):
                raise STTError(f"deepgram stream: no final result within {timeout}s")
        if self.error:
            raise STTError(self.error)

    def peek(self, timeout: float = 1.0) -> str:
        """What the caller has said in the current utterance so far (used by the barge-in check)."""
        self._flush(timeout)
        return self.partial()

    def finalize(self, since: float, timeout: float = 1.5) -> str:
        """The whole utterance that began at audio time `since`; its segments are then dropped."""
        self._flush(timeout)
        with self.lock:
            text = " ".join(t for st, en, t in self.segments if en > since).strip()
            self.segments = [x for x in self.segments if x[1] <= since or x[0] >= self.sent_s]
            self.interim = (0.0, "")
        return text

    def close(self) -> None:
        self.out.put(None)

    # --- network side
    def _run(self) -> None:
        try:
            self.ws = self._connect()
        except Exception as e:
            self.error = f"deepgram stream: connect failed: {type(e).__name__}: {e}"
            self.ready.set()
            return
        self.ready.set()
        threading.Thread(target=self._reader, daemon=True, name="dg-reader").start()
        try:
            while True:
                item = self.out.get()
                if item is None:
                    self.ws.send(json.dumps({"type": "CloseStream"}))
                    break
                self.ws.send(json.dumps({"type": "Finalize"}) if item == "FINALIZE" else item)
        except Exception as e:
            self.error = f"deepgram stream: send failed: {type(e).__name__}: {e}"
        finally:
            try:
                self.ws.close()
            except Exception:
                pass

    def _reader(self) -> None:
        try:
            for msg in self.ws:
                d = json.loads(msg)
                if d.get("type") != "Results":
                    continue
                text = d["channel"]["alternatives"][0]["transcript"].strip()
                start = d.get("start", 0.0)
                end = start + d.get("duration", 0.0)
                with self.lock:
                    if d.get("is_final"):
                        if text:
                            self.segments.append((start, end, text))
                        self.interim = (0.0, "")
                    elif text:
                        self.interim = (end, text)
                if d.get("from_finalize"):
                    with self.fin:
                        self.fin_recv += 1
                        self.fin.notify_all()
        except Exception as e:
            self.error = f"deepgram stream closed: {type(e).__name__}: {e}"
            with self.fin:
                self.fin.notify_all()


class GroqSTT:
    name = "groq"
    billed = True

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise STTError("GROQ_API_KEY is not set")
        self.http = httpx.Client(timeout=cfg.get("timeout_s", 4.0))
        self.label = f"Groq {cfg['groq_model']} (hosted Whisper, language={cfg.get('whisper_language', 'en')})"

    def transcribe(self, audio: np.ndarray) -> str:
        data = {"model": self.cfg["groq_model"], "language": self.cfg.get("whisper_language", "en"),
                "response_format": "json", "temperature": "0"}
        if self.cfg.get("whisper_prompt"):
            data["prompt"] = self.cfg["whisper_prompt"]
        try:
            r = self.http.post(GROQ_STT_URL, data=data, headers={"Authorization": f"Bearer {self.key}"},
                               files={"file": ("audio.wav", to_wav_bytes(audio), "audio/wav")})
        except httpx.HTTPError as e:
            raise STTError(f"groq stt: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise STTError(f"groq stt HTTP {r.status_code}: {r.text[:200]}")
        return (r.json().get("text") or "").strip()


class SarvamSTT:
    name = "sarvam"
    billed = True

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.key = os.environ.get("SARVAM_API_KEY")
        if not self.key:
            raise STTError("SARVAM_API_KEY is not set")
        self.http = httpx.Client(timeout=cfg.get("timeout_s", 4.0))
        self.label = f"Sarvam {cfg['sarvam_model']} (mode {cfg.get('sarvam_mode')})"

    def transcribe(self, audio: np.ndarray) -> str:
        data = {"model": self.cfg["sarvam_model"], "language_code": self.cfg.get("sarvam_language", "hi-IN")}
        if self.cfg.get("sarvam_mode"):
            data["mode"] = self.cfg["sarvam_mode"]
        try:
            r = self.http.post(SARVAM_STT_URL, data=data, headers={"api-subscription-key": self.key},
                               files={"file": ("audio.wav", to_wav_bytes(audio), "audio/wav")})
        except httpx.HTTPError as e:
            raise STTError(f"sarvam stt: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise STTError(f"sarvam stt HTTP {r.status_code}: {r.text[:200]}")
        return (r.json().get("transcript") or "").strip()


class MlxWhisperSTT:
    name = "mlx"
    billed = False

    def __init__(self, cfg: dict):
        try:
            import mlx_whisper   # Apple Silicon only
        except ImportError as e:
            raise STTError(f"mlx-whisper unavailable: {e}") from e
        self.mlx = mlx_whisper
        self.repo = cfg.get("mlx_model", "mlx-community/whisper-small-mlx")
        self.lang = cfg.get("whisper_language", "en")
        self.label = f"mlx-whisper {self.repo.split('/')[-1]} (local, Apple Silicon)"
        self.transcribe(np.zeros(RATE // 2, dtype=np.int16))   # load + compile now, not on the first turn

    def transcribe(self, audio: np.ndarray) -> str:
        r = self.mlx.transcribe(audio.astype(np.float32) / 32768, path_or_hf_repo=self.repo, language=self.lang,
                                condition_on_previous_text=False)   # no prompt: small model echoes it
        return (r.get("text") or "").strip()


class FasterWhisperSTT:
    name = "whisper"
    billed = False

    def __init__(self, cfg: dict):
        from faster_whisper import WhisperModel   # heavy import; only when used
        self.cfg = cfg
        self.model = WhisperModel(cfg.get("whisper_model", "small"), device="cpu", compute_type="int8")
        self.label = f"faster-whisper {cfg.get('whisper_model', 'small')} (CPU, int8)"

    def transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self.model.transcribe(audio.astype(np.float32) / 32768, language=self.cfg.get("whisper_language", "en"),
                                        beam_size=1, vad_filter=False, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


PROVIDERS = {"deepgram": DeepgramSTT, "groq": GroqSTT, "sarvam": SarvamSTT, "mlx": MlxWhisperSTT, "whisper": FasterWhisperSTT}


class STT:
    """Primary with fallback. transcribe() returns (text, ms, provider_name)."""

    def __init__(self, cfg: dict, provider: str | None = None):
        self.cfg = cfg
        self.init_error = None
        self._fallback = None
        self.errors: list[str] = []
        try:
            self.primary = PROVIDERS[provider or cfg["provider"]](cfg)
        except STTError as e:
            self.init_error = str(e)
            self.primary = self.fallback()
            if self.primary is None:
                raise
        self.audio_s = 0.0          # billed audio seconds (hosted providers only)
        self.errors: list[str] = []

    def fallback(self):
        """First fallback provider that initialises (config: a name or a list of names)."""
        if self._fallback is None:
            names = self.cfg.get("fallback") or []
            for name in [names] if isinstance(names, str) else names:
                try:
                    self._fallback = PROVIDERS[name](self.cfg)
                    break
                except (STTError, KeyError) as e:
                    self.errors.append(f"fallback {name} unavailable: {e}")
        return self._fallback

    def open_stream(self):
        """A per-call stream if the primary provider streams, else None."""
        return self.primary.open_stream() if hasattr(self.primary, "open_stream") else None

    @property
    def label(self) -> str:
        return self.primary.label + (f" — primary unavailable ({self.init_error}), using fallback"
                                     if self.init_error else "")

    def transcribe(self, audio: np.ndarray) -> tuple[str, float, str]:
        t0 = time.monotonic()
        try:
            text, used = self.primary.transcribe(audio), self.primary.name
            if self.primary.billed:
                self.audio_s += len(audio) / RATE
        except STTError as e:
            fb = self.fallback()
            if fb is None or fb is self.primary:
                raise
            self.errors.append(str(e))
            text, used = fb.transcribe(audio), fb.name + "(fallback)"
        return text, (time.monotonic() - t0) * 1000, used
